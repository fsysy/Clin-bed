"""
Batch benchmarking pipeline — all [[benchmark_panels]] for one genome build.

Loads ClinVar VCF + MANE GTF once, then runs per-panel analysis with
Parquet-based caching at the summary level.
"""

import hashlib
import logging
import re
from pathlib import Path
from typing import Any

from collections import defaultdict

import polars as pl

from src.CONFIG.loader import CONFIG, find_root, get_from_name
from src.REPORT.compare_stats import parse_and_filter_clinvar, run_mane_for_bed
from src.REPORT.clinvar_pipeline import intersect_clinvar_variants
from src.REPORT.clinvar_filter import DEFAULT_PATHOGENIC_CLNSIG_ALLOW_LIST
from src.REPORT.mane_coverage import (
    _resolve_fai_path,
    load_mane_gtf,
    detect_probe_bed,
)
from src.PROCESS.io.TRConverter import TRConverter
from src.REPORT.integrated_stats import (
    _merge_intervals,
    compute_cv_all_stats,
    compute_clinvar_gene_stats,
    build_merged_mane_cds,
    compute_composite_score,
    merge_gene_stats_mane_only,
    compute_integrated_summary,
)
from src.REPORT.mane_coverage import (
    DEFAULT_PRIMARY_CDS_THRESHOLD,
    validate_cds_threshold,
)
from src.REPORT.mane_stats import compute_mane_completeness_metrics
from src.REPORT.panel_analysis import ANALYSIS_FLOW_VERSION
from src.REPORT.provenance import (
    DEFAULT_PADDING_BP,
    PADDING_NORMALIZATION_VERSION,
    make_provenance,
    validate_padding,
)

logger = logging.getLogger(__name__)

_PROJECT_ROOT = find_root(__file__, "config.toml")

_UCSC_TO_GRCH = {"hg38": "grch38", "hg19": "grch37"}

_VENDOR_DISPLAY = {
    "agilent": "Agilent",
    "roche": "Roche",
    "twist": "Twist",
    "idt": "IDT",
    "illumina": "Illumina",
    "mgi": "MGI",
}

_SERIES_MAP = {
    "agilent_sureselect": "SureSelect",
    "agilent_cre": "CRE",
    "roche_seqcap_medexome": "SeqCap MedExome",
    "roche_seqcap_v3": "SeqCap v3",
    "roche_kapa": "KAPA HyperExome",
    "twist_exome": "Exome",
    "twist_core": "Core Exome",
    "twist_comprehensive": "Comprehensive",
    "twist_refseq": "RefSeq Exome",
    "idt_xgen": "xGen",
    "illumina_trusight": "TruSight",
    "illumina_truseq": "TruSeq",
    "illumina_nextera": "Nextera",
    "illumina_ampliseq": "AmpliSeq",
    "illumina_exome": "Exome",
    "mgi_easy": "DNBSEQ Easy Exome",
}

_VARIANT_FLAGS = {
    "_cosmic": "+COSMIC",
    "_mito": "+Mito",
    "_empirical": " (Empirical)",
    "_expanded": " (Expanded)",
    "_focused": " (Focused)",
    "_rapid": " (Rapid)",
    "_dna": " (DNA)",
}

_VERSION_PATTERNS = [
    r"_v([\d]+(?:\.[\d]+)?)_",  # _v6_ or _v1.2_
    r"_([\d]+\.[\d]+)_",        # _2.0_
    r"_v([\d.]+)$",             # trailing _v2 or _v1.2
    r"_([\d]+\.[\d]+)$",        # trailing _2.0
]


def parse_panel_meta(name: str) -> dict[str, Any]:
    """Parse vendor/series/version/flags from a benchmark panel name."""
    base = re.sub(r"_(hg\d+|grch\d+)$", "", name)

    vendor_key = next(
        (v for v in _VENDOR_DISPLAY if base.startswith(v + "_")), None
    )
    vendor = _VENDOR_DISPLAY.get(vendor_key, "Other") if vendor_key else "Other"

    series = "Unknown"
    for prefix, label in sorted(_SERIES_MAP.items(), key=lambda x: -len(x[0])):
        if base.startswith(prefix):
            series = label
            break

    version: str | None = None
    for pat in _VERSION_PATTERNS:
        m = re.search(pat, base)
        if m:
            version = m.group(1)
            break

    flags = [lbl for flag, lbl in _VARIANT_FLAGS.items() if flag in base]

    parts = [vendor, series]
    if version:
        parts.append(f"v{version}")
    if flags:
        parts.append("/".join(flags))

    return {
        "vendor": vendor,
        "series": series,
        "version": version,
        "flags": flags,
        "display": " ".join(parts),
    }


def _bed_total_bp(bed_path: Path) -> int:
    """Sum (end - start) after merging overlapping intervals per chromosome."""
    chrom_ivs: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with open(bed_path) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            try:
                chrom_ivs[parts[0]].append((int(parts[1]), int(parts[2])))
            except ValueError:
                pass
    total = 0
    for ivs in chrom_ivs.values():
        for start, end in _merge_intervals(ivs):
            total += end - start
    return total


def _cache_key(
    bed_path: Path, clinvar_path: Path, gtf_path: Path,
    padding: int = DEFAULT_PADDING_BP,
    genome_build: str | None = None,
    gene_threshold: float | None = None,
) -> str:
    """Hash BED, ClinVar, GTF and padded-reference identities plus filter policy."""
    from src.PROCESS.io.coding_reference import CDS_REFERENCE_VERSION

    report_cfg = CONFIG.get("report", {})
    param_str = (
        f"gene_threshold={gene_threshold if gene_threshold is not None else report_cfg.get('mane_cds_coverage_threshold', DEFAULT_PRIMARY_CDS_THRESHOLD)}"
        f"|cds_reference_version={CDS_REFERENCE_VERSION}"
        f"|analysis_flow_version={ANALYSIS_FLOW_VERSION}|feature=CDS"
        f"|max_len={report_cfg.get('max_variant_length', 20)}"
        f"|revstat={sorted(report_cfg.get('allowed_clnrevstat', []))}"
        f"|clnsig_prefixes={sorted(report_cfg.get('pathogenic_clnsig_prefixes', ['Pathogenic', 'Likely_pathogenic']))}"
        f"|clnsig_allow_list={sorted(report_cfg.get('pathogenic_clnsig_allow_list', DEFAULT_PATHOGENIC_CLNSIG_ALLOW_LIST))}"
        f"|clinvar_bed_mode=selected_gene_union"
        f"|padding_bp={validate_padding(padding)}|coverage_policy=coordinate_overlap"
    )
    if validate_padding(padding) > 0:
        param_str += f"|padding_normalization_version={PADDING_NORMALIZATION_VERSION}"
    parts: list[str] = [param_str]
    sources = [bed_path, clinvar_path, gtf_path]
    try:
        hgnc_path = Path(get_from_name(CONFIG, "datasets", "HGNC")["path"])
        sources.append(hgnc_path if hgnc_path.is_absolute() else _PROJECT_ROOT / hgnc_path)
    except ValueError:
        pass  # Alias matching is disabled when no HGNC dataset is configured.
    if validate_padding(padding) > 0:
        build = genome_build or ("grch37" if "lift37" in str(gtf_path).lower() else "grch38")
        fai_path = _resolve_fai_path(build)
        if not fai_path.is_file():
            raise FileNotFoundError(f"FASTA index (.fai) required for padding: {fai_path}")
        sources.append(fai_path)
    for p in sources:
        rp = p.resolve()
        parts.append(str(rp))
        if rp.exists():
            st = rp.stat()
            parts.append(f"mtime={st.st_mtime}")
            parts.append(f"size={st.st_size}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def _batch_cache_dir(genome_build: str) -> Path:
    cfg = CONFIG.get("cache", {})
    base = _PROJECT_ROOT / cfg.get("cache_dir", "cache")
    return base / "batch" / genome_build


def _get_gtf_path(genome_build: str) -> Path:
    gtf_name = "genecode_v48lift37" if genome_build == "grch37" else "gencode_v48"
    info = get_from_name(CONFIG, "datasets", gtf_name)
    return _PROJECT_ROOT / info["path"]


def _get_clinvar_path(genome_build: str) -> Path:
    report_cfg = CONFIG.get("report", {})
    vcf_key = f"clinvar_vcf_{genome_build}"
    clinvar_name = report_cfg.get(
        vcf_key, f"clinvarV{'37' if genome_build == 'grch37' else '38'}"
    )
    info = get_from_name(CONFIG, "datasets", clinvar_name)
    return _PROJECT_ROOT / info["path"]


def _composite_score(summary: dict[str, Any]) -> float:
    return compute_composite_score(summary)


def run_batch(
    genome_build: str,
    force: bool = False,
    project_root: Path | None = None,
    padding: int = DEFAULT_PADDING_BP,
    exon_cover_pct: float | None = None,
) -> list[dict[str, Any]]:
    """
    Run ClinVar + MANE analysis for all benchmark_panels of the given build.

    ClinVar VCF and GTF are loaded once per build. Per-panel summaries
    are cached as Parquet; subsequent runs skip recomputation on cache hit.

    Args:
        genome_build: "grch38" or "grch37".
        force: If True, ignore existing cache and recompute.
        project_root: Project root (auto-detected if None).

    Returns:
        List of per-panel result dicts, sorted by composite_score descending.
        Each dict has: name, label, genome_build, bed_path, total_bp, meta, summary.
    """
    root = project_root or _PROJECT_ROOT
    padding = validate_padding(padding)
    threshold = validate_cds_threshold(
        exon_cover_pct if exon_cover_pct is not None else float(
            CONFIG.get("report", {}).get(
                "mane_cds_coverage_threshold", DEFAULT_PRIMARY_CDS_THRESHOLD
            )
        )
    )
    work_dir = Path(CONFIG["work_dir"]) if "work_dir" in CONFIG else root

    ucsc_genome = "hg38" if genome_build == "grch38" else "hg19"
    panels = [p for p in CONFIG.get("benchmark_panels", []) if p["genome"] == ucsc_genome]
    if not panels:
        logger.warning("No benchmark_panels found for %s", genome_build)
        return []

    clinvar_path = _get_clinvar_path(genome_build)
    gtf_path = _get_gtf_path(genome_build)
    cache_base = _batch_cache_dir(genome_build)
    cache_base.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] ClinVar VCF parsing ({genome_build})...")
    filtered_clinvar_df = parse_and_filter_clinvar(root, genome_build)
    print(f"       Pathogenic variants: {filtered_clinvar_df.height:,}")

    print(f"[2/3] Loading GTF ({genome_build})...")
    gtf = load_mane_gtf(genome_build, "CDS")
    trconv = TRConverter(genome_build)
    trconv.load_TR()

    print(f"[3/3] Processing {len(panels)} panels...")
    results: list[dict[str, Any]] = []

    for i, panel in enumerate(panels, 1):
        name = panel["name"]
        label = panel.get("label", name)
        bed_path = work_dir / panel["path"]

        if not bed_path.exists():
            print(f"  [{i}/{len(panels)}] SKIP (missing): {name}")
            continue

        key = _cache_key(bed_path, clinvar_path, gtf_path, padding, genome_build, threshold)
        cache_file = cache_base / f"{name}_{key}.parquet"

        summary: dict[str, Any] | None = None
        if not force and cache_file.exists():
            try:
                row = pl.read_parquet(cache_file).row(0, named=True)
                summary = row
                print(f"  [{i}/{len(panels)}] CACHE: {name}")
            except Exception:
                summary = None

        if summary is None:
            print(f"  [{i}/{len(panels)}] Computing: {name} ...")
            cv_result = intersect_clinvar_variants(
                filtered_clinvar_df, bed_path, genome_build,
                bed_mode="selected_gene_union",
                normalization_padding_bp=padding, gene_threshold=threshold,
            )
            cv_all = compute_cv_all_stats(cv_result)
            mane_result = run_mane_for_bed(
                genome_build, bed_path, gtf, trconv,
                normalization_padding_bp=padding,
                exon_cover_pct=threshold,
            )
            cv_gene = compute_clinvar_gene_stats(cv_result)
            mn_gene = build_merged_mane_cds(
                mane_result["full_df"], bed_path,
                normalization_padding_bp=padding,
                coverage_threshold=threshold,
                genome_build=genome_build,
            )
            merged, _ = merge_gene_stats_mane_only(cv_gene, mn_gene)
            summary = compute_integrated_summary(merged)
            summary.update(cv_all)
            completeness = compute_mane_completeness_metrics(
                mane_result["representative_cds_df"]
            )
            summary.update({
                "mane_total_genes": completeness["total_genes"],
                "mane_total_transcripts": completeness["total_transcripts"],
                "mane_genes_any_cds_covered": completeness["genes_with_any_cds_covered"],
                "mane_genes_all_cds_complete": completeness["genes_with_all_cds_complete"],
                "mane_transcripts_all_cds_complete": completeness["transcripts_with_all_cds_complete"],
                "mane_partially_covered_genes": completeness["partially_covered_genes"],
                "mane_completely_uncovered_genes": completeness["completely_uncovered_genes"],
                "mane_continuous_cds_bp_pct": completeness["continuous_cds_bp_coverage_pct"],
            })
            try:
                pl.DataFrame([summary]).write_parquet(cache_file)
            except Exception as exc:
                logger.warning("Cache write failed for %s: %s", name, exc)

        total_bp = _bed_total_bp(bed_path)
        meta = parse_panel_meta(name)
        probe_detection = detect_probe_bed(bed_path, gtf)

        provenance = make_provenance(
            bed_path, genome_build, padding, "batch",
            intervals_transformed=padding > 0,
            intervals_merged=padding > 0,
            extra={
                "summary": summary,
                "composite_score": _composite_score(summary),
                "cds_coverage_threshold": threshold,
            },
        )
        results.append({
            "name": name,
            "label": label,
            "genome_build": genome_build,
            "bed_path": bed_path,
            "total_bp": total_bp,
            "meta": meta,
            "summary": summary,
            "composite_score": _composite_score(summary),
            "probe_detection": probe_detection,
            "provenance": provenance,
        })

    results.sort(key=lambda r: r["composite_score"], reverse=True)
    return results
