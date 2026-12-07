"""
IGV-reports integration for visualizing uncovered regions.

Generates interactive HTML reports with embedded IGV genome views for
ClinVar variants and MANE CDS regions that are not fully covered.
Only generates for genes with partial (not total) coverage gaps.
"""

import argparse
import logging
import math
import random
import time
from pathlib import Path
from typing import Any

import polars as pl

from src.CONFIG.loader import CONFIG, find_root, get_from_name
from src.REPORT.vcf_utils import parse_mc_types

logger = logging.getLogger(__name__)

_DEFAULT_MAX_REGIONS = 300
_DEFAULT_REGIONS_PER_PAGE = 10
_DEFAULT_FLANKING_BP = 1000
_DEFAULT_GENERATION_TIMEOUT_SEC = 120


def _get_igv_config() -> dict[str, Any]:
    """
    Load IGV report configuration from config.toml.

    Returns:
        Dict with max_regions, regions_per_page, flanking_bp, enabled.
    """
    cfg = CONFIG.get("igv_reports", {})
    return {
        "max_regions": cfg.get("max_regions", _DEFAULT_MAX_REGIONS),
        "regions_per_page": cfg.get("regions_per_page", _DEFAULT_REGIONS_PER_PAGE),
        "flanking_bp": cfg.get("flanking_bp", _DEFAULT_FLANKING_BP),
        "enabled": cfg.get("enabled", True),
        "generation_timeout_sec": cfg.get("generation_timeout_sec", _DEFAULT_GENERATION_TIMEOUT_SEC),
    }


def _resolve_local_fasta(genome_build: str) -> Path | None:
    """
    Resolve a local uncompressed FASTA file with .fai index for igv-reports.

    Looks for the uncompressed .fa first (needed by igv-reports).
    Falls back to decompressing .fa.gz if only compressed version exists.

    Args:
        genome_build: "grch37" or "grch38".

    Returns:
        Path to usable FASTA file, or None if unavailable.
    """
    fasta_name = "fastaV37" if genome_build == "grch37" else "fastaV38"
    try:
        root = find_root(__file__, "config.toml")
        fasta_info = get_from_name(CONFIG, "datasets", fasta_name)
        gz_path = root / fasta_info["path"]
    except Exception:
        logger.warning("FASTA config not found for %s", genome_build)
        return None

    fa_path = gz_path.with_suffix("") if str(gz_path).endswith(".gz") else gz_path
    fai_path = Path(str(fa_path) + ".fai")

    if fa_path.exists() and fai_path.exists():
        return fa_path

    if fa_path.exists() and not fai_path.exists():
        logger.info("FASTA index missing, creating with samtools: %s", fai_path)
        import subprocess
        try:
            subprocess.run(["samtools", "faidx", str(fa_path)], check=True, capture_output=True)
            if fai_path.exists():
                return fa_path
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            logger.warning("samtools faidx failed: %s", exc)

    if gz_path.exists() and not fa_path.exists():
        logger.info("Decompressing FASTA: %s -> %s", gz_path, fa_path)
        import gzip
        import shutil
        try:
            with gzip.open(gz_path, "rb") as fin, open(fa_path, "wb") as fout:
                shutil.copyfileobj(fin, fout)
            import subprocess
            subprocess.run(["samtools", "faidx", str(fa_path)], check=True, capture_output=True)
            if fai_path.exists():
                return fa_path
        except Exception as exc:
            logger.warning("FASTA decompress/index failed: %s", exc)

    logger.warning("Local FASTA not available for %s, will use remote genome", genome_build)
    return None


def select_clinvar_regions(
    variants_df: pl.DataFrame,
    max_regions: int | None = None,
) -> pl.DataFrame:
    """
    Randomly select uncovered ClinVar variants for IGV visualization.

    Only includes genes with partial coverage (some covered, some not).
    Excludes genes where ALL variants are uncovered.
    Returns a random sample of up to max_regions uncovered variants.

    Args:
        variants_df: ClinVar result DataFrame with CHROM, POS, REF, ALT,
                     GENE, covered columns.
        max_regions: Maximum number of regions to return.

    Returns:
        Randomly sampled DataFrame of uncovered variants from partially-covered genes.
    """
    if max_regions is None:
        max_regions = _get_igv_config()["max_regions"]

    if variants_df.is_empty() or "covered" not in variants_df.columns:
        return pl.DataFrame()

    gene_stats = (
        variants_df
        .group_by("GENE")
        .agg(
            pl.col("covered").sum().alias("covered_count"),
            pl.len().alias("total_count"),
        )
        .with_columns(
            (pl.col("total_count") - pl.col("covered_count")).alias("uncovered_count"),
        )
    )

    partial_genes = gene_stats.filter(
        (pl.col("covered_count") > 0) & (pl.col("uncovered_count") > 0)
    )

    if partial_genes.is_empty():
        return pl.DataFrame()

    partial_gene_list = partial_genes["GENE"].to_list()

    uncovered = variants_df.filter(
        (~pl.col("covered")) & pl.col("GENE").is_in(partial_gene_list)
    )

    n = min(max_regions, uncovered.height)
    if n <= 0:
        return pl.DataFrame()
    indices = random.sample(range(uncovered.height), n)
    return uncovered[indices]


def select_mane_regions(
    cds_df: pl.DataFrame,
    max_regions: int | None = None,
) -> pl.DataFrame:
    """
    Randomly select uncovered MANE CDS regions for IGV visualization.

    Only includes genes with partial coverage (some CDS covered, some not).
    Excludes genes where ALL CDS are uncovered.
    Returns a random sample of up to max_regions uncovered CDS.

    Args:
        cds_df: Representative CDS DataFrame with seqname, start, end,
                gene_name, fraction, covered columns.
        max_regions: Maximum number of regions to return.

    Returns:
        Randomly sampled DataFrame of uncovered CDS from partially-covered genes.
    """
    if max_regions is None:
        max_regions = _get_igv_config()["max_regions"]

    if cds_df.is_empty() or "covered" not in cds_df.columns:
        return pl.DataFrame()

    gene_stats = (
        cds_df
        .group_by("gene_name")
        .agg(
            pl.col("covered").sum().alias("covered_count"),
            pl.len().alias("total_count"),
        )
        .with_columns(
            (pl.col("total_count") - pl.col("covered_count")).alias("uncovered_count"),
        )
    )

    partial_genes = gene_stats.filter(
        (pl.col("covered_count") > 0) & (pl.col("uncovered_count") > 0)
    )

    if partial_genes.is_empty():
        return pl.DataFrame()

    partial_gene_list = partial_genes["gene_name"].to_list()

    uncovered = cds_df.filter(
        (~pl.col("covered")) & pl.col("gene_name").is_in(partial_gene_list)
    )

    n = min(max_regions, uncovered.height)
    if n <= 0:
        return pl.DataFrame()
    indices = random.sample(range(uncovered.height), n)
    return uncovered[indices]


def paginate_regions(
    regions_df: pl.DataFrame,
    per_page: int | None = None,
) -> list[pl.DataFrame]:
    """
    Split region DataFrame into pages.

    Args:
        regions_df: DataFrame of regions.
        per_page: Max regions per page.

    Returns:
        List of DataFrames, one per page.
    """
    if per_page is None:
        per_page = _get_igv_config()["regions_per_page"]

    if regions_df.is_empty():
        return []

    total = regions_df.height
    n_pages = math.ceil(total / per_page)

    return [
        regions_df.slice(i * per_page, per_page)
        for i in range(n_pages)
    ]


def _detect_fasta_chr_prefix(fasta_path: Path) -> bool:
    """
    Detect whether a FASTA file uses chr prefix by reading its .fai index.

    Args:
        fasta_path: Path to FASTA file (must have .fai alongside).

    Returns:
        True if FASTA uses chr prefix (e.g. chr1), False otherwise (e.g. 1).
    """
    fai_path = Path(str(fasta_path) + ".fai")
    if fai_path.exists():
        with open(fai_path) as fh:
            for line in fh:
                name = line.split("\t")[0]
                return name.startswith("chr")

    with open(fasta_path) as fh:
        for line in fh:
            if line.startswith(">"):
                return line[1:].split()[0].startswith("chr")
    return False


def _normalize_chrom(chrom: str, target_has_chr: bool) -> str:
    """Normalize a chromosome name to match the target convention."""
    has_chr = chrom.startswith("chr")
    if target_has_chr and not has_chr:
        return f"chr{chrom}"
    if not target_has_chr and has_chr:
        return chrom[3:]
    return chrom


def _normalize_bed_file(
    bed_path: Path,
    target_has_chr: bool,
    output_path: Path,
) -> Path:
    """
    Create a copy of a BED file with chromosome names normalized.

    Args:
        bed_path: Original BED file.
        target_has_chr: Whether the target uses chr prefix.
        output_path: Path for the normalized copy.

    Returns:
        Path to the normalized BED file.
    """
    import gzip
    open_fn = gzip.open if str(bed_path).endswith(".gz") else open
    lines: list[str] = []
    with open_fn(bed_path, "rt") as fh:
        for line in fh:
            stripped = line.rstrip("\n")
            if not stripped or stripped.startswith("#") or stripped.startswith("track") or stripped.startswith("browser"):
                lines.append(stripped)
                continue
            fields = stripped.split("\t")
            fields[0] = _normalize_chrom(fields[0], target_has_chr)
            lines.append("\t".join(fields))
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def _write_clinvar_sites_tsv(
    regions_df: pl.DataFrame,
    output_path: Path,
    fasta_has_chr: bool = False,
) -> Path:
    """Write ClinVar variant regions as a TSV with headers for GenericTable.

    Includes GENE, ALLELE_ID, CLNSIG, MC_TYPE columns for igv-reports info display.

    Args:
        regions_df: ClinVar regions DataFrame.
        output_path: TSV output path.
        fasta_has_chr: Whether to use chr prefix.

    Returns:
        Path to the written TSV file.
    """
    header = "CHROM\tSTART\tEND\tGENE\tALLELE_ID\tCLNSIG\tMC_TYPE"
    lines: list[str] = [header]
    for row in regions_df.iter_rows(named=True):
        chrom = _normalize_chrom(str(row["CHROM"]), fasta_has_chr)
        pos = int(row["POS"])
        start = pos - 1
        ref_len = len(str(row.get("REF", "N")))
        alt_len = len(str(row.get("ALT", "N")))
        end = start + max(ref_len, alt_len)
        gene = row.get("GENE", ".")
        allele_id = str(row.get("ALLELE_ID", "")) or "."
        clnsig = row.get("CLNSIG", ".")
        mc_type = ", ".join(parse_mc_types(row.get("MC", "")))
        lines.append(f"{chrom}\t{start}\t{end}\t{gene}\t{allele_id}\t{clnsig}\t{mc_type}")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def _write_clinvar_sites_bed(
    regions_df: pl.DataFrame,
    output_path: Path,
    fasta_has_chr: bool = False,
) -> Path:
    """Write ClinVar variant regions as a BED file, matching FASTA chr convention."""
    lines: list[str] = []
    for row in regions_df.iter_rows(named=True):
        chrom = _normalize_chrom(str(row["CHROM"]), fasta_has_chr)
        pos = int(row["POS"])
        start = pos - 1
        ref_len = len(str(row.get("REF", "N")))
        alt_len = len(str(row.get("ALT", "N")))
        end = start + max(ref_len, alt_len)
        gene = row.get("GENE", ".")
        clnsig = row.get("CLNSIG", ".")
        lines.append(f"{chrom}\t{start}\t{end}\t{gene}\t{clnsig}")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def _write_mane_sites_bed(
    regions_df: pl.DataFrame,
    output_path: Path,
    fasta_has_chr: bool = False,
) -> Path:
    """Write MANE CDS regions as a BED file, matching FASTA chr convention."""
    lines: list[str] = []
    for row in regions_df.iter_rows(named=True):
        chrom = _normalize_chrom(str(row["seqname"]), fasta_has_chr)
        start = int(row["start"])
        end = int(row["end"])
        gene = row.get("gene_name", ".")
        fraction = row.get("fraction", 0.0)
        lines.append(f"{chrom}\t{start}\t{end}\t{gene}\t{fraction:.2f}")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def _write_transcript_bed(
    genome_build: str,
    gene_names: list[str],
    output_path: Path,
    fasta_has_chr: bool = False,
    feature: str = "CDS",
) -> Path | None:
    """
    Write MANE representative transcript regions as a BED file for IGV tracks.

    Args:
        genome_build: "grch37" or "grch38".
        gene_names: Gene symbols to include.
        output_path: BED output path.
        fasta_has_chr: Whether to use chr prefix.
        feature: GTF feature type.

    Returns:
        Path to generated BED, or None on failure.
    """
    try:
        from src.REPORT.mane_coverage import load_mane_gtf
    except ImportError:
        logger.warning("Could not import mane_coverage for transcript track")
        return None

    try:
        gtf = load_mane_gtf(genome_build, feature)
        df = gtf.df
        if df.is_empty():
            return None

        filtered = df.filter(pl.col("gene_name").is_in(gene_names))
        if filtered.is_empty():
            return None

        lines: list[str] = []
        for row in filtered.iter_rows(named=True):
            chrom = _normalize_chrom(str(row["seqname"]), fasta_has_chr)
            start = int(row["start"])
            end = int(row["end"])
            gene = row.get("gene_name", ".")
            tr_id = row.get("transcript_id", ".")
            lines.append(f"{chrom}\t{start}\t{end}\t{gene}|{tr_id}\t0")

        if not lines:
            return None
        output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return output_path
    except Exception as exc:
        logger.warning("Failed to generate transcript BED track: %s", exc)
        return None


def _resolve_repeatmasker_path(genome_build: str) -> Path | None:
    """
    Resolve RepeatMasker BED file for the given genome build.

    Args:
        genome_build: "grch37" or "grch38".

    Returns:
        Path to RepeatMasker BED, or None if unavailable.
    """
    name = "repeatmasker_hg38" if genome_build == "grch38" else "repeatmasker_hg19"
    try:
        root = find_root(__file__, "config.toml")
        info = get_from_name(CONFIG, "datasets", name)
        rm_path = root / info["path"]
        if rm_path.exists():
            return rm_path
    except (KeyError, FileNotFoundError, OSError):
        pass
    return None


def _build_igv_args(
    sites_file: Path,
    output_html: Path,
    fasta_path: Path | None,
    genome_id: str | None,
    tracks: list[str],
    flanking_bp: int,
    use_generic_table: bool,
    title: str,
) -> "argparse.Namespace":
    """Build argparse.Namespace for igv-reports create_report().

    Args:
        sites_file: BED/TSV file of variant sites.
        output_html: Output HTML path.
        fasta_path: Local FASTA path (None to use remote genome).
        genome_id: Remote genome ID (None when using local FASTA).
        tracks: List of track file paths.
        flanking_bp: Flanking region in bp.
        use_generic_table: Whether to use GenericTable mode (TSV input).
        title: Report title.

    Returns:
        Configured Namespace for igv-reports.
    """
    return argparse.Namespace(
        sites=str(sites_file),
        fasta_=None,
        fasta=str(fasta_path) if fasta_path else None,
        twobit=None,
        genome=genome_id,
        type=None,
        ideogram=None,
        tracks=tracks if tracks else None,
        track_config=None,
        roi=None,
        sort=None,
        template=None,
        output=str(output_html),
        info_columns=["GENE", "ALLELE_ID", "CLNSIG", "MC_TYPE"] if use_generic_table else None,
        info_columns_prefixes=None,
        sampleinfo=None,
        samples=None,
        sample_columns=None,
        flanking=flanking_bp,
        window=None,
        standalone=True,
        title=title,
        header=None,
        footer=None,
        sequence=1 if use_generic_table else None,
        begin=2 if use_generic_table else None,
        end=3 if use_generic_table else None,
        zero_based=True if use_generic_table else False,
        idlink=None,
        exclude_flags=1536,
        no_embed=False,
        subsample=None,
        maxlen=10000,
        translate_sequence_track=False,
        tabulator=False,
        filter_config=None,
        merge_overlaps=False,
    )


def generate_igv_reports(
    regions_df: pl.DataFrame,
    region_type: str,
    genome_build: str,
    output_dir: str | Path,
    user_bed_path: str | Path | None = None,
) -> list[Path]:
    """
    Generate paginated IGV-reports HTML files for uncovered regions.

    Args:
        regions_df: DataFrame of regions to visualize.
        region_type: "clinvar" or "mane".
        genome_build: "grch37" or "grch38".
        output_dir: Output directory for HTML files.
        user_bed_path: Optional user BED file to include as track.

    Returns:
        List of paths to generated HTML files.
    """
    try:
        from igv_reports.report import create_report
    except ImportError:
        logger.warning("igv-reports not installed, skipping IGV report generation")
        return _generate_fallback_reports(regions_df, region_type, genome_build, output_dir)

    config = _get_igv_config()
    if not config["enabled"]:
        return []

    output_dir = Path(output_dir)
    igv_dir = output_dir / "igv"
    igv_dir.mkdir(parents=True, exist_ok=True)

    pages = paginate_regions(regions_df, config["regions_per_page"])
    if not pages:
        return []

    fasta_path = _resolve_local_fasta(genome_build)
    genome_id = "hg19" if genome_build == "grch37" else "hg38"
    use_local_fasta = fasta_path is not None

    if use_local_fasta:
        fasta_has_chr = _detect_fasta_chr_prefix(fasta_path)
    else:
        fasta_has_chr = True

    norm_user_bed: Path | None = None
    if user_bed_path and Path(user_bed_path).exists() and use_local_fasta:
        norm_user_bed = igv_dir / "user_bed_norm.bed"
        _normalize_bed_file(Path(user_bed_path), fasta_has_chr, norm_user_bed)

    generated: list[Path] = []

    for page_idx, page_df in enumerate(pages, 1):
        output_html = igv_dir / f"igv_report_page{page_idx}.html"

        use_generic_table = False
        if region_type == "clinvar":
            sites_file = igv_dir / f"sites_page{page_idx}.tsv"
            _write_clinvar_sites_tsv(page_df, sites_file, fasta_has_chr=fasta_has_chr)
            use_generic_table = True
        else:
            sites_file = igv_dir / f"sites_page{page_idx}.bed"
            _write_mane_sites_bed(page_df, sites_file, fasta_has_chr=fasta_has_chr)

        tracks = []
        if norm_user_bed and norm_user_bed.exists():
            tracks.append(str(norm_user_bed))
        elif user_bed_path and Path(user_bed_path).exists():
            tracks.append(str(user_bed_path))

        try:
            args = _build_igv_args(
                sites_file=sites_file,
                output_html=output_html,
                fasta_path=fasta_path if use_local_fasta else None,
                genome_id=None if use_local_fasta else genome_id,
                tracks=tracks,
                flanking_bp=config["flanking_bp"],
                use_generic_table=use_generic_table,
                title=f"Uncovered Regions — {region_type.title()} (Page {page_idx}/{len(pages)})",
            )
            logger.info("Generating IGV report page %d/%d: %s", page_idx, len(pages), output_html)

            create_report(args)

            if not _wait_for_file_ready(output_html, timeout_sec=config["generation_timeout_sec"]):
                logger.warning("IGV report page %d may be incomplete (timeout)", page_idx)

            generated.append(output_html)
            logger.info("Generated IGV report: %s", output_html)
        except Exception as exc:
            logger.error("Failed to generate IGV report page %d: %s", page_idx, exc)

    return generated


def _wait_for_file_ready(
    file_path: Path,
    timeout_sec: int = 120,
    poll_interval: float = 1.0,
    stable_checks: int = 2,
) -> bool:
    """
    Wait until a file exists and its size has stabilised (no longer being written).

    Uses progressive polling: checks file size at intervals and considers the
    file ready once the size stays constant across stable_checks consecutive polls.

    Args:
        file_path: Path to the file to watch.
        timeout_sec: Maximum seconds to wait.
        poll_interval: Seconds between size checks.
        stable_checks: Number of consecutive same-size checks to confirm readiness.

    Returns:
        True if the file is ready, False if timed out.
    """
    deadline = time.monotonic() + timeout_sec
    prev_size = -1
    stable_count = 0

    while time.monotonic() < deadline:
        if file_path.exists():
            current_size = file_path.stat().st_size
            if current_size > 0:
                if current_size == prev_size:
                    stable_count += 1
                    if stable_count >= stable_checks:
                        return True
                else:
                    stable_count = 0
                prev_size = current_size
        time.sleep(poll_interval)

    return file_path.exists() and file_path.stat().st_size > 0


def _generate_fallback_reports(
    regions_df: pl.DataFrame,
    region_type: str,
    genome_build: str,
    output_dir: str | Path,
) -> list[Path]:
    """
    Generate simple HTML tables as fallback when igv-reports is not available.

    Args:
        regions_df: DataFrame of regions.
        region_type: "clinvar" or "mane".
        genome_build: "grch37" or "grch38".
        output_dir: Output directory.

    Returns:
        List of paths to generated HTML files.
    """
    config = _get_igv_config()
    output_dir = Path(output_dir)
    igv_dir = output_dir / "igv"
    igv_dir.mkdir(parents=True, exist_ok=True)

    pages = paginate_regions(regions_df, config["regions_per_page"])
    if not pages:
        return []

    generated: list[Path] = []
    for page_idx, page_df in enumerate(pages, 1):
        output_html = igv_dir / f"igv_report_page{page_idx}.html"

        if region_type == "clinvar":
            cols = ["CHROM", "POS", "REF", "ALT", "GENE", "CLNSIG"]
        else:
            cols = ["seqname", "start", "end", "gene_name", "fraction"]
        display_cols = [c for c in cols if c in page_df.columns]
        df = page_df.select(display_cols) if display_cols else page_df

        header = "".join(f"<th>{c}</th>" for c in df.columns)
        rows = ""
        for row in df.iter_rows():
            cells = "".join(f"<td>{v}</td>" for v in row)
            rows += f"<tr>{cells}</tr>\n"

        html = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"><title>Uncovered Regions - Page {page_idx}/{len(pages)}</title>
<style>
body {{ font-family: sans-serif; max-width: 1000px; margin: 0 auto; padding: 20px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th {{ background: #0056b3; color: white; padding: 8px; }}
td {{ border: 1px solid #ddd; padding: 6px; text-align: center; }}
tr:hover {{ background: #f0f0f0; }}
.note {{ background: #fff3cd; padding: 12px; border-radius: 4px; margin: 15px 0; font-size: 13px; }}
</style></head>
<body>
<h2>Uncovered Regions — {region_type.title()} (Page {page_idx}/{len(pages)})</h2>
<p>Genome: {genome_build.upper()} | Regions: {df.height}</p>
<div class="note">igv-reports is not installed. Install it for interactive IGV genome views: <code>pip install igv-reports</code></div>
<table><thead><tr>{header}</tr></thead><tbody>{rows}</tbody></table>
</body></html>"""

        output_html.write_text(html, encoding="utf-8")
        generated.append(output_html)

    return generated


def run_igv_report_for_job(
    job_id: str,
    report_type: str,
    genome_build: str = "grch38",
) -> list[Path]:
    """
    Generate IGV reports for a completed report job (on-demand).

    If IGV HTML files already exist for the job, returns them without regeneration.
    Otherwise reads the existing report output to extract variant/CDS data,
    then generates IGV HTML reports from uncovered regions.
    Only supports "clinvar" and "mane" report types.

    Args:
        job_id: Completed report job ID.
        report_type: "clinvar" or "mane".
        genome_build: "grch37" or "grch38".

    Returns:
        List of paths to generated IGV HTML files.
    """
    if report_type not in ("clinvar", "mane"):
        raise ValueError(f"IGV reports are only supported for clinvar and mane (got '{report_type}')")

    from src.CONFIG.loader import find_root

    root = find_root(__file__, "config.toml")
    app_cfg = CONFIG.get("app", {})
    output_base = root / app_cfg.get("output_dir", "output/web")
    job_dir = output_base / job_id

    if not job_dir.exists():
        raise FileNotFoundError(f"Job output directory not found: {job_dir}")

    igv_dir = job_dir / "igv"
    if igv_dir.exists():
        existing = sorted(igv_dir.glob("igv_report_page*.html"))
        valid = [p for p in existing if p.stat().st_size > 0]
        if valid:
            logger.info("IGV reports already exist for job %s (%d pages), skipping generation", job_id, len(valid))
            return valid

    upload_base = root / app_cfg.get("upload_dir", "uploads")
    upload_dir = upload_base / job_id
    user_bed = _find_bed_file(upload_dir)

    tsv_path = _find_tsv_file(job_dir, report_type)
    if tsv_path is None:
        raise FileNotFoundError(f"No TSV detail file found for report type '{report_type}' in {job_dir}")

    regions_df = _load_regions_from_tsv(tsv_path, report_type)

    igv_dir = job_dir / "igv"
    igv_dir.mkdir(parents=True, exist_ok=True)

    return generate_igv_reports(
        regions_df=regions_df,
        region_type=report_type,
        genome_build=genome_build,
        output_dir=job_dir,
        user_bed_path=user_bed,
    )


def _find_bed_file(upload_dir: Path) -> Path | None:
    """Find the first BED file in the upload directory."""
    if not upload_dir.exists():
        return None
    for f in upload_dir.iterdir():
        if f.suffix in (".bed", ".gz", ".tsv", ".txt"):
            return f
    return None


def _find_tsv_file(job_dir: Path, report_type: str) -> Path | None:
    """Find the TSV detail file for a given report type."""
    name_map = {
        "clinvar": "clinvar_coverage_detail.tsv",
        "mane": "mane_coverage_detail.tsv",
    }
    tsv_name = name_map.get(report_type)
    if tsv_name:
        tsv_path = job_dir / tsv_name
        if tsv_path.exists():
            return tsv_path

    for f in job_dir.iterdir():
        if f.suffix == ".tsv":
            return f
    return None


def _load_regions_from_tsv(
    tsv_path: Path,
    report_type: str,
) -> pl.DataFrame:
    """
    Load regions from a TSV file and filter for uncovered regions
    from partially-covered genes.

    Args:
        tsv_path: Path to TSV detail file.
        report_type: "clinvar" or "mane".

    Returns:
        Randomly sampled DataFrame of uncovered regions.
    """
    df = pl.read_csv(tsv_path, separator="\t", infer_schema_length=0)

    str_cols = [c for c in ("ALLELE_ID", "MC") if c in df.columns]
    for c in str_cols:
        df = df.with_columns(pl.col(c).fill_null(""))

    bool_cols = [c for c in ("covered",) if c in df.columns]
    num_cols = [c for c in ("POS", "fraction", "start", "end") if c in df.columns]
    cast_exprs: list[pl.Expr] = []
    for c in bool_cols:
        cast_exprs.append(
            pl.when(pl.col(c).str.to_lowercase() == "true")
            .then(True).otherwise(False).alias(c)
        )
    for c in num_cols:
        cast_exprs.append(pl.col(c).cast(pl.Float64, strict=False).alias(c))
    if cast_exprs:
        df = df.with_columns(cast_exprs)

    if report_type == "clinvar":
        if "covered" in df.columns:
            return select_clinvar_regions(df)
    elif report_type == "mane":
        if "covered" in df.columns and "fraction" in df.columns:
            return select_mane_regions(df)

    return df
