"""
MANE Transcript-based BED coverage analysis module.

Intersects user BED file with GENCODE GTF to compute CDS-level coverage
for MANE (or fallback) transcripts.
"""

from pathlib import Path
from typing import Union

import pybedtools
import polars as pl
from pybedtools import BedTool

from src.PROCESS.io.GTF_Loader import GTFLoader
from src.PROCESS.io.coding_reference import CDS_REFERENCE_VERSION
from src.PROCESS.io.GTF_Loader import (
    SELECTION_CLASS_SELECT,
    SELECTION_CLASS_PLUS,
    SELECTION_CLASS_CANONICAL,
    SELECTION_CLASS_UNRESOLVED,
    SELECTION_TAG_RANKS,
)
from src.PROCESS.io.TRConverter import TRConverter
from src.CONFIG.loader import CONFIG, find_root, get_from_name
from src.CACHE.cache_manager import get_or_compute
from src.REPORT.panel_analysis import ANALYSIS_FLOW_VERSION, REFERENCE_POLICY
from src.REPORT.provenance import (
    DEFAULT_PADDING_BP,
    PADDING_NORMALIZATION_VERSION,
    make_provenance,
    validate_padding,
)


DEFAULT_PRIMARY_CDS_THRESHOLD = 0.5
SENSITIVITY_CDS_THRESHOLD = 0.9


def validate_cds_threshold(threshold: float | None) -> float:
    """Validate the raw gene feature-union overlap selection threshold."""
    value = DEFAULT_PRIMARY_CDS_THRESHOLD if threshold is None else float(threshold)
    if not 0.0 <= value <= 1.0:
        raise ValueError("CDS coverage threshold must be between 0 and 1")
    return value


def apply_cds_coverage_threshold(df: pl.DataFrame, threshold: float | None) -> pl.DataFrame:
    """Compatibility flag: a feature is complete only at 100%.

    The supplied threshold is validated but applies to gene selection in the
    shared panel pipeline; it must never mark partial features complete.
    """
    validate_cds_threshold(threshold)
    return df.with_columns((pl.col("fraction") >= 1.0).alias("covered"))


def _resolve_gtf_path(genome_build: str) -> str:
    """
    Return GENCODE GTF path for the given genome build.

    Args:
        genome_build: "grch37" or "grch38".

    Returns:
        GTF file path string.
    """
    if genome_build not in ("grch37", "grch38"):
        raise ValueError("genome_build must be 'grch37' or 'grch38'.")
    gtf_name = "genecode_v48lift37" if genome_build == "grch37" else "gencode_v48"
    return get_from_name(CONFIG, "datasets", gtf_name)["path"]


def build_mane_metadata(
    genome_build: str,
    feature: str,
    normalization_padding_bp: int,
    threshold: float,
    bed_path: str | Path | None = None,
    entry_point: str = "mane",
) -> dict[str, str | int | float]:
    """Return reproducibility metadata for a GENCODE embedded-MANE run."""
    gtf_path = _resolve_gtf_path(genome_build)
    metadata: dict[str, str | int | float | bool | list | dict] = {
        "genome_build": genome_build.upper(),
        "annotation_source": "GENCODE",
        "annotation_release": "v48",
        "gtf_filename": Path(gtf_path).name,
        "mane_definition_source": "GENCODE v48 embedded MANE annotation",
        "feature": feature,
        "padding_bp": validate_padding(normalization_padding_bp),
        "threshold": threshold,
        **REFERENCE_POLICY,
        "bed_coverage_padding_bp": 0,
        "bed_as_supplied": True,
        "analysis_flow_version": ANALYSIS_FLOW_VERSION,
        "metric_definition": (
            "MANE Select transcript CDS coverage"
            if feature == "CDS" else
            "Exploratory MANE Select transcript exon coverage"
        ),
        "metric_definition_version": f"mane-select-{feature.lower()}-v2",
        "cds_reference_version": CDS_REFERENCE_VERSION,
        "cds_definition": "union of CDS and annotated stop_codon within the same transcript",
        "missing_stop_codon_policy": "retain annotated CDS without inventing stop coordinates",
    }
    if bed_path is not None:
        metadata.update(make_provenance(
            bed_path, genome_build, normalization_padding_bp, entry_point,
            intervals_transformed=normalization_padding_bp > 0,
            intervals_merged=normalization_padding_bp > 0,
            extra={k: v for k, v in metadata.items() if k not in {"genome_build"}},
        ))
    return metadata


def load_mane_gtf(
    genome_build: str,
    feature: str = "CDS",
) -> GTFLoader:
    """
    Load GENCODE GTF and apply MANE tag ranking and clinical transcript filtering.

    Uses Parquet cache when enabled — avoids re-parsing the full GTF on repeat runs.

    Args:
        genome_build: "grch37" or "grch38".
        feature: GTF feature type ("CDS", "exon", "transcript").

    Returns:
        Preprocessed GTFLoader instance.
    """
    gtf_path = _resolve_gtf_path(genome_build)
    root = find_root(__file__, "config.toml")
    abs_gtf = root / gtf_path if not Path(gtf_path).is_absolute() else Path(gtf_path)

    def _do_load() -> pl.DataFrame:
        loader = GTFLoader(gtf_path)
        loader.load()
        loader.filter_by_feature(feature)
        loader.get_top_tag()
        loader.annotate_selection_classes()
        loader.filter_clinical_trs()
        return loader.df

    cached_df = get_or_compute(
        category="gtf",
        label=f"{genome_build}_{feature}_mane",
        sources=[abs_gtf],
        params={
            "genome_build": genome_build,
            "feature": feature,
            "selection_policy": "mane-selection-class-v1",
            "cds_reference_version": CDS_REFERENCE_VERSION,
        },
        compute_fn=_do_load,
    )

    gtf = GTFLoader.__new__(GTFLoader)
    gtf.gtf_path = gtf_path
    gtf.gtf_cols = ["seqname", "source", "feature", "start", "end", "score", "strand", "frame", "attribute"]
    gtf.df = cached_df
    return gtf


def _resolve_fai_path(genome_build: str) -> Path:
    """Resolve the configured FASTA index for one genome build."""
    if genome_build not in ("grch37", "grch38"):
        raise ValueError("genome_build must be 'grch37' or 'grch38'.")
    fasta_name = "fastaV37" if genome_build == "grch37" else "fastaV38"
    index_path = Path(get_from_name(CONFIG, "datasets", fasta_name)["index"])
    if index_path.is_absolute():
        return index_path
    return find_root(__file__, "config.toml") / index_path


def _infer_genome_build(gtf: GTFLoader) -> str:
    """Infer build from the configured GENCODE GTF path for legacy callers."""
    gtf_path = str(getattr(gtf, "gtf_path", "")).lower()
    if "lift37" in gtf_path:
        return "grch37"
    if "gencode.v48.basic" in gtf_path or "gencode_v48" in gtf_path:
        return "grch38"
    raise ValueError(
        "genome_build is required for padded BED normalization when it cannot "
        "be inferred from the GTF path"
    )


def load_all_cds_gtf(genome_build: str) -> GTFLoader:
    """Load/cache all GENCODE v48 basic CDS intervals without MANE filtering.

    This expensive reference is used only by explicit non-zero padding paths.
    No canonical/APPRIS selection is applied; MANE tags are retained solely to
    distinguish the protected MANE/MPC set from alternative transcripts.
    """
    from src.REPORT.padded_bed import MANE_TAGS

    gtf_path = _resolve_gtf_path(genome_build)
    root = find_root(__file__, "config.toml")
    abs_gtf = root / gtf_path if not Path(gtf_path).is_absolute() else Path(gtf_path)

    def _do_load() -> pl.DataFrame:
        loader = GTFLoader(gtf_path)
        loader.load()
        loader.filter_by_feature("CDS")
        return loader.df.select(
            "seqname", "feature", "start", "end", "gene_id",
            "transcript_id", "gene_name", "tags",
        )

    cached_df = get_or_compute(
        category="gtf",
        label=f"{genome_build}_CDS_all_transcripts",
        sources=[abs_gtf],
        params={
            "genome_build": genome_build,
            "feature": "CDS",
            "cds_reference_version": CDS_REFERENCE_VERSION,
            "transcript_filter": "none",
            "padding_normalization_version": PADDING_NORMALIZATION_VERSION,
            "mane_tags_retained": sorted(MANE_TAGS),
        },
        compute_fn=_do_load,
    )
    gtf = GTFLoader.__new__(GTFLoader)
    gtf.gtf_path = gtf_path
    gtf.gtf_cols = ["seqname", "source", "feature", "start", "end", "score", "strand", "frame", "attribute"]
    gtf.df = cached_df
    return gtf


def _open_bed(bed_path: Path, mode: str = "rt"):
    """Open a BED file, handling .gz transparently."""
    import gzip
    if str(bed_path).endswith(".gz"):
        return gzip.open(bed_path, mode)
    return open(bed_path, mode)


def _detect_user_bed_chr_prefix(bed_path: Path) -> bool:
    """
    Read first line of user BED file to detect chr prefix usage.

    Args:
        bed_path: BED file path (supports .gz).

    Returns:
        True if chr prefix is used.
    """
    with _open_bed(bed_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            return line.startswith("chr")
    return False


def _normalize_bed_chr_prefix(
    bed_path: Path,
    target_has_chr: bool,
) -> BedTool:
    """
    Normalize user BED to match GTF chr convention and return as BedTool.

    Always reads into memory to avoid passing .gz directly to bedtools.

    Args:
        bed_path: User BED file path (supports .gz).
        target_has_chr: Whether GTF uses chr prefix.

    Returns:
        Normalized BedTool object.
    """
    user_has_chr = _detect_user_bed_chr_prefix(bed_path)

    intervals = []
    with _open_bed(bed_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            chrom = fields[0]
            if user_has_chr != target_has_chr:
                if target_has_chr and not chrom.startswith("chr"):
                    fields[0] = f"chr{chrom}"
                elif not target_has_chr and chrom.startswith("chr"):
                    fields[0] = chrom[3:]
            intervals.append("\t".join(fields))

    return BedTool("\n".join(intervals), from_string=True)


def detect_probe_bed(
    user_bed_path: Union[str, Path],
    gtf: GTFLoader,
    warn_threshold: float = 0.10,
    strong_threshold: float = 0.20,
) -> dict:
    """
    Detect whether a BED file is probe-style rather than target-style.

    Probe BEDs (e.g. SureSelect capture probes) are designed to hybridize
    flanking or within exons while avoiding GC-rich/repetitive sequences.
    This splits individual exons across multiple probe intervals, leaving
    internal gaps within exons that are characteristic of probe BEDs.

    Detection metric: intra-exon gap ratio — fraction of covered MANE CDS
    exons whose pybedtools coverage fraction is >0 but <0.99 (internal gap).

    Args:
        user_bed_path: User BED file path.
        gtf: GTFLoader preprocessed by load_mane_gtf().
        warn_threshold: gap_ratio >= this → level "possible".
        strong_threshold: gap_ratio >= this → level "strong" (is_probe=True).

    Returns:
        Dict with keys: gap_ratio, gap_pct, is_probe, level.
    """
    gtf_for_padding = gtf
    if hasattr(gtf, "df") and "selection_class" in gtf.df.columns:
        clinical_df = gtf.df.filter(
            pl.col("selection_class").is_in([SELECTION_CLASS_SELECT, SELECTION_CLASS_PLUS])
        )
        if not clinical_df.is_empty():
            gtf_for_padding = GTFLoader.__new__(GTFLoader)
            gtf_for_padding.gtf_path = getattr(gtf, "gtf_path", "")
            gtf_for_padding.gtf_cols = getattr(gtf, "gtf_cols", [])
            gtf_for_padding.df = clinical_df
    gtf_bed_df = gtf_for_padding.get_pandas_bed()
    gtf_has_chr = str(gtf_bed_df.iloc[0]["chrom"]).startswith("chr") if len(gtf_bed_df) > 0 else True
    user_pybed = _normalize_bed_chr_prefix(Path(user_bed_path), gtf_has_chr)
    cds_pybed = BedTool.from_dataframe(gtf_bed_df)

    cov = cds_pybed.coverage(user_pybed)
    partial = 0
    covered = 0
    for iv in cov:
        frac = float(iv.fields[-1])
        if frac > 0:
            covered += 1
            if frac < 0.99:
                partial += 1

    gap_ratio = partial / covered if covered else 0.0

    if gap_ratio >= strong_threshold:
        level = "strong"
    elif gap_ratio >= warn_threshold:
        level = "possible"
    else:
        level = "none"

    return {
        "gap_ratio": gap_ratio,
        "gap_pct": round(gap_ratio * 100, 1),
        "is_probe": gap_ratio >= strong_threshold,
        "level": level,
    }


def normalize_panel_bed(
    user_bed_path: Union[str, Path],
    gtf: GTFLoader,
    normalization_padding_bp: int,
    genome_build: str | None = None,
) -> BedTool:
    """Create ClinVar reference intervals from selected transcript features.

    The caller supplies selected primary reference rows. Feature coverage uses
    raw BED independently; padding here never modifies its numerator/denominator.
    """
    from src.REPORT.panel_analysis import padded_reference_intervals, reference_bedtool

    padding = validate_padding(normalization_padding_bp)
    # Caller supplies the selected primary transcript features, never all CDS.
    build = genome_build or _infer_genome_build(gtf)
    return reference_bedtool(padded_reference_intervals(
        gtf.df, padding, _resolve_fai_path(build) if padding else None,
    ))


def compute_bed_coverage(
    gtf: GTFLoader,
    user_bed_path: Union[str, Path],
    normalization_padding_bp: int = 0,
    genome_build: str | None = None,
) -> pl.DataFrame:
    """Measure raw BED against unpadded CDS/exon references.

    Padding is accepted for caller compatibility but affects ClinVar only.
    """
    from src.REPORT.panel_analysis import read_raw_union
    from src.REPORT.reference_coverage import measure_raw_features

    validate_padding(normalization_padding_bp)
    return measure_raw_features(gtf.df, read_raw_union(user_bed_path))


def select_representative_transcripts(df: pl.DataFrame) -> pl.DataFrame:
    """Return resolved MANE Select transcripts, one per ``gene_id``.

    This compatibility helper intentionally excludes Plus Clinical and all
    fallbacks.  If an older caller supplies only ``top_tag``/``top_rank``, the
    same deterministic tie policy is applied locally.
    """
    if df.is_empty():
        return df
    if "selection_class" in df.columns:
        return (
            df.filter(
                (pl.col("selection_class") == SELECTION_CLASS_SELECT) &
                pl.col("selection_resolved").fill_null(True)
            )
            .sort(["gene_id", "transcript_id"])
            .unique(subset=["gene_id"], keep="first")
        )

    if "top_tag" in df.columns:
        select = _selection_class_frames(df)["select_cds_df"]
        return select.sort(["gene_id", "transcript_id"]).unique(
            subset=["gene_id"], keep="first"
        )
    return pl.DataFrame(schema=df.schema)


def _selection_class_frames(merged: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Split feature-level coverage into the four transcript classes."""
    if "selection_class" not in merged.columns:
        # Support synthetic/legacy inputs while applying the same tie policy
        # as GTFLoader.  A top_tag alone is insufficient to resolve ties.
        candidates = merged.select([c for c in [
            "gene_id", "transcript_id", "top_tag", "top_rank"
        ] if c in merged.columns]).unique(subset=["gene_id", "transcript_id"])
        rows: list[dict] = []
        for gene_key, group in candidates.group_by("gene_id", maintain_order=True):
            gene_id = gene_key[0] if isinstance(gene_key, tuple) else gene_key
            group_rows = list(group.sort("transcript_id").iter_rows(named=True))
            ranks = [
                int(row.get("top_rank") or SELECTION_TAG_RANKS.get(row.get("top_tag"), 999))
                for row in group_rows
            ]
            best_rank = min(ranks) if ranks else 999
            best = [row for row, rank in zip(group_rows, ranks) if rank == best_rank]
            resolved = len(best) == 1 and best_rank < 999
            cls = (
                SELECTION_CLASS_SELECT if best_rank == 1 else
                SELECTION_CLASS_PLUS if best_rank == 2 else
                SELECTION_CLASS_CANONICAL if resolved and best_rank < 999 else
                SELECTION_CLASS_UNRESOLVED
            )
            for row in best:
                rows.append({
                    "gene_id": gene_id,
                    "transcript_id": row["transcript_id"],
                    "selection_class": cls,
                    "selection_resolved": resolved,
                })
        class_df = pl.DataFrame(rows) if rows else pl.DataFrame(schema={
            "gene_id": pl.Utf8, "transcript_id": pl.Utf8,
            "selection_class": pl.Utf8, "selection_resolved": pl.Boolean,
        })
        merged = merged.join(class_df, on=["gene_id", "transcript_id"], how="left")

    return {
        "select_cds_df": merged.filter(pl.col("selection_class") == SELECTION_CLASS_SELECT),
        "plus_clinical_cds_df": merged.filter(pl.col("selection_class") == SELECTION_CLASS_PLUS),
        "canonical_fallback_cds_df": merged.filter(pl.col("selection_class") == SELECTION_CLASS_CANONICAL),
        "unresolved_fallback_df": merged.filter(pl.col("selection_class") == SELECTION_CLASS_UNRESOLVED),
    }


def split_selection_classes(merged: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Public wrapper for the standard transcript-class split."""
    return _selection_class_frames(merged)


def _selection_gene_frames(select_cds_df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return Select covered and uncovered gene rows using gene IDs."""
    if select_cds_df.is_empty():
        schema = {c: select_cds_df.schema[c] for c in [
            "gene_id", "gene_name", "transcript_id", "top_tag"
        ] if c in select_cds_df.columns}
        empty = pl.DataFrame(schema=schema)
        return empty, empty
    gene_col = "gene_id"
    gene_coverage = select_cds_df.group_by(gene_col).agg(
        pl.col("covered").sum().alias("covered_n")
    )
    covered_ids = gene_coverage.filter(pl.col("covered_n") > 0).select(gene_col)
    uncovered_ids = gene_coverage.filter(pl.col("covered_n") == 0).select(gene_col)
    covered = select_cds_df.join(covered_ids, on=gene_col, how="semi")
    uncovered = select_cds_df.join(uncovered_ids, on=gene_col, how="semi")
    return covered, uncovered


def _build_selection_result(merged: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Build the public Select/Plus/fallback result DataFrames."""
    frames = _selection_class_frames(merged)
    select_cds = frames["select_cds_df"]
    select_transcripts = (
        select_cds
        .select([c for c in [
            "gene_id", "gene_name", "hgnc_id", "transcript_id",
            "top_tag", "top_rank", "candidate_rank", "selection_class",
            "selection_resolved", "is_selected",
        ] if c in select_cds.columns])
        .unique(subset=["gene_id", "transcript_id"])
    )
    covered, uncovered = _selection_gene_frames(select_cds)

    candidates = (
        merged
        .select([c for c in [
            "gene_id", "gene_name", "hgnc_id", "transcript_id", "top_tag",
            "top_rank", "candidate_rank", "selection_class",
            "selection_resolved", "is_selected",
        ] if c in merged.columns])
        .unique(subset=["gene_id", "transcript_id"])
        .sort(["gene_id", "transcript_id"])
    )
    return {
        "representative_df": select_transcripts,
        "select_cds_df": select_cds,
        "representative_cds_df": select_cds,
        "plus_clinical_cds_df": frames["plus_clinical_cds_df"],
        "clinical_plus_cds_df": frames["plus_clinical_cds_df"],
        "canonical_fallback_cds_df": frames["canonical_fallback_cds_df"],
        "unresolved_fallback_df": frames["unresolved_fallback_df"],
        "selection_candidates_df": candidates,
        "covered_genes_df": covered,
        "noncovered_genes_df": uncovered,
    }


def analyze_mane_reference(gtf, bed_path, threshold):
    """Shared public calculation for CLI, web, comparison and batch callers."""
    from src.REPORT.panel_analysis import analyze_reference
    merged, scope, primary, plus = analyze_reference(gtf, bed_path, threshold)
    return {"full_df": merged, "gene_scope_df": scope,
            "selected_reference_df": primary,
            "plus_reference_df": plus,
            "selected_gene_symbols": set(primary["gene_name"].drop_nulls().to_list())}


def build_mane_result(
    genome_build: str,
    user_bed_path: Union[str, Path],
    feature: str = "CDS",
    normalization_padding_bp: int = DEFAULT_PADDING_BP,
    exon_cover_pct: float | None = None,
) -> dict[str, pl.DataFrame]:
    """
    Run full MANE coverage analysis pipeline.

    Args:
        genome_build: "grch37" or "grch38".
        user_bed_path: User BED file path.
        feature: GTF feature (default "CDS").

    Returns:
        Dict with keys:
        - "full_df": Full CDS-level coverage DataFrame
        - "select_cds_df": MANE Select CDS rows (primary denominator)
        - "plus_clinical_cds_df": MANE Plus Clinical CDS rows
        - "canonical_fallback_cds_df": canonical fallback CDS rows
        - "unresolved_fallback_df": tied/untagged candidate rows
        - "selection_candidates_df": one row per candidate transcript
    """
    print(f"[1/4] Loading GENCODE GTF ({genome_build}, {feature})...")
    gtf = load_mane_gtf(genome_build, feature)

    print("[2/4] Initializing Transcript ID converter...")
    trconv = TRConverter(genome_build)
    trconv.load_TR()

    from src.CONFIG.loader import CONFIG as _CONFIG
    _report_cfg = _CONFIG.get("report", {})
    # Do not consult the configuration for padding: primary policy is raw BED.
    _padding = validate_padding(normalization_padding_bp)
    _threshold = validate_cds_threshold(
        exon_cover_pct if exon_cover_pct is not None
        else float(_report_cfg.get("mane_cds_coverage_threshold", DEFAULT_PRIMARY_CDS_THRESHOLD))
    )

    result = analyze_mane_reference(gtf, user_bed_path, _threshold)
    merged = trconv.convert_ncbi_tr(result["full_df"])
    selection_result = _build_selection_result(merged.filter(pl.col("gene_selected")))
    # Covered gene means selected by RAW gene bp; not a complete feature.
    primary = merged.filter(pl.col("is_selected").fill_null(False) & (pl.col("selection_class") == SELECTION_CLASS_SELECT))
    selection_result["covered_genes_df"] = primary.filter(pl.col("gene_selected"))
    selection_result["noncovered_genes_df"] = primary.filter(~pl.col("gene_selected"))
    selection_result["selection_candidates_df"] = _build_selection_result(merged)["selection_candidates_df"]
    selection_result["unresolved_fallback_df"] = merged.filter(
        pl.col("selection_class") == SELECTION_CLASS_UNRESOLVED
    )
    print(
        f"[4/4] Analysis complete (Select genes: "
        f"{selection_result['representative_df'].height}, "
        f"Plus Clinical CDS: {selection_result['plus_clinical_cds_df'].height}, "
        f"unresolved candidates: {selection_result['unresolved_fallback_df'].height})"
    )
    print("[4/4] Detecting probe BED pattern...")
    probe_detection = detect_probe_bed(user_bed_path, gtf)
    if probe_detection["level"] != "none":
        print(f"       ⚠️  Probe BED suspected (intra-exon gap ratio: {probe_detection['gap_pct']}%, level: {probe_detection['level']})")

    return {
        **result,
        "full_df": merged,
        "probe_detection": probe_detection,
        "metadata": build_mane_metadata(
            genome_build, feature, _padding, _threshold, user_bed_path, "mane"
        ),
        **selection_result,
    }
