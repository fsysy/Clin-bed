"""
Integrated Report statistics — gene-level ClinVar + MANE merge.

Combines ClinVar pathogenic variant coverage and MANE CDS coverage
into a single gene-level view to identify panel weak spots.

Includes build_merged_mane_cds() for computing gene-level coverage
from the selected genes' MANE Select and Plus Clinical CDS regions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pybedtools
import polars as pl
from pybedtools import BedTool

from src.CONFIG.loader import CONFIG as _CONFIG
from src.REPORT.clinvar_filter import STRICT_REVIEW_STATUSES, expand_variant_genes


_STRICT_REVSTAT = STRICT_REVIEW_STATUSES

_DEFAULT_COMPOSITE_WEIGHTS = {
    "cv_all_pct": 0.4,
    "mane_cds_pct": 0.3,
    "mane_avg_bp_pct": 0.3,
}


def compute_composite_score(
    summary: dict[str, Any],
    weights: dict[str, float] | None = None,
) -> float:
    """Compute the configured descriptive panel-ranking score.

    The score is a benchmarking aid, not a clinically validated endpoint.
    Weights must be non-negative and sum to one so configuration mistakes do
    not silently change the score's scale.
    """
    configured = weights
    if configured is None:
        configured = _CONFIG.get("report", {}).get("composite_score_weights", {})

    merged_weights = {
        key: float(configured.get(key, default))
        for key, default in _DEFAULT_COMPOSITE_WEIGHTS.items()
    }
    if any(value < 0 for value in merged_weights.values()):
        raise ValueError("Composite score weights must be non-negative")
    if abs(sum(merged_weights.values()) - 1.0) > 1e-9:
        raise ValueError("Composite score weights must sum to 1.0")

    return round(
        sum(float(summary.get(key, 0.0)) * weight for key, weight in merged_weights.items()),
        2,
    )


def compute_cv_all_stats(cv_result_df: pl.DataFrame) -> dict[str, Any]:
    """
    Compute ClinVar coverage over ALL P/LP variants regardless of MANE status.

    Also computes strict coverage (multi-submitter + expert only, no single-submitter)
    when CLNREVSTAT column is present, for methodological transparency.

    Must be called before merge_gene_stats_mane_only() to preserve the full
    variant set. Used as the primary ClinVar metric in composite scoring.

    Args:
        cv_result_df: Result of intersect_variants_with_bed() with 'covered' column.

    Returns:
        Dict with cv_all_total, cv_all_covered, cv_all_pct,
        and optionally cv_strict_total, cv_strict_covered, cv_strict_pct, cv_ss_count.
    """
    total = cv_result_df.height
    covered = int(cv_result_df["covered"].sum()) if total > 0 else 0
    result: dict[str, Any] = {
        "cv_broad_total": total,
        "cv_broad_covered": covered,
        "cv_broad_pct": round(covered / total * 100, 2) if total > 0 else 0.0,
        # Backward-compatible names used by ranking/report consumers.
        "cv_all_total": total,
        "cv_all_covered": covered,
        "cv_all_pct": round(covered / total * 100, 2) if total > 0 else 0.0,
        "cv_total_variants": total,
        "cv_covered_variants": covered,
    }

    if "CLNREVSTAT" in cv_result_df.columns:
        strict_df = cv_result_df.filter(pl.col("CLNREVSTAT").is_in(list(_STRICT_REVSTAT)))
        strict_total = strict_df.height
        strict_covered = int(strict_df["covered"].sum()) if strict_total > 0 else 0
        result.update({
            "cv_strict_total": strict_total,
            "cv_strict_covered": strict_covered,
            "cv_strict_pct": round(strict_covered / strict_total * 100, 2) if strict_total > 0 else 0.0,
            "cv_ss_count": total - strict_total,
        })

    return result


def compute_clinvar_gene_stats(clinvar_result_df: pl.DataFrame) -> pl.DataFrame:
    """
    Compute per-gene variant coverage statistics from ClinVar result.

    Args:
        clinvar_result_df: Result of intersect_variants_with_bed() (with covered column).

    Returns:
        Columns: gene, cv_total, cv_covered, cv_uncovered, cv_pct.
    """
    gene_col = "GENE"
    if clinvar_result_df.is_empty() or gene_col not in clinvar_result_df.columns:
        return pl.DataFrame(schema={
            "gene": pl.Utf8,
            "cv_total": pl.UInt32,
            "cv_covered": pl.UInt32,
            "cv_uncovered": pl.UInt32,
            "cv_pct": pl.Float64,
        })

    gene_df = expand_variant_genes(clinvar_result_df, gene_col)
    return (
        gene_df
        .group_by(gene_col)
        .agg(
            pl.len().alias("cv_total"),
            pl.col("covered").sum().alias("cv_covered"),
        )
        .with_columns(
            (pl.col("cv_total") - pl.col("cv_covered")).alias("cv_uncovered"),
            (pl.col("cv_covered") / pl.col("cv_total") * 100)
            .round(2)
            .alias("cv_pct"),
        )
        .rename({gene_col: "gene"})
        .sort("gene")
    )


def compute_mane_gene_stats(representative_cds_df: pl.DataFrame) -> pl.DataFrame:
    """
    Compute per-gene CDS coverage statistics from MANE result.

    Args:
        representative_cds_df: build_mane_result()["representative_cds_df"].

    Returns:
        Columns: gene, transcript_id, top_tag,
                 mane_total_cds, mane_covered_cds, mane_cds_pct,
                 mane_total_bp, mane_covered_bp, mane_bp_pct.
    """
    gene_col = "gene_id" if "gene_id" in representative_cds_df.columns else "gene_name"
    if representative_cds_df.is_empty() or gene_col not in representative_cds_df.columns:
        empty_schema = {
            "gene": pl.Utf8,
            "transcript_id": pl.Utf8,
            "top_tag": pl.Utf8,
            "mane_total_cds": pl.UInt32,
            "mane_covered_cds": pl.UInt32,
            "mane_cds_pct": pl.Float64,
            "mane_total_bp": pl.Int64,
            "mane_covered_bp": pl.Int64,
            "mane_bp_pct": pl.Float64,
        }
        if "gene_id" in representative_cds_df.columns:
            empty_schema = {"gene_id": pl.Utf8, **empty_schema}
        return pl.DataFrame(schema=empty_schema)

    has_bp = "total_len" in representative_cds_df.columns

    agg_exprs = [
        pl.first("gene_name").alias("gene") if gene_col == "gene_id" else None,
        pl.first("transcript_id"),
        pl.first("top_tag"),
        pl.len().alias("mane_total_cds"),
        pl.col("covered").sum().alias("mane_covered_cds"),
    ]
    agg_exprs = [expr for expr in agg_exprs if expr is not None]
    if has_bp:
        agg_exprs.extend([
            pl.col("total_len").sum().alias("mane_total_bp"),
            pl.col("covered_bp").sum().alias("mane_covered_bp"),
        ])

    result = (
        representative_cds_df
        .group_by(gene_col)
        .agg(agg_exprs)
        .with_columns(
            (pl.col("mane_covered_cds") / pl.col("mane_total_cds") * 100)
            .round(2)
            .alias("mane_cds_pct"),
        )
    )
    if gene_col == "gene_id":
        result = result.rename({"gene_id": "gene_id"})
    else:
        result = result.rename({"gene_name": "gene"})

    if has_bp:
        result = result.with_columns(
            (pl.col("mane_covered_bp") / pl.col("mane_total_bp") * 100)
            .round(2)
            .alias("mane_bp_pct"),
        )

    return result.sort("gene")


def merge_gene_stats(
    clinvar_stats: pl.DataFrame,
    mane_stats: pl.DataFrame,
) -> pl.DataFrame:
    """
    Full outer join ClinVar and MANE per-gene statistics on gene.

    Args:
        clinvar_stats: Result of compute_clinvar_gene_stats().
        mane_stats: Result of compute_mane_gene_stats().

    Returns:
        Merged per-gene DataFrame (with risk_class column).
    """
    from src.REPORT.gene_symbols import canonicalize_gene_symbols
    clinvar_stats = canonicalize_gene_symbols(clinvar_stats, "gene")
    mane_stats = canonicalize_gene_symbols(mane_stats, "gene")
    use_gene_id = (
        "gene_id" in clinvar_stats.columns and "gene_id" in mane_stats.columns
        and clinvar_stats["gene_id"].drop_nulls().len() > 0
        and mane_stats["gene_id"].drop_nulls().len() > 0
    )
    join_col = "gene_id" if use_gene_id else "gene"
    merged = clinvar_stats.join(mane_stats, on=join_col, how="full", coalesce=True)
    if join_col == "gene_id" and "gene_right" in merged.columns:
        merged = merged.with_columns(
            pl.coalesce([pl.col("gene"), pl.col("gene_right")]).alias("gene")
        ).drop("gene_right")

    fill_zero_int = ["cv_total", "cv_covered", "cv_uncovered",
                     "mane_total_cds", "mane_covered_cds"]
    for col in fill_zero_int:
        if col in merged.columns:
            merged = merged.with_columns(pl.col(col).fill_null(0))

    fill_zero_float = ["cv_pct", "mane_cds_pct", "mane_bp_pct"]
    for col in fill_zero_float:
        if col in merged.columns:
            merged = merged.with_columns(pl.col(col).fill_null(0.0))

    merged = _classify_risk(merged)
    return merged.sort("gene")


def _classify_risk(df: pl.DataFrame) -> pl.DataFrame:
    """
    Classify per-gene risk level.

    - No Data: No MANE data, or MANE CDS has zero continuous bp overlap
    - High Risk: ClinVar uncovered variants AND MANE CDS incomplete cover
    - Variant Gap: ClinVar uncovered variants, MANE CDS complete
    - CDS Gap: ClinVar complete cover, MANE CDS incomplete but has bp overlap
    - OK: Both fully covered, or MANE complete with no ClinVar variants

    Args:
        df: DataFrame merged by merge_gene_stats().

    Returns:
        DataFrame with risk_class column added.
    """
    has_cv = pl.col("cv_total") > 0
    cv_complete = pl.col("cv_pct") >= 100.0
    has_mane = pl.col("mane_total_cds") > 0
    mane_complete = pl.col("mane_cds_pct") >= 100.0
    # ``mane_cds_pct`` is the fraction of CDS intervals that meet the
    # configured threshold.  At the 1.00 primary threshold it can be zero
    # even when many CDS bases overlap the BED (all intervals are partial).
    # No Data must therefore use continuous bp overlap, not the interval
    # threshold-qualified count.  Older callers without bp columns retain the
    # equivalent percentage fallback.
    mane_zero = (
        pl.col("mane_covered_bp").fill_null(0) == 0
        if "mane_covered_bp" in df.columns
        else pl.col("mane_bp_pct").fill_null(0) == 0
    )

    return df.with_columns(
        pl.when(~has_cv & ~has_mane)
        .then(pl.lit("No Data"))
        .when(has_mane & mane_zero)
        .then(pl.lit("No Data"))
        .when(has_cv & ~cv_complete & has_mane & ~mane_complete)
        .then(pl.lit("High Risk"))
        .when(has_cv & ~cv_complete)
        .then(pl.lit("Variant Gap"))
        .when(has_mane & ~mane_complete)
        .then(pl.lit("CDS Gap"))
        .otherwise(pl.lit("OK"))
        .alias("risk_class")
    )


def compute_integrated_summary(
    merged_df: pl.DataFrame,
    clinvar_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Compute integrated report summary statistics.

    Args:
        merged_df: Result of merge_gene_stats().

    Returns:
        Summary statistics dict.
    """
    total_genes = merged_df.height
    risk_counts = (
        merged_df
        .group_by("risk_class")
        .agg(pl.len().alias("n"))
    )
    rc = {r["risk_class"]: r["n"] for r in risk_counts.iter_rows(named=True)}

    high_risk = rc.get("High Risk", 0)
    variant_gap = rc.get("Variant Gap", 0)
    cds_gap = rc.get("CDS Gap", 0)
    ok_count = rc.get("OK", 0)
    no_data = rc.get("No Data", 0)

    cv_genes = merged_df.filter(pl.col("cv_total") > 0)
    cv_total = int(cv_genes["cv_total"].sum()) if cv_genes.height > 0 else 0
    cv_covered = int(cv_genes["cv_covered"].sum()) if cv_genes.height > 0 else 0
    cv_pct = round(cv_covered / cv_total * 100, 2) if cv_total > 0 else 0.0

    mane_genes = merged_df.filter(pl.col("mane_total_cds") > 0)
    mane_total_cds = int(mane_genes["mane_total_cds"].sum()) if mane_genes.height > 0 else 0
    mane_covered_cds = int(mane_genes["mane_covered_cds"].sum()) if mane_genes.height > 0 else 0
    mane_cds_pct = round(mane_covered_cds / mane_total_cds * 100, 2) if mane_total_cds > 0 else 0.0

    has_bp = "mane_bp_pct" in merged_df.columns
    has_bp_cols = "mane_total_bp" in merged_df.columns and "mane_covered_bp" in merged_df.columns
    mane_avg_bp_pct = 0.0
    if has_bp and mane_genes.height > 0:
        if has_bp_cols:
            total_bp_sum = int(mane_genes["mane_total_bp"].sum())
            covered_bp_sum = int(mane_genes["mane_covered_bp"].sum())
            mane_avg_bp_pct = round(covered_bp_sum / total_bp_sum * 100, 2) if total_bp_sum > 0 else 0.0
        else:
            mane_avg_bp_pct = round(float(mane_genes["mane_bp_pct"].mean()), 2)

    genes_with_cv = cv_genes.height
    genes_with_mane = mane_genes.height

    result = {
        "total_genes": total_genes,
        "high_risk": high_risk,
        "variant_gap": variant_gap,
        "cds_gap": cds_gap,
        "ok_count": ok_count,
        "no_data": no_data,
        "cv_total_variants": cv_total,
        "cv_covered_variants": cv_covered,
        "cv_mane_pct": cv_pct,
        "mane_total_cds": mane_total_cds,
        "mane_covered_cds": mane_covered_cds,
        "mane_cds_pct": mane_cds_pct,
        "mane_avg_bp_pct": mane_avg_bp_pct,
        "genes_with_clinvar": genes_with_cv,
        "genes_with_mane": genes_with_mane,
    }
    if clinvar_stats:
        # The integrated gene table expands multi-gene records, so its summed
        # counts are not a valid variant-level denominator.  Use the original
        # variant-level broad/strict stats for the integrated headline.
        for key in (
            "cv_broad_total", "cv_broad_covered", "cv_broad_pct",
            "cv_all_total", "cv_all_covered", "cv_all_pct",
            "cv_total_variants", "cv_covered_variants",
            "cv_strict_total", "cv_strict_covered", "cv_strict_pct",
            "cv_ss_count",
        ):
            if key in clinvar_stats:
                result[key] = clinvar_stats[key]
        result["cv_mane_pct"] = clinvar_stats.get("cv_broad_pct", result["cv_mane_pct"])
    return result


def get_risk_genes(merged_df: pl.DataFrame) -> pl.DataFrame:
    """
    Extract High Risk and Variant Gap/CDS Gap genes.

    Args:
        merged_df: Result of merge_gene_stats() (with risk_class).

    Returns:
        DataFrame of genes with risk_class not OK/No Data.
    """
    return (
        merged_df
        .filter(~pl.col("risk_class").is_in(["OK", "No Data"]))
        .sort(
            pl.col("risk_class").replace_strict(
                {"High Risk": 0, "Variant Gap": 1, "CDS Gap": 2},
                default=9,
            ),
            "gene",
        )
    )


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping/adjacent genomic intervals.

    Args:
        intervals: List of (start, end) tuples.

    Returns:
        Merged interval list, sorted by start position.
    """
    if not intervals:
        return []
    sorted_ivs = sorted(intervals)
    merged: list[list[int]] = [list(sorted_ivs[0])]
    for start, end in sorted_ivs[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def build_merged_mane_cds(
    full_df: pl.DataFrame,
    user_bed_path: Path | str,
    normalization_padding_bp: int = 0,
    coverage_threshold: float | None = None,
    genome_build: str | None = None,
) -> pl.DataFrame:
    """Build per-gene coverage from the merged MANE evaluation reference.

    Uses the selected genes' MANE Select and MANE Plus Clinical features (the
    MANE part of ``panel_analysis.evaluation_reference``),
    merges overlapping CDS intervals per gene (via bedtools), then computes
    user BED coverage on the merged regions. Genes without any MANE
    transcript are excluded from the result.

    Args:
        full_df: Full CDS-level DataFrame from build_mane_result()["full_df"].
        user_bed_path: User BED file path.
        genome_build: Reference build, required for padded normalization when it
            cannot be inferred from the preloaded reference GTF.

    Returns:
        DataFrame with columns: gene, mane_total_cds, mane_covered_cds,
        mane_cds_pct, mane_total_bp, mane_covered_bp, mane_bp_pct.
    """
    from src.REPORT.mane_coverage import (
        DEFAULT_PRIMARY_CDS_THRESHOLD,
        apply_cds_coverage_threshold,
        normalize_panel_bed,
        validate_cds_threshold,
    )
    from src.PROCESS.io.GTF_Loader import GTFLoader
    from src.REPORT.provenance import validate_padding

    user_bed_path = Path(user_bed_path)
    empty_schema = {
        "gene_id": pl.Utf8,
        "gene": pl.Utf8,
        "mane_total_cds": pl.UInt32,
        "mane_covered_cds": pl.UInt32,
        "mane_cds_pct": pl.Float64,
        "mane_total_bp": pl.Int64,
        "mane_covered_bp": pl.Int64,
        "mane_bp_pct": pl.Float64,
    }

    if full_df.is_empty() or ("selection_class" not in full_df.columns and "top_tag" not in full_df.columns):
        return pl.DataFrame(schema=empty_schema)

    mane_classes = ["MANE_Select", "MANE_Plus_Clinical"]
    class_col = "selection_class" if "selection_class" in full_df.columns else "top_tag"
    mane_df = full_df.filter(pl.col(class_col).is_in(mane_classes))
    if mane_df.is_empty():
        return pl.DataFrame(schema=empty_schema)

    if "gene_selected" in mane_df.columns:
        mane_df = mane_df.filter(pl.col("gene_selected"))
    if mane_df.is_empty():
        return pl.DataFrame(schema=empty_schema)
    gene_chrom_intervals: dict[tuple[str, str, str], list[tuple[int, int]]] = {}
    for row in mane_df.iter_rows(named=True):
        gene_id = row.get("gene_id") or row["gene_name"]
        key = (gene_id, row["gene_name"], row["seqname"])
        if key not in gene_chrom_intervals:
            gene_chrom_intervals[key] = []
        gene_chrom_intervals[key].append((row["start"], row["end"]))

    bed_lines: list[str] = []
    for (gene_id, gene, seqname), intervals in gene_chrom_intervals.items():
        # GTF coordinates are 1-based inclusive; BedTool expects 0-based half-open.
        for start, end in _merge_intervals(intervals):
            bed_lines.append(f"{seqname}\t{start - 1}\t{end}\t{gene_id}|{gene}")

    if not bed_lines:
        return pl.DataFrame(schema=empty_schema)

    merged_bed = BedTool("\n".join(bed_lines), from_string=True)

    merged_gtf = GTFLoader.__new__(GTFLoader)
    merged_gtf.gtf_path = ""
    merged_gtf.gtf_cols = []
    merged_gtf.df = mane_df
    # The merged reference CDS computation must use the same effective padding
    # as the standalone MANE component.  Merging reference intervals is a
    # computation step, not implicit BED padding.
    effective_padding = validate_padding(normalization_padding_bp)
    from src.REPORT.mane_coverage import _normalize_bed_chr_prefix
    user_bed = _normalize_bed_chr_prefix(user_bed_path, str(mane_df["seqname"][0]).startswith("chr"))

    cov_result = merged_bed.coverage(user_bed)
    cov_df = pl.from_pandas(
        cov_result.to_dataframe(
            names=["chrom", "start", "end", "gene",
                   "count", "covered_bp", "total_bp", "fraction"]
        )
    )

    _threshold = validate_cds_threshold(
        coverage_threshold if coverage_threshold is not None else float(
            _CONFIG.get("report", {}).get(
                "mane_cds_coverage_threshold", DEFAULT_PRIMARY_CDS_THRESHOLD
            )
        )
    )
    cov_df = apply_cds_coverage_threshold(cov_df, _threshold)
    cov_df = cov_df.with_columns(
        pl.col("gene").str.split_exact("|", 1).struct.field("field_0").alias("gene_id"),
        pl.col("gene").str.split_exact("|", 1).struct.field("field_1").alias("gene"),
    )

    gene_stats = (
        cov_df
        .group_by(["gene_id", "gene"])
        .agg(
            pl.len().alias("mane_total_cds"),
            pl.col("covered").sum().alias("mane_covered_cds"),
            pl.col("total_bp").sum().alias("mane_total_bp"),
            pl.col("covered_bp").sum().alias("mane_covered_bp"),
        )
        .with_columns(
            pl.col("mane_total_cds").cast(pl.UInt32),
            pl.col("mane_covered_cds").cast(pl.UInt32),
            pl.col("mane_total_bp").cast(pl.Int64),
            pl.col("mane_covered_bp").cast(pl.Int64),
            (pl.col("mane_covered_cds") / pl.col("mane_total_cds") * 100)
            .round(2)
            .alias("mane_cds_pct"),
            (pl.col("mane_covered_bp") / pl.col("mane_total_bp") * 100)
            .round(2)
            .alias("mane_bp_pct"),
        )
    )

    pybedtools.cleanup()
    return gene_stats.sort("gene")


def merge_gene_stats_mane_only(
    clinvar_stats: pl.DataFrame,
    mane_stats: pl.DataFrame,
) -> tuple[pl.DataFrame, int]:
    """Merge ClinVar + MANE stats, excluding genes without MANE transcripts.

    Performs a standard merge_gene_stats() followed by filtering out genes
    that are not present in the MANE stats DataFrame.

    Args:
        clinvar_stats: Result of compute_clinvar_gene_stats().
        mane_stats: Result of build_merged_mane_cds() or compute_mane_gene_stats().

    Returns:
        Tuple of (merged_df, excluded_gene_count).
    """
    from src.REPORT.gene_symbols import canonicalize_gene_symbols
    mane_stats = canonicalize_gene_symbols(mane_stats, "gene")
    merged = merge_gene_stats(clinvar_stats, mane_stats)
    mane_genes = set(mane_stats["gene"].to_list()) if not mane_stats.is_empty() else set()
    before = merged.height
    merged = merged.filter(pl.col("gene").is_in(list(mane_genes)))
    excluded = before - merged.height
    return merged, excluded
