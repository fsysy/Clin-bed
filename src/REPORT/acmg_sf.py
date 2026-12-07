"""
ACMG Secondary Findings (SF) gene-level analysis.

Loads SF gene list from config.toml ([[acmg_sf]] section),
filters ClinVar and MANE results to SF genes only,
and computes per-gene dual metrics (variant coverage + CDS coverage).
"""

from typing import Any

import polars as pl

from src.CONFIG.loader import CONFIG
from src.REPORT.clinvar_filter import expand_variant_genes


def load_acmg_sf_genes(version: str = "v3.3") -> list[str]:
    """
    Load gene list for the specified version from [[acmg_sf]] section in config.toml.

    Args:
        version: ACMG SF version (e.g., "v3.2", "v3.3").

    Returns:
        List of gene symbols for that version.

    Raises:
        ValueError: When the version is not found in config.
    """
    acmg_entries = CONFIG.get("acmg_sf", [])
    for entry in acmg_entries:
        if entry.get("version") == version:
            return sorted(entry["genes"])
    available = [e.get("version") for e in acmg_entries]
    raise ValueError(
        f"ACMG SF version '{version}' not found in config. "
        f"Available: {available}"
    )


def filter_clinvar_for_sf(
    clinvar_result_df: pl.DataFrame,
    sf_genes: list[str],
    gene_col: str = "GENE",
) -> pl.DataFrame:
    """
    Filter ClinVar result to ACMG SF genes only.

    Args:
        clinvar_result_df: DataFrame from intersect_variants_with_bed() (with covered).
        sf_genes: ACMG SF gene symbol list.
        gene_col: Gene name column.

    Returns:
        DataFrame containing only rows for SF genes.
    """
    return expand_variant_genes(clinvar_result_df, gene_col).filter(
        pl.col(gene_col).is_in(sf_genes)
    )


def filter_mane_for_sf(
    representative_cds_df: pl.DataFrame,
    sf_genes: list[str],
    gene_col: str = "gene_name",
) -> pl.DataFrame:
    """
    Filter MANE CDS coverage result to ACMG SF genes only.

    Args:
        representative_cds_df: build_mane_result()["representative_cds_df"].
        sf_genes: ACMG SF gene symbol list.
        gene_col: Gene name column.

    Returns:
        DataFrame containing only CDS rows for SF genes.
    """
    return representative_cds_df.filter(pl.col(gene_col).is_in(sf_genes))


def compute_sf_clinvar_gene_stats(
    sf_clinvar_df: pl.DataFrame,
    gene_col: str = "GENE",
) -> pl.DataFrame:
    """
    Compute per-gene ClinVar variant coverage statistics for ACMG SF genes.

    Args:
        sf_clinvar_df: Result of filter_clinvar_for_sf().
        gene_col: Gene name column.

    Returns:
        Columns: gene, cv_total, cv_covered, cv_uncovered, cv_coverage_pct.
    """
    if sf_clinvar_df.is_empty():
        return pl.DataFrame(schema={
            "gene": pl.Utf8,
            "cv_total": pl.UInt32,
            "cv_covered": pl.UInt32,
            "cv_uncovered": pl.UInt32,
            "cv_coverage_pct": pl.Float64,
        })

    gene_df = expand_variant_genes(sf_clinvar_df, gene_col)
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
            .alias("cv_coverage_pct"),
        )
        .rename({gene_col: "gene"})
        .sort("gene")
    )


def compute_sf_mane_gene_stats(
    sf_mane_cds_df: pl.DataFrame,
    gene_col: str = "gene_name",
) -> pl.DataFrame:
    """
    Compute per-gene MANE CDS coverage statistics for ACMG SF genes.

    Args:
        sf_mane_cds_df: Result of filter_mane_for_sf().
        gene_col: Gene name column.

    Returns:
        Columns: gene, transcript_id, top_tag, mane_total_cds, mane_covered_cds,
                 mane_cds_pct, mane_total_bp, mane_covered_bp, mane_bp_pct.
    """
    if sf_mane_cds_df.is_empty():
        return pl.DataFrame(schema={
            "gene": pl.Utf8,
            "transcript_id": pl.Utf8,
            "ncbi_tr": pl.Utf8,
            "top_tag": pl.Utf8,
            "mane_total_cds": pl.UInt32,
            "mane_covered_cds": pl.UInt32,
            "mane_cds_pct": pl.Float64,
            "mane_total_bp": pl.Int64,
            "mane_covered_bp": pl.Int64,
            "mane_bp_pct": pl.Float64,
        })

    has_bp = "total_len" in sf_mane_cds_df.columns
    has_ncbi = "ncbi_tr" in sf_mane_cds_df.columns

    agg_exprs = [
        pl.first("transcript_id"),
        pl.first("top_tag"),
        pl.len().alias("mane_total_cds"),
        pl.col("covered").sum().alias("mane_covered_cds"),
    ]
    if has_ncbi:
        agg_exprs.append(pl.first("ncbi_tr"))
    if has_bp:
        agg_exprs.extend([
            pl.col("total_len").sum().alias("mane_total_bp"),
            pl.col("covered_bp").sum().alias("mane_covered_bp"),
        ])

    result = (
        sf_mane_cds_df
        .group_by(gene_col)
        .agg(agg_exprs)
        .with_columns(
            (pl.col("mane_covered_cds") / pl.col("mane_total_cds") * 100)
            .round(2)
            .alias("mane_cds_pct"),
        )
        .rename({gene_col: "gene"})
    )

    if has_ncbi and "ncbi_tr" in result.columns:
        ncbi_dtype = result["ncbi_tr"].dtype
        if ncbi_dtype == pl.List(pl.Utf8) or str(ncbi_dtype).startswith("List"):
            result = result.with_columns(
                pl.col("ncbi_tr").list.join(", ")
            )

    if has_bp:
        result = result.with_columns(
            (pl.col("mane_covered_bp") / pl.col("mane_total_bp") * 100)
            .round(2)
            .alias("mane_bp_pct"),
        )

    return result.sort("gene")


def merge_sf_gene_stats(
    sf_genes: list[str],
    clinvar_stats: pl.DataFrame,
    mane_stats: pl.DataFrame,
) -> pl.DataFrame:
    """
    Merge ClinVar/MANE statistics onto the full ACMG SF gene list.

    Genes in SF list but absent in ClinVar/MANE are filled with 0/null.

    Args:
        sf_genes: ACMG SF gene symbol list.
        clinvar_stats: Result of compute_sf_clinvar_gene_stats().
        mane_stats: Result of compute_sf_mane_gene_stats().

    Returns:
        Per-gene integrated DataFrame.
    """
    base = pl.DataFrame({"gene": sf_genes})

    merged = base.join(clinvar_stats, on="gene", how="left")
    merged = merged.join(mane_stats, on="gene", how="left")

    fill_zero_cols = [
        "cv_total", "cv_covered", "cv_uncovered",
        "mane_total_cds", "mane_covered_cds",
    ]
    for col in fill_zero_cols:
        if col in merged.columns:
            merged = merged.with_columns(pl.col(col).fill_null(0))

    fill_zero_float_cols = ["cv_coverage_pct", "mane_cds_pct", "mane_bp_pct"]
    for col in fill_zero_float_cols:
        if col in merged.columns:
            merged = merged.with_columns(pl.col(col).fill_null(0.0))

    return merged.sort("gene")


def compute_sf_summary(merged_df: pl.DataFrame) -> dict[str, Any]:
    """
    Compute ACMG SF coverage summary statistics.

    SF Score is CDS-only: fraction of SF genes where every MANE CDS exon is covered
    (mane_cds_pct == 100.0).  Dual Score is the stricter hybrid that additionally
    requires 100% ClinVar pathogenic variant coverage (or no variants reported).

    Args:
        merged_df: Result of merge_sf_gene_stats().

    Returns:
        Dict with total_sf_genes, fully_covered, partially_covered, not_covered,
        sf_score, dual_score, clinvar_total, clinvar_covered, clinvar_pct,
        mane_avg_bp_pct.
    """
    total = merged_df.height
    has_mane_bp = "mane_bp_pct" in merged_df.columns

    # CDS-only: gene fully covered when every MANE CDS exon is touched by BED
    fully_covered = merged_df.filter(pl.col("mane_cds_pct") == 100.0).height

    not_covered = merged_df.filter(pl.col("mane_total_cds") == 0).height

    partially_covered = total - fully_covered - not_covered

    sf_score = round(fully_covered / total * 100, 2) if total > 0 else 0.0

    # Dual Score: CDS 100% AND ClinVar 100% (or no ClinVar variants)
    cv_ok = (pl.col("cv_coverage_pct") == 100.0) | (pl.col("cv_total") == 0)
    dual_fully = merged_df.filter(cv_ok & (pl.col("mane_cds_pct") == 100.0)).height
    dual_score = round(dual_fully / total * 100, 2) if total > 0 else 0.0

    cv_total = int(merged_df["cv_total"].sum()) if "cv_total" in merged_df.columns else 0
    cv_covered = int(merged_df["cv_covered"].sum()) if "cv_covered" in merged_df.columns else 0
    cv_pct = round(cv_covered / cv_total * 100, 2) if cv_total > 0 else 0.0

    mane_avg_bp = 0.0
    if has_mane_bp:
        valid_bp = merged_df.filter(pl.col("mane_total_cds") > 0)
        if valid_bp.height > 0:
            mane_avg_bp = round(float(valid_bp["mane_bp_pct"].mean()), 2)

    return {
        "total_sf_genes": total,
        "fully_covered": fully_covered,
        "partially_covered": partially_covered,
        "not_covered": not_covered,
        "sf_score": sf_score,
        "dual_score": dual_score,
        "clinvar_total": cv_total,
        "clinvar_covered": cv_covered,
        "clinvar_pct": cv_pct,
        "mane_avg_bp_pct": mane_avg_bp,
    }
