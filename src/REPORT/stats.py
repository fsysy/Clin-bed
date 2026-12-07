"""
ClinVar pathogenic variant coverage statistics.

Takes DataFrame from intersect_variants_with_bed() (with covered column) and
computes overall summary, per-gene, per-chromosome, variant type, and CLNREVSTAT statistics.
"""

from typing import Any

import polars as pl

from src.REPORT.clinvar_filter import expand_variant_genes
from src.REPORT.clinvar_filter import STRICT_REVIEW_STATUSES


def compute_coverage_summary(df: pl.DataFrame) -> dict[str, Any]:
    """
    Return overall coverage summary statistics.

    Args:
        df: Variant DataFrame with 'covered' column.

    Returns:
        Dict with total, covered, uncovered, coverage_pct.
    """
    total = df.height
    covered = df.filter(pl.col("covered")).height
    uncovered = total - covered
    pct = round(covered / total * 100, 2) if total > 0 else 0.0

    result = {
        "total": total,
        "covered": covered,
        "uncovered": uncovered,
        "coverage_pct": pct,
        "broad_total": total,
        "broad_covered": covered,
        "broad_pct": pct,
    }
    if "CLNREVSTAT" in df.columns:
        strict = df.filter(pl.col("CLNREVSTAT").is_in(list(STRICT_REVIEW_STATUSES)))
        strict_total = strict.height
        strict_covered = int(strict["covered"].sum()) if strict_total else 0
        result.update({
            "strict_total": strict_total,
            "strict_covered": strict_covered,
            "strict_pct": round(strict_covered / strict_total * 100, 2) if strict_total else 0.0,
        })
    return result


def compute_gene_coverage(
    df: pl.DataFrame,
    gene_col: str = "GENE",
) -> pl.DataFrame:
    """
    Compute per-gene coverage statistics.

    Args:
        df: DataFrame with 'covered' and gene_col columns.
        gene_col: Gene symbol column name.

    Returns:
        Columns: gene_col, total, covered, uncovered, coverage_pct.
        Sorted by coverage_pct descending.
    """
    if gene_col not in df.columns:
        return pl.DataFrame()

    gene_df = expand_variant_genes(df, gene_col)
    result = (
        gene_df.group_by(gene_col)
        .agg(
            pl.len().alias("total"),
            pl.col("covered").sum().alias("covered"),
        )
        .with_columns(
            (pl.col("total") - pl.col("covered")).alias("uncovered"),
            (pl.col("covered") / pl.col("total") * 100)
            .round(2)
            .alias("coverage_pct"),
        )
        .sort("coverage_pct", descending=True)
    )
    return result


def compute_chromosome_coverage(df: pl.DataFrame) -> pl.DataFrame:
    """
    Compute per-chromosome coverage statistics.

    Args:
        df: DataFrame with 'covered' and 'CHROM' columns.

    Returns:
        Columns: CHROM, total, covered, uncovered, coverage_pct.
        Sorted by chromosome order.
    """
    result = (
        df.group_by("CHROM")
        .agg(
            pl.len().alias("total"),
            pl.col("covered").sum().alias("covered"),
        )
        .with_columns(
            (pl.col("total") - pl.col("covered")).alias("uncovered"),
            (pl.col("covered") / pl.col("total") * 100)
            .round(2)
            .alias("coverage_pct"),
        )
    )

    chrom_order = [str(i) for i in range(1, 23)] + ["X", "Y", "MT"]
    order_map = {c: i for i, c in enumerate(chrom_order)}

    result = result.with_columns(
        pl.col("CHROM")
        .str.replace("^chr", "")
        .replace_strict(order_map, default=99)
        .alias("_sort_key")
    ).sort("_sort_key").drop("_sort_key")

    return result


def compute_variant_type_coverage(df: pl.DataFrame) -> pl.DataFrame:
    """
    Compute coverage statistics by variant type (CLNVC).

    Args:
        df: DataFrame with 'covered' and 'CLNVC' columns.

    Returns:
        Columns: CLNVC, total, covered, uncovered, coverage_pct.
    """
    group_col = "VARIANT_TYPE" if "VARIANT_TYPE" in df.columns else "CLNVC"
    if group_col not in df.columns:
        return pl.DataFrame()

    return (
        df.group_by(group_col)
        .agg(
            pl.len().alias("total"),
            pl.col("covered").sum().alias("covered"),
        )
        .with_columns(
            (pl.col("total") - pl.col("covered")).alias("uncovered"),
            (pl.col("covered") / pl.col("total") * 100)
            .round(2)
            .alias("coverage_pct"),
        )
        .sort("total", descending=True)
    )


def compute_clnrevstat_coverage(df: pl.DataFrame) -> pl.DataFrame:
    """
    Compute coverage statistics by CLNREVSTAT.

    Args:
        df: DataFrame with 'covered' and 'CLNREVSTAT' columns.

    Returns:
        Columns: CLNREVSTAT, total, covered, uncovered, coverage_pct.
    """
    if "CLNREVSTAT" not in df.columns:
        return pl.DataFrame()

    return (
        df.group_by("CLNREVSTAT")
        .agg(
            pl.len().alias("total"),
            pl.col("covered").sum().alias("covered"),
        )
        .with_columns(
            (pl.col("total") - pl.col("covered")).alias("uncovered"),
            (pl.col("covered") / pl.col("total") * 100)
            .round(2)
            .alias("coverage_pct"),
        )
        .sort("total", descending=True)
    )
