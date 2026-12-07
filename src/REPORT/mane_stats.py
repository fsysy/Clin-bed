"""
MANE transcript coverage statistics module.

Takes DataFrames from build_mane_result() and computes
overall summary, per-gene, transcript tag, and chromosome statistics.
"""

from typing import Any

import polars as pl


def compute_mane_completeness_metrics(
    representative_cds_df: pl.DataFrame,
    noncovered_genes_df: pl.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute separate any-covered, all-complete, and continuous metrics.

    Completeness is based on the unrounded interval fractions: a CDS interval
    is complete only when ``covered_bp >= total_len``.  The ``covered`` feature flag also requires 100%. The configurable
    threshold selects genes using raw transcript-feature union bp.
    """
    gene_col = "gene_id" if "gene_id" in representative_cds_df.columns else "gene_name"
    gene_ids = set(representative_cds_df[gene_col].drop_nulls().to_list()) if gene_col in representative_cds_df.columns else set()
    if noncovered_genes_df is not None and gene_col in noncovered_genes_df.columns:
        gene_ids.update(noncovered_genes_df[gene_col].drop_nulls().to_list())

    if representative_cds_df.is_empty() or gene_col not in representative_cds_df.columns:
        return {
            "total_genes": len(gene_ids),
            "total_transcripts": 0,
            "genes_with_any_cds_covered": 0,
            "genes_with_all_cds_complete": 0,
            "transcripts_with_all_cds_complete": 0,
            "partially_covered_genes": 0,
            "completely_uncovered_genes": len(gene_ids),
            "continuous_cds_bp_total": 0,
            "continuous_cds_bp_covered": 0,
            "continuous_cds_bp_coverage_pct": 0.0,
        }

    has_bp = "covered_bp" in representative_cds_df.columns and "total_len" in representative_cds_df.columns
    if has_bp:
        working = representative_cds_df.with_columns([
            (pl.col("covered_bp") > 0).alias("_any_cds"),
            (pl.col("covered_bp") >= pl.col("total_len")).alias("_complete_cds"),
        ])
        total_bp = int(working["total_len"].sum())
        covered_bp = int(working["covered_bp"].sum())
    else:
        working = representative_cds_df.with_columns([
            (pl.col("fraction") > 0).alias("_any_cds"),
            (pl.col("fraction") >= 1.0).alias("_complete_cds"),
        ])
        total_bp = 0
        covered_bp = 0

    gene_groups = working.group_by(gene_col).agg([
        pl.col("_any_cds").any().alias("_any"),
        pl.col("_complete_cds").all().alias("_all"),
    ])
    any_count = int(gene_groups.filter(pl.col("_any")).height)
    all_count = int(gene_groups.filter(pl.col("_all")).height)
    partial_count = int(gene_groups.filter(pl.col("_any") & ~pl.col("_all")).height)
    zero_count = int(gene_groups.filter(~pl.col("_any")).height)
    zero_count += len(gene_ids - set(gene_groups[gene_col].to_list()))

    transcript_count = int(working["transcript_id"].n_unique()) if "transcript_id" in working.columns else 0
    transcript_groups = (
        working.group_by("transcript_id")
        .agg(pl.col("_complete_cds").all().alias("_all"))
        if "transcript_id" in working.columns else pl.DataFrame({"_all": []}, schema={"_all": pl.Boolean})
    )

    return {
        "total_genes": len(gene_ids),
        "total_transcripts": transcript_count,
        "genes_with_any_cds_covered": any_count,
        "genes_with_all_cds_complete": all_count,
        "transcripts_with_all_cds_complete": int(transcript_groups.filter(pl.col("_all")).height),
        "partially_covered_genes": partial_count,
        "completely_uncovered_genes": zero_count,
        "continuous_cds_bp_total": total_bp,
        "continuous_cds_bp_covered": covered_bp,
        "continuous_cds_bp_coverage_pct": round(covered_bp / total_bp * 100, 2) if total_bp else 0.0,
    }


def compute_within_bed_scope_metrics(
    representative_cds_df: pl.DataFrame,
) -> dict[str, Any]:
    """Compute MANE completeness after restricting to the BED-defined gene scope.

    ``BED-defined gene scope`` is operationally defined as a MANE Select gene
    with at least one CDS row having ``covered_bp > 0``.  This function is
    intentionally separate from :func:`compute_mane_completeness_metrics`:
    the latter retains all MANE genes for global breadth, while this function
    excludes no-CDS-overlap genes from the completeness denominator.

    The input is expected to contain one MANE Select primary transcript per
    gene, as produced by ``build_mane_result``.  Completeness is always based
    on exact coordinate inclusion (``covered_bp >= total_len``), independent
    of the configurable 90% sensitivity flag.
    """
    required = {"covered_bp", "total_len"}
    missing = required - set(representative_cds_df.columns)
    if missing:
        raise ValueError(f"Missing required columns for within-BED-scope metrics: {sorted(missing)}")
    if representative_cds_df.is_empty():
        return {
            "total_mane_genes": 0,
            "total_mane_transcripts": 0,
            "gene_transcript_count_equal": True,
            "bed_defined_scope_genes": 0,
            "bed_defined_scope_genes_pct_global": 0.0,
            "fully_complete_genes_within_scope": 0,
            "fully_complete_transcripts_within_scope": 0,
            "fully_complete_transcript_pct_within_scope": 0.0,
            "incomplete_within_scope_genes": 0,
            "incomplete_within_scope_pct": 0.0,
            "no_cds_overlap_genes": 0,
            "no_cds_overlap_genes_pct_global": 0.0,
            "scope_total_cds_intervals": 0,
            "scope_complete_cds_intervals": 0,
            "scope_cds_interval_completeness_pct": 0.0,
            "scope_total_cds_bp": 0,
            "scope_covered_cds_bp": 0,
            "scope_cds_bp_inclusion_pct": 0.0,
            "global_total_cds_intervals": 0,
            "global_complete_cds_intervals": 0,
            "global_cds_interval_completeness_pct": 0.0,
            "global_total_cds_bp": 0,
            "global_covered_cds_bp": 0,
            "global_cds_bp_inclusion_pct": 0.0,
        }

    gene_col = "gene_id" if "gene_id" in representative_cds_df.columns else "gene_name"
    transcript_col = "transcript_id" if "transcript_id" in representative_cds_df.columns else None
    working = representative_cds_df.with_columns([
        (pl.col("covered_bp") > 0).alias("_bed_scope"),
        (pl.col("covered_bp") >= pl.col("total_len")).alias("_complete"),
    ])
    gene_groups = working.group_by(gene_col).agg([
        pl.col("_bed_scope").any().alias("_bed_scope"),
        pl.col("_complete").all().alias("_complete"),
    ])
    total_genes = gene_groups.height
    scope_gene_ids = gene_groups.filter(pl.col("_bed_scope"))[gene_col].to_list()
    scope_genes = gene_groups.filter(pl.col("_bed_scope"))
    complete_genes = scope_genes.filter(pl.col("_complete"))
    incomplete_genes = scope_genes.filter(~pl.col("_complete"))
    no_overlap_genes = gene_groups.filter(~pl.col("_bed_scope"))
    scope_cds = working.filter(pl.col(gene_col).is_in(scope_gene_ids))

    total_transcripts = int(working[transcript_col].n_unique()) if transcript_col else 0
    complete_transcripts = (
        int(working.filter(pl.col(gene_col).is_in(complete_genes[gene_col].to_list()))[transcript_col].n_unique())
        if transcript_col and complete_genes.height else 0
    )
    total_cds = working.height
    complete_cds = int(working["_complete"].sum())
    total_bp = int(working["total_len"].sum())
    covered_bp = int(working["covered_bp"].sum())
    scope_total_cds = scope_cds.height
    scope_complete_cds = int(scope_cds["_complete"].sum()) if scope_total_cds else 0
    scope_total_bp = int(scope_cds["total_len"].sum()) if scope_total_cds else 0
    scope_covered_bp = int(scope_cds["covered_bp"].sum()) if scope_total_cds else 0

    result = {
        "total_mane_genes": total_genes,
        "total_mane_transcripts": total_transcripts,
        "gene_transcript_count_equal": total_genes == total_transcripts,
        "bed_defined_scope_genes": scope_genes.height,
        "bed_defined_scope_genes_pct_global": round(scope_genes.height / total_genes * 100, 2) if total_genes else 0.0,
        "fully_complete_genes_within_scope": complete_genes.height,
        "fully_complete_transcripts_within_scope": complete_transcripts,
        "fully_complete_transcript_pct_within_scope": round(complete_transcripts / scope_genes.height * 100, 2) if scope_genes.height else 0.0,
        "incomplete_within_scope_genes": incomplete_genes.height,
        "incomplete_within_scope_pct": round(incomplete_genes.height / scope_genes.height * 100, 2) if scope_genes.height else 0.0,
        "no_cds_overlap_genes": no_overlap_genes.height,
        "no_cds_overlap_genes_pct_global": round(no_overlap_genes.height / total_genes * 100, 2) if total_genes else 0.0,
        "scope_total_cds_intervals": scope_total_cds,
        "scope_complete_cds_intervals": scope_complete_cds,
        "scope_cds_interval_completeness_pct": round(scope_complete_cds / scope_total_cds * 100, 2) if scope_total_cds else 0.0,
        "scope_total_cds_bp": scope_total_bp,
        "scope_covered_cds_bp": scope_covered_bp,
        "scope_cds_bp_inclusion_pct": round(scope_covered_bp / scope_total_bp * 100, 2) if scope_total_bp else 0.0,
        "global_total_cds_intervals": total_cds,
        "global_complete_cds_intervals": complete_cds,
        "global_cds_interval_completeness_pct": round(complete_cds / total_cds * 100, 2) if total_cds else 0.0,
        "global_total_cds_bp": total_bp,
        "global_covered_cds_bp": covered_bp,
        "global_cds_bp_inclusion_pct": round(covered_bp / total_bp * 100, 2) if total_bp else 0.0,
    }
    assert total_genes == complete_genes.height + incomplete_genes.height + no_overlap_genes.height
    assert scope_genes.height == complete_genes.height + incomplete_genes.height
    return result


def compute_mane_summary(
    representative_cds_df: pl.DataFrame,
    noncovered_genes_df: pl.DataFrame,
) -> dict[str, Any]:
    """
    Return overall MANE coverage summary statistics.

    Args:
        representative_cds_df: CDS-level coverage DataFrame for representative transcripts.
        noncovered_genes_df: DataFrame of genes with no coverage.

    Returns:
        Dict with total_genes, covered_genes, uncovered_genes,
        total_cds, covered_cds, gene_coverage_pct, cds_coverage_pct.
    """
    gene_col = "gene_id" if "gene_id" in representative_cds_df.columns else "gene_name"
    if representative_cds_df.is_empty():
        gene_ids_covered = pl.DataFrame(schema={gene_col: pl.Utf8})
    elif "gene_selected" in representative_cds_df.columns:
        gene_ids_covered = representative_cds_df.filter(pl.col("gene_selected")).select(gene_col).unique()
    else:
        gene_ids_covered = (
            representative_cds_df.group_by(gene_col)
            .agg(pl.col("covered").sum().alias("covered_n"))
            .filter(pl.col("covered_n") > 0).select(gene_col)
        )

    gene_ids_noncov = (
        noncovered_genes_df.select(gene_col).unique()
        if gene_col in noncovered_genes_df.columns
        else pl.DataFrame(schema={gene_col: pl.Utf8})
    )
    covered_values = gene_ids_covered[gene_col].to_list()
    if covered_values:
        gene_ids_noncov = gene_ids_noncov.filter(
            ~pl.col(gene_col).is_in(covered_values)
        )

    total_genes = gene_ids_covered.height + gene_ids_noncov.height
    covered_genes = gene_ids_covered.height
    uncovered_genes = gene_ids_noncov.height

    total_cds = representative_cds_df.height
    covered_cds = representative_cds_df.filter(pl.col("covered")).height if "covered" in representative_cds_df.columns else 0

    total_bp = int(representative_cds_df["total_len"].sum()) if "total_len" in representative_cds_df.columns else 0
    covered_bp = int(representative_cds_df["covered_bp"].sum()) if "covered_bp" in representative_cds_df.columns else 0

    gene_pct = round(covered_genes / total_genes * 100, 2) if total_genes > 0 else 0.0
    cds_pct = round(covered_cds / total_cds * 100, 2) if total_cds > 0 else 0.0

    assert total_genes == covered_genes + uncovered_genes
    assert total_cds == covered_cds + (total_cds - covered_cds)

    summary = {
        "total_genes": total_genes,
        "covered_genes": covered_genes,
        "uncovered_genes": uncovered_genes,
        "total_cds": total_cds,
        "covered_cds": covered_cds,
        "uncovered_cds": total_cds - covered_cds,
        "gene_coverage_pct": gene_pct,
        "cds_coverage_pct": cds_pct,
        "total_bp": total_bp,
        "covered_bp": covered_bp,
        "uncovered_bp": total_bp - covered_bp,
        "bp_coverage_pct": round(covered_bp / total_bp * 100, 2) if total_bp > 0 else 0.0,
    }
    summary.update(compute_mane_completeness_metrics(
        representative_cds_df, noncovered_genes_df
    ))
    return summary


def compute_gene_coverage(representative_cds_df: pl.DataFrame) -> pl.DataFrame:
    """
    Compute per-gene coverage statistics.

    Args:
        representative_cds_df: CDS-level coverage DataFrame for representative transcripts.

    Returns:
        Columns: gene_name, gene_id, transcript_id, top_tag, ncbi_tr,
                 total_cds, covered_cds, uncovered_cds, coverage_pct, avg_fraction.
    """
    has_ncbi = "ncbi_tr" in representative_cds_df.columns
    has_bp = "total_len" in representative_cds_df.columns

    group_col = "gene_id" if "gene_id" in representative_cds_df.columns else "gene_name"
    agg_exprs = [
        pl.first("gene_name").alias("gene_name") if "gene_name" in representative_cds_df.columns else None,
        pl.first("transcript_id"),
        pl.first("top_tag"),
        pl.len().alias("total_cds"),
        pl.col("covered").sum().alias("covered_cds"),
    ]
    agg_exprs = [expr for expr in agg_exprs if expr is not None]
    if has_ncbi:
        # Keep the existing list-to-string presentation while grouping by ID.
        agg_exprs.insert(2 if "gene_name" in representative_cds_df.columns else 1,
                         pl.first("ncbi_tr").list.join(",").alias("ncbi_tr"))
    if has_bp:
        agg_exprs.extend([
            pl.col("total_len").sum().alias("total_bp"),
            pl.col("covered_bp").sum().alias("covered_bp"),
        ])

    result = (
        representative_cds_df
        .group_by(group_col)
        .agg(agg_exprs)
        .with_columns(
            (pl.col("total_cds") - pl.col("covered_cds")).alias("uncovered_cds"),
            (pl.col("covered_cds") / pl.col("total_cds") * 100)
            .round(2)
            .alias("coverage_pct"),
        )
    )
    if group_col == "gene_id":
        result = result.rename({"gene_id": "gene_id"})

    if has_bp:
        result = result.with_columns(
            (pl.col("covered_bp") / pl.col("total_bp") * 100)
            .round(2)
            .alias("bp_coverage_pct"),
        )

    result = result.sort("coverage_pct")
    return result


def compute_tag_distribution(representative_df: pl.DataFrame) -> pl.DataFrame:
    """
    Aggregate gene count by representative transcript selection tag.

    Args:
        representative_df: Per-gene representative transcript DataFrame.

    Returns:
        Columns: top_tag, gene_count, pct.
    """
    total = representative_df.height
    tag_col = "selection_class" if "selection_class" in representative_df.columns else "top_tag"
    if total == 0:
        return pl.DataFrame(schema={
            "selection_class": pl.Utf8, "top_tag": pl.Utf8,
            "gene_count": pl.UInt32, "pct": pl.Float64,
        })
    result = (
        representative_df
        .group_by(tag_col)
        .agg(pl.len().alias("gene_count"))
        .with_columns(
            (pl.col("gene_count") / total * 100).round(2).alias("pct")
        )
        .sort("gene_count", descending=True)
    )
    if tag_col == "selection_class":
        result = result.with_columns(pl.col("selection_class").alias("top_tag"))
    else:
        result = result.with_columns(pl.col("top_tag").alias("selection_class"))
    return result


def compute_chromosome_coverage(representative_cds_df: pl.DataFrame) -> pl.DataFrame:
    """
    Compute per-chromosome CDS coverage statistics.

    Args:
        representative_cds_df: CDS-level coverage DataFrame for representative transcripts.

    Returns:
        Columns: chrom, total_cds, covered_cds, uncovered_cds, coverage_pct.
    """
    chrom_col = "seqname" if "seqname" in representative_cds_df.columns else "chrom"

    result = (
        representative_cds_df
        .group_by(chrom_col)
        .agg(
            pl.len().alias("total_cds"),
            pl.col("covered").sum().alias("covered_cds"),
        )
        .with_columns(
            (pl.col("total_cds") - pl.col("covered_cds")).alias("uncovered_cds"),
            (pl.col("covered_cds") / pl.col("total_cds") * 100)
            .round(2)
            .alias("coverage_pct"),
        )
        .rename({chrom_col: "chrom"})
    )

    chrom_order = [str(i) for i in range(1, 23)] + ["X", "Y", "MT"]
    chr_chrom_order = [f"chr{c}" for c in chrom_order]
    order_map = {c: i for i, c in enumerate(chrom_order + chr_chrom_order)}

    result = (
        result
        .with_columns(
            pl.col("chrom")
            .replace_strict(order_map, default=99)
            .alias("_sort_key")
        )
        .sort("_sort_key")
        .drop("_sort_key")
    )
    return result


def compute_clinical_plus_summary(
    clinical_plus_cds_df: pl.DataFrame,
) -> dict[str, Any]:
    """Compute overall summary for MANE Plus Clinical transcripts.

    Args:
        clinical_plus_cds_df: CDS-level coverage for Plus Clinical transcripts.

    Returns:
        Dict with total_genes, covered_genes, partial_genes, uncovered_genes,
        total_cds, covered_cds, cds_coverage_pct, total_bp, covered_bp, bp_coverage_pct.
    """
    if clinical_plus_cds_df.is_empty():
        return {
            "total_genes": 0, "covered_genes": 0, "partial_genes": 0,
            "uncovered_genes": 0, "total_cds": 0, "covered_cds": 0,
            "cds_coverage_pct": 0.0, "total_bp": 0, "covered_bp": 0,
            "bp_coverage_pct": 0.0,
        }

    has_bp = "total_len" in clinical_plus_cds_df.columns

    group_col = "gene_id" if "gene_id" in clinical_plus_cds_df.columns else "gene_name"
    gene_stats = (
        clinical_plus_cds_df
        .group_by(group_col)
        .agg(
            pl.len().alias("total_cds"),
            pl.col("covered").sum().alias("covered_cds"),
        )
        .with_columns(
            (pl.col("covered_cds") / pl.col("total_cds") * 100)
            .round(2).alias("cds_pct"),
        )
    )

    total_genes = gene_stats.height
    covered_genes = gene_stats.filter(pl.col("cds_pct") >= 100.0).height
    uncovered_genes = gene_stats.filter(pl.col("covered_cds") == 0).height
    partial_genes = total_genes - covered_genes - uncovered_genes

    total_cds = clinical_plus_cds_df.height
    covered_cds = int(clinical_plus_cds_df["covered"].sum())
    cds_pct = round(covered_cds / total_cds * 100, 2) if total_cds > 0 else 0.0

    total_bp = 0
    covered_bp = 0
    bp_pct = 0.0
    if has_bp:
        total_bp = int(clinical_plus_cds_df["total_len"].sum())
        covered_bp = int(clinical_plus_cds_df["covered_bp"].sum())
        bp_pct = round(covered_bp / total_bp * 100, 2) if total_bp > 0 else 0.0

    return {
        "total_genes": total_genes,
        "covered_genes": covered_genes,
        "partial_genes": partial_genes,
        "uncovered_genes": uncovered_genes,
        "total_cds": total_cds,
        "covered_cds": covered_cds,
        "cds_coverage_pct": cds_pct,
        "total_bp": total_bp,
        "covered_bp": covered_bp,
        "bp_coverage_pct": bp_pct,
    }


def compute_selection_class_summary(cds_df: pl.DataFrame) -> dict[str, Any]:
    """Summarize one non-primary transcript class by stable gene ID."""
    if cds_df.is_empty():
        return {
            "total_genes": 0, "covered_genes": 0, "partial_genes": 0,
            "uncovered_genes": 0, "total_cds": 0, "covered_cds": 0,
            "cds_coverage_pct": 0.0, "total_bp": 0, "covered_bp": 0,
            "bp_coverage_pct": 0.0,
        }
    group_col = "gene_id" if "gene_id" in cds_df.columns else "gene_name"
    genes = cds_df.group_by(group_col).agg(
        pl.len().alias("total_cds"), pl.col("covered").sum().alias("covered_cds")
    )
    total_genes = genes.height
    covered_genes = genes.filter(pl.col("covered_cds") == pl.col("total_cds")).height
    uncovered_genes = genes.filter(pl.col("covered_cds") == 0).height
    total_cds = cds_df.height
    covered_cds = int(cds_df["covered"].sum())
    total_bp = int(cds_df["total_len"].sum()) if "total_len" in cds_df.columns else 0
    covered_bp = int(cds_df["covered_bp"].sum()) if "covered_bp" in cds_df.columns else 0
    return {
        "total_genes": total_genes,
        "covered_genes": covered_genes,
        "partial_genes": total_genes - covered_genes - uncovered_genes,
        "uncovered_genes": uncovered_genes,
        "total_cds": total_cds,
        "covered_cds": covered_cds,
        "cds_coverage_pct": round(covered_cds / total_cds * 100, 2) if total_cds else 0.0,
        "total_bp": total_bp,
        "covered_bp": covered_bp,
        "bp_coverage_pct": round(covered_bp / total_bp * 100, 2) if total_bp else 0.0,
    }


def compute_clinical_plus_gene_table(
    clinical_plus_cds_df: pl.DataFrame,
) -> pl.DataFrame:
    """Compute per-gene Clinical Plus coverage table.

    Args:
        clinical_plus_cds_df: CDS-level coverage for Plus Clinical transcripts.

    Returns:
        DataFrame with gene_name, transcript_id, ncbi_tr, total_cds, covered_cds,
        cds_pct, total_bp, covered_bp, bp_pct columns.
    """
    if clinical_plus_cds_df.is_empty():
        return pl.DataFrame()

    has_bp = "total_len" in clinical_plus_cds_df.columns
    has_ncbi = "ncbi_tr" in clinical_plus_cds_df.columns

    group_col = "gene_id" if "gene_id" in clinical_plus_cds_df.columns else "gene_name"
    agg_exprs = [
        pl.first("gene_name").alias("gene_name") if group_col == "gene_id" else None,
        pl.first("transcript_id"),
        pl.len().alias("total_cds"),
        pl.col("covered").sum().alias("covered_cds"),
    ]
    agg_exprs = [expr for expr in agg_exprs if expr is not None]
    if has_ncbi:
        agg_exprs.insert(1 if group_col == "gene_id" else 0, pl.first("ncbi_tr"))
    if has_bp:
        agg_exprs.extend([
            pl.col("total_len").sum().alias("total_bp"),
            pl.col("covered_bp").sum().alias("covered_bp"),
        ])

    result = (
        clinical_plus_cds_df
        .group_by(group_col)
        .agg(agg_exprs)
        .with_columns(
            (pl.col("covered_cds") / pl.col("total_cds") * 100)
            .round(2).alias("cds_pct"),
        )
    )

    if has_ncbi and "ncbi_tr" in result.columns:
        dtype = result["ncbi_tr"].dtype
        if dtype == pl.List(pl.Utf8) or str(dtype).startswith("List"):
            result = result.with_columns(pl.col("ncbi_tr").list.join(", "))

    if has_bp:
        result = result.with_columns(
            (pl.col("covered_bp") / pl.col("total_bp") * 100)
            .round(2).alias("bp_pct"),
        )

    return result.sort("gene_name" if "gene_name" in result.columns else group_col)


def compute_select_vs_clinical_plus(
    representative_cds_df: pl.DataFrame,
    clinical_plus_cds_df: pl.DataFrame,
) -> pl.DataFrame:
    """Compare MANE Select vs Plus Clinical coverage per gene.

    Args:
        representative_cds_df: CDS coverage for Select transcripts.
        clinical_plus_cds_df: CDS coverage for Plus Clinical transcripts.

    Returns:
        DataFrame comparing select_bp_pct vs plus_bp_pct with delta.
    """
    if clinical_plus_cds_df.is_empty():
        return pl.DataFrame()

    has_bp = "total_len" in representative_cds_df.columns

    group_col = "gene_id" if "gene_id" in representative_cds_df.columns else "gene_name"
    plus_group_col = "gene_id" if "gene_id" in clinical_plus_cds_df.columns else "gene_name"
    select_genes = (
        representative_cds_df
        .group_by(group_col)
        .agg(
            *([pl.first("gene_name").alias("gene_name")] if group_col == "gene_id" else []),
            pl.first("transcript_id").alias("select_tr"),
            pl.col("covered").sum().alias("select_covered_cds"),
            pl.len().alias("select_total_cds"),
            *([pl.col("covered_bp").sum().alias("select_covered_bp"),
               pl.col("total_len").sum().alias("select_total_bp")] if has_bp else []),
        )
        .with_columns(
            (pl.col("select_covered_cds") / pl.col("select_total_cds") * 100)
            .round(2).alias("select_cds_pct"),
            *([
                (pl.col("select_covered_bp") / pl.col("select_total_bp") * 100)
                .round(2).alias("select_bp_pct")
            ] if has_bp else []),
        )
    )

    has_bp_plus = "total_len" in clinical_plus_cds_df.columns
    plus_genes = (
        clinical_plus_cds_df
        .group_by(plus_group_col)
        .agg(
            *([pl.first("gene_name").alias("gene_name")] if plus_group_col == "gene_id" else []),
            pl.first("transcript_id").alias("plus_tr"),
            pl.col("covered").sum().alias("plus_covered_cds"),
            pl.len().alias("plus_total_cds"),
            *([pl.col("covered_bp").sum().alias("plus_covered_bp"),
               pl.col("total_len").sum().alias("plus_total_bp")] if has_bp_plus else []),
        )
        .with_columns(
            (pl.col("plus_covered_cds") / pl.col("plus_total_cds") * 100)
            .round(2).alias("plus_cds_pct"),
            *([
                (pl.col("plus_covered_bp") / pl.col("plus_total_bp") * 100)
                .round(2).alias("plus_bp_pct")
            ] if has_bp_plus else []),
        )
    )

    join_col = "gene_id" if group_col == plus_group_col == "gene_id" else "gene_name"
    comparison = plus_genes.join(select_genes, on=join_col, how="left")

    display_cols = [join_col, "gene_name"] if join_col == "gene_id" else ["gene_name"]
    display_cols.extend(["select_tr", "select_cds_pct"])
    if "select_bp_pct" in comparison.columns:
        display_cols.append("select_bp_pct")
    display_cols.extend(["plus_tr", "plus_cds_pct"])
    if "plus_bp_pct" in comparison.columns:
        display_cols.append("plus_bp_pct")

    comparison = comparison.select([c for c in display_cols if c in comparison.columns])

    if "select_bp_pct" in comparison.columns and "plus_bp_pct" in comparison.columns:
        comparison = comparison.with_columns(
            (pl.col("plus_bp_pct") - pl.col("select_bp_pct").fill_null(0.0))
            .round(2).alias("delta_bp_pct"),
        )
    elif "select_cds_pct" in comparison.columns and "plus_cds_pct" in comparison.columns:
        comparison = comparison.with_columns(
            (pl.col("plus_cds_pct") - pl.col("select_cds_pct").fill_null(0.0))
            .round(2).alias("delta_cds_pct"),
        )

    return comparison.sort("gene_name" if "gene_name" in comparison.columns else join_col)


def compute_uncovered_gene_list(
    noncovered_genes_df: pl.DataFrame,
) -> pl.DataFrame:
    """
    Return list of genes with no BED coverage.

    Args:
        noncovered_genes_df: DataFrame of genes with no coverage.

    Returns:
        Columns: gene_name, gene_id, transcript_id, top_tag.
    """
    cols = ["gene_name", "gene_id", "transcript_id", "top_tag"]
    available = [c for c in cols if c in noncovered_genes_df.columns]

    return (
        noncovered_genes_df
        .select(available)
        .unique(subset=["gene_id"])
        .sort("gene_name")
    )
