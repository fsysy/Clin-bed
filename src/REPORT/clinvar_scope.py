"""ClinVar record classification within a BED-defined MANE gene scope."""

from __future__ import annotations

from typing import Any

import polars as pl

from src.REPORT.clinvar_filter import STRICT_REVIEW_STATUSES, expand_variant_genes


STATUS_NO_GENE = "no_gene_annotation"
STATUS_NON_MANE = "non_mane_gene_annotation"
STATUS_MANE_OUT_OF_SCOPE = "mane_mapped_out_of_scope"
STATUS_SCOPE = "scope_mapped"


def classify_clinvar_records(
    clinvar_df: pl.DataFrame,
    mane_gene_set: set[str],
    scope_gene_set: set[str],
) -> pl.DataFrame:
    """Classify each original ClinVar record using existing gene annotation.

    ``GENEINFO`` expansion is delegated to the existing
    :func:`expand_variant_genes` helper.  A record is scope-mapped when at
    least one associated gene is in ``scope_gene_set``; the original record is
    retained once, including for multi-gene records.
    """
    if "GENE" not in clinvar_df.columns:
        raise ValueError("ClinVar dataframe must contain the existing GENE annotation column")

    working = clinvar_df
    if "__record_id" not in working.columns:
        working = working.with_row_index("__record_id")

    expanded = expand_variant_genes(working, "GENE")
    gene_map: dict[int, set[str]] = {}
    if not expanded.is_empty():
        for row in expanded.select(["__record_id", "GENE"]).iter_rows(named=True):
            gene = row["GENE"]
            if gene is not None and str(gene).strip() not in {"", "."}:
                gene_map.setdefault(int(row["__record_id"]), set()).add(str(gene))

    statuses: list[str] = []
    multi_gene: list[bool] = []
    scope_mapped: list[bool] = []
    mane_mapped: list[bool] = []
    for record_id in working["__record_id"].to_list():
        genes = gene_map.get(int(record_id), set())
        in_mane = bool(genes & mane_gene_set)
        in_scope = bool(genes & scope_gene_set)
        if not genes:
            status = STATUS_NO_GENE
        elif not in_mane:
            status = STATUS_NON_MANE
        elif in_scope:
            status = STATUS_SCOPE
        else:
            status = STATUS_MANE_OUT_OF_SCOPE
        statuses.append(status)
        multi_gene.append(len(genes) > 1)
        scope_mapped.append(in_scope)
        mane_mapped.append(in_mane)

    return working.with_columns(
        pl.Series("clinvar_scope_status", statuses, dtype=pl.String),
        pl.Series("clinvar_multi_gene_record", multi_gene, dtype=pl.Boolean),
        pl.Series("clinvar_scope_mapped", scope_mapped, dtype=pl.Boolean),
        pl.Series("clinvar_mane_mapped", mane_mapped, dtype=pl.Boolean),
    )


def _coverage_stats(df: pl.DataFrame) -> dict[str, Any]:
    total = df.height
    covered = int(df["covered"].sum()) if total else 0
    return {
        "total": total,
        "covered": covered,
        "percentage": round(covered / total * 100, 2) if total else 0.0,
    }


def compute_global_and_scope_clinvar_stats(classified_df: pl.DataFrame) -> dict[str, Any]:
    """Return global and scope-restricted Broad/Strict coordinate metrics."""
    if "clinvar_scope_status" not in classified_df.columns:
        raise ValueError("Classified dataframe must contain clinvar_scope_status")
    global_broad = classified_df
    scope_broad = classified_df.filter(pl.col("clinvar_scope_status") == STATUS_SCOPE)
    global_strict = classified_df.filter(pl.col("CLNREVSTAT").is_in(list(STRICT_REVIEW_STATUSES)))
    scope_strict = global_strict.filter(pl.col("clinvar_scope_status") == STATUS_SCOPE)

    result: dict[str, Any] = {}
    for prefix, frame in (
        ("global_broad", global_broad),
        ("scope_broad", scope_broad),
        ("global_strict", global_strict),
        ("scope_strict", scope_strict),
    ):
        result[prefix] = _coverage_stats(frame)
    result["broad_denominator_reduction"] = result["global_broad"]["total"] - result["scope_broad"]["total"]
    result["strict_denominator_reduction"] = result["global_strict"]["total"] - result["scope_strict"]["total"]

    for prefix, frame in (("broad", global_broad), ("strict", global_strict)):
        counts = frame["clinvar_scope_status"].value_counts()
        result[f"{prefix}_mapping_status_counts"] = {
            row["clinvar_scope_status"]: int(row["count"])
            for row in counts.iter_rows(named=True)
        }
        result[f"{prefix}_multi_gene_records_total"] = int(frame["clinvar_multi_gene_record"].sum()) if frame.height else 0
        result[f"{prefix}_multi_gene_records_scope"] = int(
            frame.filter(pl.col("clinvar_scope_mapped"))["clinvar_multi_gene_record"].sum()
        ) if frame.filter(pl.col("clinvar_scope_mapped")).height else 0
    return result
