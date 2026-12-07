"""
Classify reasons why ClinVar pathogenic variants are uncovered by user BED.

Categories (priority order):
  INTRONIC       — MC field contains intron_variant
  UTR            — MC field contains 5/3 prime UTR variant
  NON_CODING     — MC field contains non_coding_transcript variant
  UPSTREAM       — MC field contains upstream_gene_variant
  DOWNSTREAM     — MC field contains downstream_gene_variant
  NO_MANE_TR     — Gene not present in MANE gene map
  DISTAL_CDS_Nbp — Variant is N bp away from nearest CDS
  PANEL_GAP      — Within/near CDS but user panel simply does not cover
"""

from __future__ import annotations

import io
import base64

import polars as pl

from src.REPORT.clinvar_filter import expand_variant_genes

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.REPORT.vcf_utils import parse_mc_types as _parse_mc_types


_MC_REASON_MAP: list[tuple[str, str]] = [
    ("intron_variant", "INTRONIC"),
    ("5_prime_UTR_variant", "UTR"),
    ("3_prime_UTR_variant", "UTR"),
    ("non_coding_transcript", "NON_CODING"),
    ("upstream_gene_variant", "UPSTREAM"),
    ("downstream_gene_variant", "DOWNSTREAM"),
]


def classify_single_variant(
    mc: str,
    dist_nearest_exon: int | None,
    exon_number: str | None,
    gene: str,
    mane_gene_set: set[str],
) -> tuple[str, str]:
    """Classify the uncovered reason for a single variant.

    Args:
        mc: Raw MC field from ClinVar.
        dist_nearest_exon: Distance to nearest CDS (0 if within CDS, -1 if unknown).
        exon_number: Exon number if variant overlaps a CDS region.
        gene: Gene symbol.
        mane_gene_set: Set of gene symbols with MANE transcripts.

    Returns:
        (reason_code, detail_text) tuple.
    """
    mc_types = _parse_mc_types(mc)

    for mc_keyword, reason_code in _MC_REASON_MAP:
        for mt in mc_types:
            if mc_keyword in mt:
                return reason_code, mc_keyword

    if gene and gene not in mane_gene_set:
        return "NO_MANE_TR", "gene not in MANE transcripts"

    if dist_nearest_exon is not None and dist_nearest_exon > 0:
        return f"DISTAL_CDS_{dist_nearest_exon}bp", f"{dist_nearest_exon}bp from nearest CDS"

    return "PANEL_GAP", "within/near CDS but not in user BED"


def assign_uncov_reasons(
    result_df: pl.DataFrame,
    mane_gene_set: set[str],
) -> pl.DataFrame:
    """Add uncov_reason and uncov_detail columns to ClinVar result DataFrame.

    Only classifies uncovered variants. Covered variants get empty strings.
    Requires 'covered', 'MC', 'GENE' columns. Optionally uses
    'exon_number' and 'dist_nearest_exon' if present.

    Args:
        result_df: ClinVar result DataFrame with covered column.
        mane_gene_set: Set of gene symbols present in MANE.

    Returns:
        DataFrame with uncov_reason, uncov_detail columns added.
    """
    if result_df.is_empty():
        return result_df.with_columns(
            pl.lit("").alias("uncov_reason"),
            pl.lit("").alias("uncov_detail"),
        )

    has_exon = "exon_number" in result_df.columns
    has_dist = "dist_nearest_exon" in result_df.columns

    reasons: list[str] = []
    details: list[str] = []

    for row in result_df.iter_rows(named=True):
        if row.get("covered", False):
            reasons.append("")
            details.append("")
            continue

        mc = str(row.get("MC", "") or "")
        gene = str(row.get("GENE", "") or "")
        exon_num = row.get("exon_number") if has_exon else None
        dist = row.get("dist_nearest_exon") if has_dist else None
        if dist is not None:
            try:
                dist = int(dist)
            except (ValueError, TypeError):
                dist = None

        reason, detail = classify_single_variant(
            mc=mc,
            dist_nearest_exon=dist,
            exon_number=exon_num,
            gene=gene,
            mane_gene_set=mane_gene_set,
        )
        reasons.append(reason)
        details.append(detail)

    return result_df.with_columns(
        pl.Series("uncov_reason", reasons, dtype=pl.Utf8),
        pl.Series("uncov_detail", details, dtype=pl.Utf8),
    )


def summarize_uncov_reasons(result_df: pl.DataFrame) -> pl.DataFrame:
    """Compute overall uncovered reason distribution.

    Args:
        result_df: DataFrame with uncov_reason column.

    Returns:
        DataFrame with reason, count, percentage columns (sorted by count desc).
    """
    if "uncov_reason" not in result_df.columns:
        return pl.DataFrame(schema={"reason": pl.Utf8, "count": pl.UInt32, "percentage": pl.Float64})

    uncovered = result_df.filter(
        (pl.col("uncov_reason") != "") & pl.col("uncov_reason").is_not_null()
    )
    if uncovered.is_empty():
        return pl.DataFrame(schema={"reason": pl.Utf8, "count": pl.UInt32, "percentage": pl.Float64})

    normalized = uncovered.with_columns(
        pl.when(pl.col("uncov_reason").str.starts_with("DISTAL_CDS_"))
        .then(pl.lit("DISTAL_CDS"))
        .otherwise(pl.col("uncov_reason"))
        .alias("_reason_group")
    )

    total = normalized.height
    return (
        normalized
        .group_by("_reason_group")
        .agg(pl.len().alias("count"))
        .with_columns(
            (pl.col("count") / total * 100).round(1).alias("percentage"),
        )
        .rename({"_reason_group": "reason"})
        .sort("count", descending=True)
    )


def gene_uncov_reason_summary(
    result_df: pl.DataFrame,
    gene_col: str = "GENE",
) -> pl.DataFrame:
    """Compute per-gene uncovered reason distribution string.

    Args:
        result_df: DataFrame with uncov_reason and gene columns.
        gene_col: Gene column name.

    Returns:
        DataFrame with gene_col, uncov_reasons columns.
    """
    if "uncov_reason" not in result_df.columns or gene_col not in result_df.columns:
        return pl.DataFrame(schema={gene_col: pl.Utf8, "uncov_reasons": pl.Utf8})

    uncovered = expand_variant_genes(result_df, gene_col).filter(
        (pl.col("uncov_reason") != "") & pl.col("uncov_reason").is_not_null()
    )
    if uncovered.is_empty():
        return pl.DataFrame(schema={gene_col: pl.Utf8, "uncov_reasons": pl.Utf8})

    normalized = uncovered.with_columns(
        pl.when(pl.col("uncov_reason").str.starts_with("DISTAL_CDS_"))
        .then(pl.lit("DISTAL_CDS"))
        .otherwise(pl.col("uncov_reason"))
        .alias("_reason_group")
    )

    per_gene_reason = (
        normalized
        .group_by([gene_col, "_reason_group"])
        .agg(pl.len().alias("n"))
        .sort([gene_col, "n"], descending=[False, True])
    )

    summaries: dict[str, str] = {}
    for row in per_gene_reason.iter_rows(named=True):
        gene = row[gene_col]
        reason = row["_reason_group"]
        n = row["n"]
        entry = f"{reason}:{n}"
        if gene in summaries:
            summaries[gene] += f", {entry}"
        else:
            summaries[gene] = entry

    return pl.DataFrame({
        gene_col: list(summaries.keys()),
        "uncov_reasons": list(summaries.values()),
    })


def _truncate_label(name: str, max_len: int = 15) -> str:
    """Truncate label text exceeding max_len with '...' suffix."""
    if len(name) <= max_len:
        return name
    return name[:max_len] + "..."


def make_reason_pie_chart(reason_summary_df: pl.DataFrame) -> str:
    """Create a pie chart of uncovered reason distribution as base64 PNG.

    Labels are shown in a right-side legend instead of directly on the pie
    to prevent text overlap when many categories are present.

    Args:
        reason_summary_df: Result of summarize_uncov_reasons().

    Returns:
        Base64-encoded PNG string, or empty string if no data.
    """
    if reason_summary_df.is_empty():
        return ""

    labels = reason_summary_df["reason"].to_list()
    counts = reason_summary_df["count"].to_list()

    color_map = {
        "INTRONIC": "#6c757d",
        "UTR": "#17a2b8",
        "NON_CODING": "#ffc107",
        "UPSTREAM": "#fd7e14",
        "DOWNSTREAM": "#e83e8c",
        "NO_MANE_TR": "#6610f2",
        "DISTAL_CDS": "#20c997",
        "PANEL_GAP": "#dc3545",
    }
    colors = [color_map.get(lbl, "#adb5bd") for lbl in labels]

    fig, ax = plt.subplots(figsize=(8, 5))
    wedges, _, autotexts = ax.pie(
        counts,
        labels=None,
        autopct="%1.1f%%",
        colors=colors,
        startangle=90,
        pctdistance=0.75,
    )
    for at in autotexts:
        at.set_fontsize(8)

    legend_labels = [
        f"{_truncate_label(lbl)} ({cnt:,})"
        for lbl, cnt in zip(labels, counts)
    ]
    ax.legend(
        wedges, legend_labels,
        loc="center left", bbox_to_anchor=(1.0, 0.5),
        fontsize=9, framealpha=0.9, edgecolor="#ccc",
    )
    ax.set_title("Uncovered Variant Reason Distribution", fontsize=12)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


_REASON_DESCRIPTIONS: dict[str, str] = {
    "INTRONIC": "Variant is in an intron (not in coding/exon region)",
    "UTR": "Variant is in 5' or 3' untranslated region",
    "NON_CODING": "Variant is on a non-coding transcript",
    "UPSTREAM": "Variant is upstream of the gene",
    "DOWNSTREAM": "Variant is downstream of the gene",
    "NO_MANE_TR": "Gene does not have a MANE Select transcript",
    "DISTAL_CDS": "Variant is distant from the nearest CDS boundary",
    "PANEL_GAP": "Within/near CDS but not covered by user BED panel",
}


def get_reason_descriptions() -> dict[str, str]:
    """Return human-readable descriptions for each reason code."""
    return dict(_REASON_DESCRIPTIONS)
