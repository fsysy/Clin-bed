"""
Integrated Report renderer — ClinVar + MANE combined HTML report and TSV export.

Generates charts (risk classification donut, dual coverage bar, chromosome comparison)
and renders the Jinja2 HTML template.
"""

import base64
import datetime
import io
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
from jinja2 import Environment, FileSystemLoader


_TEMPLATE_DIR = Path(__file__).resolve().parent / "template"

_RISK_COLORS = {
    "High Risk": "#dc3545",
    "Variant Gap": "#fd7e14",
    "CDS Gap": "#ffc107",
    "OK": "#28a745",
    "No Data": "#adb5bd",
}


def _df_to_html_table(df: pl.DataFrame) -> str:
    """Convert polars DataFrame to HTML <table> string."""
    if df.is_empty():
        return "<p>No data</p>"

    header = "".join(f"<th>{col}</th>" for col in df.columns)
    rows_html = ""
    for row in df.iter_rows():
        cells = "".join(f"<td>{val}</td>" for val in row)
        rows_html += f"<tr>{cells}</tr>\n"

    return f"<table><thead><tr>{header}</tr></thead><tbody>{rows_html}</tbody></table>"


def _make_risk_donut(summary: dict[str, Any]) -> str:
    """
    Generate risk-class gene distribution donut chart.

    Args:
        summary: Result of compute_integrated_summary().

    Returns:
        Base64-encoded PNG string.
    """
    labels_raw = ["High Risk", "Variant Gap", "CDS Gap", "OK", "No Data"]
    sizes_raw = [
        summary["high_risk"],
        summary["variant_gap"],
        summary["cds_gap"],
        summary["ok_count"],
        summary["no_data"],
    ]

    nonzero = [
        (label, size)
        for label, size in zip(labels_raw, sizes_raw)
        if size > 0
    ]
    if not nonzero:
        return ""

    labels, sizes = zip(*nonzero)
    colors = [_RISK_COLORS[label] for label in labels]
    total = summary["total_genes"]

    fig, ax = plt.subplots(figsize=(6, 5))
    wedges, _, autotexts = ax.pie(
        sizes,
        labels=None,
        autopct=lambda p: f"{p:.1f}%\n({int(round(p * total / 100))})",
        colors=colors,
        startangle=90,
        pctdistance=0.75,
        wedgeprops={"width": 0.4},
    )
    for t in autotexts:
        t.set_fontsize(9)

    ok_pct = round(summary["ok_count"] / total * 100, 1) if total > 0 else 0
    ax.text(0, 0, f"{ok_pct}%\nOK",
            ha="center", va="center", fontsize=18, fontweight="bold", color="#333")

    legend_labels = [f"{label} ({size})" for label, size in zip(labels, sizes)]
    ax.legend(wedges, legend_labels, loc="center left",
              bbox_to_anchor=(1.0, 0.5), fontsize=9)
    ax.set_title("Gene Risk Classification")

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _make_dual_coverage_chart(
    risk_genes_df: pl.DataFrame,
    max_genes: int = 30,
) -> str:
    """
    Generate ClinVar vs MANE dual bar chart for risk genes.

    Genes are sorted by MANE CDS Coverage descending (highest on the left).

    Args:
        risk_genes_df: Result of get_risk_genes().
        max_genes: Maximum number of genes to display.

    Returns:
        Base64-encoded PNG string.
    """
    if risk_genes_df.is_empty():
        return ""

    sort_col = "mane_bp_pct" if "mane_bp_pct" in risk_genes_df.columns else "mane_cds_pct"
    df = risk_genes_df.sort(sort_col, descending=True).head(max_genes)
    genes = df["gene"].to_list()
    cv_pcts = df["cv_pct"].to_list()

    has_bp = "mane_bp_pct" in df.columns
    mane_pcts = df["mane_bp_pct"].to_list() if has_bp else df["mane_cds_pct"].to_list()

    fig, ax = plt.subplots(figsize=(max(14, len(genes) * 0.3), 6))
    x = range(len(genes))
    width = 0.35

    ax.bar([i - width / 2 for i in x], cv_pcts, width,
           label="ClinVar Variant Coverage", color="#0056b3", alpha=0.85)
    ax.bar([i + width / 2 for i in x], mane_pcts, width,
           label="MANE CDS Coverage (bp)", color="#28a745", alpha=0.85)

    ax.set_xticks(list(x))
    ax.set_xticklabels(genes, rotation=90, ha="center", fontsize=7)
    ax.set_ylabel("Coverage (%)")
    ax.set_title("Risk Genes: ClinVar Variant vs MANE CDS Coverage")
    ax.set_ylim(0, 110)
    ax.axhline(y=100, color="#999", linestyle="--", linewidth=0.5)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _make_chromosome_comparison_chart(merged_df: pl.DataFrame) -> str:
    """
    Compare ClinVar/MANE coverage by chromosome with grouped bars.

    Args:
        merged_df: Result of merge_gene_stats().

    Returns:
        Base64-encoded PNG string.
    """
    if merged_df.is_empty():
        return ""

    chrom_order = [str(i) for i in range(1, 23)] + ["X", "Y", "MT"]
    chr_chrom_order = [f"chr{c}" for c in chrom_order]
    order_map = {c: i for i, c in enumerate(chrom_order + chr_chrom_order)}

    cv_has_data = "cv_total" in merged_df.columns
    mane_has_data = "mane_total_cds" in merged_df.columns

    if not cv_has_data and not mane_has_data:
        return ""

    chrom_stats_list: list[dict[str, Any]] = []
    unique_genes = merged_df

    for gene_row in unique_genes.iter_rows(named=True):
        gene = gene_row["gene"]
        chrom = _infer_chrom_from_gene(gene)
        if chrom is None:
            continue
        chrom_stats_list.append({
            "chrom": chrom,
            "cv_total": gene_row.get("cv_total", 0),
            "cv_covered": gene_row.get("cv_covered", 0),
            "mane_total_cds": gene_row.get("mane_total_cds", 0),
            "mane_covered_cds": gene_row.get("mane_covered_cds", 0),
        })

    if not chrom_stats_list:
        return ""

    chrom_df = pl.DataFrame(chrom_stats_list)
    chrom_agg = (
        chrom_df
        .group_by("chrom")
        .agg(
            pl.col("cv_total").sum(),
            pl.col("cv_covered").sum(),
            pl.col("mane_total_cds").sum(),
            pl.col("mane_covered_cds").sum(),
        )
        .with_columns(
            (pl.col("cv_covered") / pl.col("cv_total") * 100).round(1).fill_nan(0).alias("cv_pct"),
            (pl.col("mane_covered_cds") / pl.col("mane_total_cds") * 100).round(1).fill_nan(0).alias("mane_pct"),
            pl.col("chrom").replace_strict(order_map, default=99).alias("_sort"),
        )
        .sort("_sort")
        .drop("_sort")
    )

    chroms = chrom_agg["chrom"].to_list()
    cv_p = chrom_agg["cv_pct"].to_list()
    mn_p = chrom_agg["mane_pct"].to_list()

    fig, ax = plt.subplots(figsize=(14, 5))
    x = range(len(chroms))
    w = 0.35
    ax.bar([i - w / 2 for i in x], cv_p, w, label="ClinVar Coverage", color="#0056b3", alpha=0.85)
    ax.bar([i + w / 2 for i in x], mn_p, w, label="MANE CDS Coverage", color="#28a745", alpha=0.85)

    ax.set_xticks(list(x))
    ax.set_xticklabels(chroms, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Coverage (%)")
    ax.set_title("Chromosome-level Coverage Comparison")
    ax.set_ylim(0, 110)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _infer_chrom_from_gene(gene: str) -> str | None:
    """Placeholder — chromosome is not directly in the merged gene table.

    Returns None. The chromosome comparison chart is generated from raw data
    in integrated_main instead.
    """
    return None


def _normalize_chrom_name(chrom: str) -> str:
    """Normalize chromosome name to bare form (1, 2, ..., X, Y, MT).

    Strips 'chr' prefix and unifies M/chrM/chrMT to MT.
    """
    c = chrom.removeprefix("chr")
    if c == "M":
        c = "MT"
    return c


def make_chromosome_chart_from_raw(
    clinvar_result_df: pl.DataFrame,
    representative_cds_df: pl.DataFrame,
) -> str:
    """
    Generate chromosome-level coverage comparison chart from ClinVar and MANE raw data.

    Chromosome names are normalized (strip 'chr' prefix, unify M→MT)
    so ClinVar and MANE data can be properly joined regardless of naming convention.

    Args:
        clinvar_result_df: ClinVar DataFrame after BED intersection (CHROM, covered).
        representative_cds_df: MANE representative CDS DataFrame (seqname, covered).

    Returns:
        Base64-encoded PNG string.
    """
    chrom_order = [str(i) for i in range(1, 23)] + ["X", "Y", "MT"]
    order_map = {c: i for i, c in enumerate(chrom_order)}

    cv_chrom = pl.DataFrame(schema={"chrom": pl.Utf8, "cv_pct": pl.Float64})
    if not clinvar_result_df.is_empty() and "CHROM" in clinvar_result_df.columns:
        cv_chrom = (
            clinvar_result_df
            .with_columns(
                pl.col("CHROM").map_elements(_normalize_chrom_name, return_dtype=pl.Utf8).alias("_chrom_norm"),
            )
            .group_by("_chrom_norm")
            .agg(
                pl.len().alias("total"),
                pl.col("covered").sum().alias("covered"),
            )
            .with_columns(
                (pl.col("covered") / pl.col("total") * 100).round(1).alias("cv_pct"),
            )
            .rename({"_chrom_norm": "chrom"})
            .select(["chrom", "cv_pct"])
        )

    chrom_col = "seqname" if "seqname" in representative_cds_df.columns else "chrom"
    mn_chrom = pl.DataFrame(schema={"chrom": pl.Utf8, "mane_pct": pl.Float64})
    if not representative_cds_df.is_empty() and chrom_col in representative_cds_df.columns:
        mn_chrom = (
            representative_cds_df
            .with_columns(
                pl.col(chrom_col).map_elements(_normalize_chrom_name, return_dtype=pl.Utf8).alias("_chrom_norm"),
            )
            .group_by("_chrom_norm")
            .agg(
                pl.len().alias("total"),
                pl.col("covered").sum().alias("covered"),
            )
            .with_columns(
                (pl.col("covered") / pl.col("total") * 100).round(1).alias("mane_pct"),
            )
            .rename({"_chrom_norm": "chrom"})
            .select(["chrom", "mane_pct"])
        )

    all_chroms = pl.concat([
        cv_chrom.select("chrom"),
        mn_chrom.select("chrom"),
    ]).unique()

    combined = (
        all_chroms
        .join(cv_chrom, on="chrom", how="left")
        .join(mn_chrom, on="chrom", how="left")
        .with_columns(
            pl.col("cv_pct").fill_null(0.0),
            pl.col("mane_pct").fill_null(0.0),
            pl.col("chrom").replace_strict(order_map, default=99).alias("_sort"),
        )
        .sort("_sort")
        .drop("_sort")
    )

    if combined.is_empty():
        return ""

    chroms = combined["chrom"].to_list()
    cv_p = combined["cv_pct"].to_list()
    mn_p = combined["mane_pct"].to_list()

    fig, ax = plt.subplots(figsize=(14, 5))
    x = range(len(chroms))
    w = 0.35
    ax.bar([i - w / 2 for i in x], cv_p, w,
           label="ClinVar Variant Coverage", color="#0056b3", alpha=0.85)
    ax.bar([i + w / 2 for i in x], mn_p, w,
           label="MANE CDS Coverage", color="#28a745", alpha=0.85)

    ax.set_xticks(list(x))
    ax.set_xticklabels(chroms, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Coverage (%)")
    ax.set_title("Chromosome-level Coverage: ClinVar Variants vs MANE CDS")
    ax.set_ylim(0, 110)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def render_integrated_html_report(
    summary: dict[str, Any],
    merged_df: pl.DataFrame,
    risk_genes_df: pl.DataFrame,
    chrom_chart_base64: str,
    bed_filename: str,
    genome_build: str,
    output_path: str | Path,
    padding_summary: dict[str, Any] | None = None,
    padding_interp: dict[str, str] | None = None,
    padding_chart_base64: str = "",
    reason_summary_df: pl.DataFrame | None = None,
    reason_chart_base64: str = "",
    excluded_gene_count: int = 0,
    metadata: dict[str, Any] | None = None,
) -> None:
    """
    Render integrated report HTML and save to file.

    Args:
        summary: Result of compute_integrated_summary().
        merged_df: Result of merge_gene_stats().
        risk_genes_df: Result of get_risk_genes().
        chrom_chart_base64: Chromosome comparison chart.
        bed_filename: BED file name.
        genome_build: Genome build string.
        output_path: HTML output path.
        padding_summary: Result of summarize_padding() (omit section if None).
        padding_interp: Result of interpret_padding() (omit section if None).
        padding_chart_base64: Padding histogram base64 PNG.
        reason_summary_df: Uncovered reason distribution (optional).
        reason_chart_base64: Reason pie chart PNG base64 (optional).
        excluded_gene_count: Number of non-MANE genes excluded from analysis.
        metadata: Reproducibility metadata for the MANE annotation and metric.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    env = Environment(loader=FileSystemLoader(str(_TEMPLATE_DIR)))
    template = env.get_template("integrated_report.html")

    display_cols = [c for c in [
        "gene", "risk_class", "transcript_id", "top_tag",
        "cv_total", "cv_covered", "cv_uncovered", "cv_pct",
        "mane_total_cds", "mane_covered_cds", "mane_cds_pct",
        "mane_total_bp", "mane_covered_bp", "mane_bp_pct",
    ] if c in merged_df.columns]

    risk_display_cols = [c for c in display_cols if c in risk_genes_df.columns]

    html = template.render(
        date=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        bed_filename=bed_filename,
        genome_build=genome_build.upper(),
        total_genes=f"{summary['total_genes']:,}",
        high_risk=summary["high_risk"],
        variant_gap=summary["variant_gap"],
        cds_gap=summary["cds_gap"],
        ok_count=f"{summary['ok_count']:,}",
        no_data=summary["no_data"],
        cv_total_variants=f"{summary['cv_total_variants']:,}",
        cv_covered_variants=f"{summary['cv_covered_variants']:,}",
        cv_mane_pct=f"{summary['cv_mane_pct']:.2f}",
        cv_broad_total=f"{summary.get('cv_broad_total', summary['cv_total_variants']):,}",
        cv_broad_covered=f"{summary.get('cv_broad_covered', summary['cv_covered_variants']):,}",
        cv_broad_pct=f"{summary.get('cv_broad_pct', summary['cv_mane_pct']):.2f}",
        cv_strict_total=f"{summary.get('cv_strict_total', 0):,}",
        cv_strict_covered=f"{summary.get('cv_strict_covered', 0):,}",
        cv_strict_pct=f"{summary.get('cv_strict_pct', 0.0):.2f}",
        mane_total_cds=f"{summary['mane_total_cds']:,}",
        mane_covered_cds=f"{summary['mane_covered_cds']:,}",
        mane_cds_pct=f"{summary['mane_cds_pct']:.2f}",
        mane_avg_bp_pct=f"{summary['mane_avg_bp_pct']:.2f}",
        mane_total_genes=f"{summary.get('mane_total_genes', summary.get('genes_with_mane', 0)):,}",
        mane_genes_any_cds_covered=f"{summary.get('mane_genes_any_cds_covered', 0):,}",
        mane_genes_all_cds_complete=f"{summary.get('mane_genes_all_cds_complete', 0):,}",
        mane_transcripts_all_cds_complete=f"{summary.get('mane_transcripts_all_cds_complete', 0):,}",
        mane_partially_covered_genes=f"{summary.get('mane_partially_covered_genes', 0):,}",
        mane_completely_uncovered_genes=f"{summary.get('mane_completely_uncovered_genes', 0):,}",
        genes_with_clinvar=f"{summary['genes_with_clinvar']:,}",
        genes_with_mane=f"{summary['genes_with_mane']:,}",
        risk_donut_base64=_make_risk_donut(summary),
        dual_coverage_base64=_make_dual_coverage_chart(risk_genes_df),
        chrom_chart_base64=chrom_chart_base64,
        risk_table_html=_df_to_html_table(
            risk_genes_df.select(risk_display_cols) if not risk_genes_df.is_empty() else pl.DataFrame()
        ),
        gene_table_html=_df_to_html_table(merged_df.select(display_cols)),
        padding_summary=padding_summary or {},
        padding_interp=padding_interp or {},
        padding_chart_base64=padding_chart_base64,
        reason_chart_base64=reason_chart_base64,
        reason_table_html=_df_to_html_table(reason_summary_df) if reason_summary_df is not None and not reason_summary_df.is_empty() else "",
        excluded_gene_count=excluded_gene_count,
        metadata=metadata or {},
    )

    output_path.write_text(html, encoding="utf-8")


def export_integrated_tsv(
    merged_df: pl.DataFrame,
    output_path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """
    Export integrated per-gene statistics to TSV.

    Args:
        merged_df: Result of merge_gene_stats().
        output_path: TSV output path.
        metadata: Optional reproducibility metadata added as prefixed columns.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if metadata:
        merged_df = merged_df.with_columns([
            pl.lit(str(value)).alias(f"metadata_{key}")
            for key, value in metadata.items()
            if not isinstance(value, (dict, list))
        ])
    merged_df.write_csv(output_path, separator="\t")
