"""
ACMG Secondary Findings (SF) coverage report renderer.

Generates HTML report and TSV export for ACMG SF gene analysis.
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


def _make_sf_coverage_chart(merged_df: pl.DataFrame) -> str:
    """
    Return ACMG SF per-gene dual coverage (ClinVar + MANE) bar chart as base64 PNG.

    Args:
        merged_df: Result of merge_sf_gene_stats().

    Returns:
        Base64-encoded PNG string.
    """
    if merged_df.is_empty():
        return ""

    sorted_df = merged_df.sort("gene")
    genes = sorted_df["gene"].to_list()
    cv_pcts = sorted_df["cv_coverage_pct"].to_list()

    has_bp = "mane_bp_pct" in sorted_df.columns
    mane_pcts = sorted_df["mane_bp_pct"].to_list() if has_bp else sorted_df["mane_cds_pct"].to_list()

    fig, ax = plt.subplots(figsize=(max(14, len(genes) * 0.25), 6))
    x = range(len(genes))
    width = 0.35

    ax.bar([i - width / 2 for i in x], cv_pcts, width,
           label="ClinVar Variant Coverage", color="#0056b3", alpha=0.85)
    ax.bar([i + width / 2 for i in x], mane_pcts, width,
           label="MANE CDS Coverage (bp)", color="#28a745", alpha=0.85)

    ax.set_xticks(list(x))
    ax.set_xticklabels(genes, rotation=90, ha="center", fontsize=7)
    ax.set_ylabel("Coverage (%)")
    ax.set_title("ACMG SF Gene Coverage: ClinVar Variants vs MANE CDS")
    ax.set_ylim(0, 110)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _make_sf_score_donut(summary: dict[str, Any]) -> str:
    """
    Visualize ACMG SF coverage score as donut chart and return base64 PNG.

    Args:
        summary: Result of compute_sf_summary().

    Returns:
        Base64-encoded PNG string.
    """
    fully = summary["fully_covered"]
    partial = summary["partially_covered"]
    not_cov = summary["not_covered"]
    total = summary["total_sf_genes"]

    if total == 0:
        return ""

    labels = ["Fully Covered", "Partially Covered", "Not Covered"]
    sizes = [fully, partial, not_cov]
    colors = ["#28a745", "#ffc107", "#dc3545"]

    nonzero = [
        (label, size, color)
        for label, size, color in zip(labels, sizes, colors)
        if size > 0
    ]
    if not nonzero:
        return ""

    labels, sizes, colors = zip(*nonzero)

    fig, ax = plt.subplots(figsize=(6, 5))
    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=None,
        autopct=lambda p: f"{p:.1f}%\n({int(round(p * total / 100))})",
        colors=colors,
        startangle=90,
        pctdistance=0.75,
        wedgeprops={"width": 0.4},
    )
    for text in autotexts:
        text.set_fontsize(9)

    ax.text(0, 0, f"{summary['sf_score']:.0f}%",
            ha="center", va="center", fontsize=22, fontweight="bold",
            color="#333")

    legend_labels = [f"{label} ({size})" for label, size in zip(labels, sizes)]
    ax.legend(wedges, legend_labels, loc="center left",
              bbox_to_anchor=(1.0, 0.5), fontsize=9)
    ax.set_title("ACMG SF Gene Coverage Score")

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def render_acmg_html_report(
    summary: dict[str, Any],
    merged_df: pl.DataFrame,
    sf_version: str,
    bed_filename: str,
    output_path: str | Path,
    reason_summary_df: pl.DataFrame | None = None,
    reason_chart_base64: str = "",
    clinical_plus_summary: dict[str, Any] | None = None,
    clinical_plus_gene_df: pl.DataFrame | None = None,
    clinical_plus_comparison_df: pl.DataFrame | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    """
    Render ACMG SF coverage HTML report and save to file.

    Args:
        summary: Result of compute_sf_summary().
        merged_df: Result of merge_sf_gene_stats().
        sf_version: ACMG SF version string.
        bed_filename: User BED file name.
        output_path: HTML output path.
        reason_summary_df: Uncovered reason distribution for SF genes (optional).
        reason_chart_base64: Reason pie chart PNG base64 (optional).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    env = Environment(loader=FileSystemLoader(str(_TEMPLATE_DIR)))
    template = env.get_template("acmg_report.html")

    cds_cols = [c for c in [
        "gene", "transcript_id", "ncbi_tr", "top_tag",
        "mane_total_cds", "mane_covered_cds", "mane_cds_pct",
        "mane_total_bp", "mane_covered_bp", "mane_bp_pct",
    ] if c in merged_df.columns]

    cv_cols = [c for c in [
        "gene", "cv_total", "cv_covered", "cv_uncovered", "cv_coverage_pct",
    ] if c in merged_df.columns]

    # CDS gap table: genes where any CDS exon is uncovered
    cds_gap_df = merged_df.filter(pl.col("mane_cds_pct") < 100.0).sort("mane_cds_pct")
    cds_gap_display = cds_gap_df.select(cds_cols) if not cds_gap_df.is_empty() else pl.DataFrame()

    # ClinVar gap table: genes with at least one uncovered ClinVar pathogenic variant
    cv_gap_df = merged_df.filter(
        (pl.col("cv_total") > 0) & (pl.col("cv_coverage_pct") < 100.0)
    ).sort("cv_coverage_pct")
    cv_gap_display = cv_gap_df.select(cv_cols) if not cv_gap_df.is_empty() else pl.DataFrame()

    html = template.render(
        date=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        bed_filename=bed_filename,
        sf_version=sf_version,
        total_sf_genes=summary["total_sf_genes"],
        fully_covered=summary["fully_covered"],
        partially_covered=summary["partially_covered"],
        not_covered=summary["not_covered"],
        sf_score=f"{summary['sf_score']:.2f}",
        dual_score=f"{summary.get('dual_score', 0.0):.2f}",
        clinvar_total=f"{summary['clinvar_total']:,}",
        clinvar_covered=f"{summary['clinvar_covered']:,}",
        clinvar_pct=f"{summary['clinvar_pct']:.2f}",
        mane_avg_bp_pct=f"{summary['mane_avg_bp_pct']:.2f}",
        score_chart_base64=_make_sf_score_donut(summary),
        coverage_chart_base64=_make_sf_coverage_chart(merged_df),
        cds_gap_table_html=_df_to_html_table(cds_gap_display),
        cv_gap_table_html=_df_to_html_table(cv_gap_display),
        reason_chart_base64=reason_chart_base64,
        reason_table_html=_df_to_html_table(reason_summary_df) if reason_summary_df is not None and not reason_summary_df.is_empty() else "",
        clinical_plus_summary=clinical_plus_summary,
        clinical_plus_gene_table_html=_df_to_html_table(clinical_plus_gene_df) if clinical_plus_gene_df is not None and not clinical_plus_gene_df.is_empty() else "",
        clinical_plus_comparison_table_html=_df_to_html_table(clinical_plus_comparison_df) if clinical_plus_comparison_df is not None and not clinical_plus_comparison_df.is_empty() else "",
        metadata=metadata or {},
    )

    output_path.write_text(html, encoding="utf-8")


def export_acmg_tsv(
    merged_df: pl.DataFrame,
    output_path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """
    Export ACMG SF per-gene integrated statistics to TSV.

    Args:
        merged_df: Result of merge_sf_gene_stats().
        output_path: TSV output path.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    export_df = merged_df
    for col_name in export_df.columns:
        dtype = export_df[col_name].dtype
        if dtype == pl.List(pl.Utf8) or str(dtype).startswith("List"):
            export_df = export_df.with_columns(
                pl.col(col_name).list.join(", ")
            )
    if metadata:
        export_df = export_df.with_columns([
            pl.lit(str(value)).alias(f"metadata_{key}")
            for key, value in metadata.items()
            if not isinstance(value, (dict, list))
        ])
    export_df.write_csv(output_path, separator="\t")
