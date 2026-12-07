"""
Output coverage statistics to HTML report and TSV file.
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


def _make_chromosome_chart(chrom_df: pl.DataFrame) -> str:
    """
    Return chromosome-level coverage bar chart as base64 PNG.

    Args:
        chrom_df: DataFrame with CHROM, coverage_pct columns.

    Returns:
        Base64-encoded PNG string.
    """
    if chrom_df.is_empty():
        return ""

    chroms = chrom_df["CHROM"].to_list()
    pcts = chrom_df["coverage_pct"].to_list()

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(range(len(chroms)), pcts, color="#0056b3", edgecolor="white")
    ax.set_xticks(range(len(chroms)))
    ax.set_xticklabels(chroms, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Coverage (%)")
    ax.set_title("Chromosome-level Coverage of Clear Pathogenic Variants")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)

    for bar, pct in zip(bars, pcts):
        if pct > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1,
                f"{pct:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _make_variant_type_chart(vt_df: pl.DataFrame) -> str:
    """Return variant-type coverage horizontal bar chart as base64 PNG."""
    if vt_df.is_empty():
        return ""

    labels_col = "VARIANT_TYPE" if "VARIANT_TYPE" in vt_df.columns else "CLNVC"
    labels = vt_df[labels_col].to_list()
    covered = vt_df["covered"].to_list()
    uncovered = vt_df["uncovered"].to_list()

    fig, ax = plt.subplots(figsize=(10, max(3, len(labels) * 0.5)))
    y_pos = range(len(labels))
    ax.barh(y_pos, covered, color="#28a745", label="Covered")
    ax.barh(y_pos, uncovered, left=covered, color="#dc3545", label="Uncovered")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Number of Variants")
    ax.set_title("Coverage by Variant Type")
    ax.legend(loc="upper right")
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def render_html_report(
    summary: dict[str, Any],
    gene_df: pl.DataFrame,
    chrom_df: pl.DataFrame,
    variant_type_df: pl.DataFrame,
    clnrevstat_df: pl.DataFrame,
    bed_filename: str,
    output_path: str | Path,
    reason_summary_df: pl.DataFrame | None = None,
    reason_chart_base64: str = "",
    metadata: dict | None = None,
) -> None:
    """
    Render HTML report and save to file.

    Args:
        summary: Result of compute_coverage_summary().
        gene_df: Result of compute_gene_coverage().
        chrom_df: Result of compute_chromosome_coverage().
        variant_type_df: Result of compute_variant_type_coverage().
        clnrevstat_df: Result of compute_clnrevstat_coverage().
        bed_filename: User BED file name.
        output_path: HTML output path.
        reason_summary_df: Uncovered reason distribution (optional).
        reason_chart_base64: Reason pie chart PNG base64 (optional).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    env = Environment(loader=FileSystemLoader(str(_TEMPLATE_DIR)))
    template = env.get_template("report.html")

    top_uncovered_genes = (
        gene_df.filter(pl.col("uncovered") > 0)
        .sort("uncovered", descending=True)
        .head(20)
    )

    reason_table_html = ""
    if reason_summary_df is not None and not reason_summary_df.is_empty():
        reason_table_html = _df_to_html_table(reason_summary_df)

    html = template.render(
        date=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        bed_filename=bed_filename,
        total_variants=f"{summary['total']:,}",
        covered_count=f"{summary['covered']:,}",
        uncovered_count=f"{summary['uncovered']:,}",
        coverage_pct=f"{summary['coverage_pct']:.2f}",
        broad_total=f"{summary.get('broad_total', summary['total']):,}",
        broad_covered=f"{summary.get('broad_covered', summary['covered']):,}",
        broad_pct=f"{summary.get('broad_pct', summary['coverage_pct']):.2f}",
        strict_total=f"{summary.get('strict_total', 0):,}",
        strict_covered=f"{summary.get('strict_covered', 0):,}",
        strict_pct=f"{summary.get('strict_pct', 0.0):.2f}",
        gene_table_html=_df_to_html_table(gene_df),
        top_uncovered_table_html=_df_to_html_table(top_uncovered_genes),
        chrom_chart_base64=_make_chromosome_chart(chrom_df),
        variant_type_chart_base64=_make_variant_type_chart(variant_type_df),
        clnrevstat_table_html=_df_to_html_table(clnrevstat_df),
        reason_chart_base64=reason_chart_base64,
        reason_table_html=reason_table_html,
        metadata=metadata or {},
    )

    output_path.write_text(html, encoding="utf-8")


def export_tsv(
    df: pl.DataFrame, output_path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """
    Export per-variant detailed data to TSV.

    Args:
        df: DataFrame with covered column.
        output_path: TSV output path.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    export_cols = [
        c for c in ["CHROM", "POS", "VCF_ID", "VARIATION_ID", "ALLELE_ID",
                     "REF", "ALT", "VARIANT_TYPE", "VARIANT_LENGTH", "GENE", "CLNSIG",
                     "CLNREVSTAT", "CLNVC", "MC", "raw_included", "normalized_included",
                     "inclusion_state", "covered", "coverage_policy",
                     "uncov_reason", "uncov_detail"]
        if c in df.columns
    ]
    export_df = df.select(export_cols)
    if metadata:
        export_df = export_df.with_columns([
            pl.lit(str(value)).alias(f"metadata_{key}")
            for key, value in metadata.items()
            if not isinstance(value, (dict, list))
        ])
    export_df.write_csv(output_path, separator="\t")
