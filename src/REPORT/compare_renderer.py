"""
Multi-panel comparison report renderer.

Generates Venn diagrams, comparison charts, ranking tables,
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
import matplotlib.patches as mpatches
import polars as pl
from jinja2 import Environment, FileSystemLoader

_TEMPLATE_DIR = Path(__file__).resolve().parent / "template"

_PANEL_COLORS = ["#1a73e8", "#dc3545", "#28a745"]
_PANEL_COLORS_ALPHA = [
    (0.10, 0.45, 0.91, 0.30),
    (0.86, 0.21, 0.27, 0.30),
    (0.16, 0.65, 0.27, 0.30),
]


def _fig_to_base64(fig: plt.Figure) -> str:
    """Render matplotlib figure to base64 PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _df_to_html_table(df: pl.DataFrame) -> str:
    """Convert polars DataFrame to HTML <table> string.

    Null float values are rendered as 'N/A' with dimmed styling.
    """
    if df.is_empty():
        return "<p>No data</p>"

    header = "".join(f"<th>{col}</th>" for col in df.columns)
    rows_html = ""
    for row in df.iter_rows():
        cells = ""
        for val in row:
            if val is None:
                cells += '<td style="color:#adb5bd;font-style:italic">N/A</td>'
            else:
                cells += f"<td>{val}</td>"
        rows_html += f"<tr>{cells}</tr>\n"

    return f"<table><thead><tr>{header}</tr></thead><tbody>{rows_html}</tbody></table>"


def _truncate_label(name: str, max_len: int = 15) -> str:
    """Truncate label text exceeding max_len with '...' suffix."""
    if len(name) <= max_len:
        return name
    return name[:max_len] + "..."


def make_venn_chart(
    overlap: dict[str, Any],
    title: str = "Coverage Overlap",
) -> str:
    """
    Generate a Venn diagram using matplotlib circles.

    Supports 2 or 3 panels. Panel names are shown in a legend (top-right)
    instead of on the diagram to avoid text overlap with long names.

    Args:
        overlap: Overlap result from compute_variant_overlap_sets or
                 compute_gene_overlap_sets.
        title: Chart title.

    Returns:
        base64 encoded PNG string.
    """
    names = overlap["panel_names"]
    n = len(names)

    if all(s == 0 for s in overlap["sizes"]):
        return ""

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_xlim(-3, 3)
    ax.set_ylim(-2.5, 3)
    ax.set_aspect("equal")
    ax.axis("off")

    circles: list[plt.Circle] = []

    if n == 2:
        centers = [(-0.6, 0), (0.6, 0)]
        radius = 1.5
        for i, (cx, cy) in enumerate(centers):
            circle = plt.Circle(
                (cx, cy), radius,
                color=_PANEL_COLORS[i], alpha=0.25,
                linewidth=2, edgecolor=_PANEL_COLORS[i],
            )
            ax.add_patch(circle)
            circles.append(circle)

        a_only = overlap.get("a_only", 0)
        b_only = overlap.get("b_only", 0)
        ab = overlap.get("ab", 0)

        ax.text(-1.2, 0, f"{a_only}", ha="center", va="center",
                fontsize=16, fontweight="bold", color=_PANEL_COLORS[0])
        ax.text(1.2, 0, f"{b_only}", ha="center", va="center",
                fontsize=16, fontweight="bold", color=_PANEL_COLORS[1])
        ax.text(0, 0, f"{ab}", ha="center", va="center",
                fontsize=16, fontweight="bold", color="#333")

    elif n == 3:
        centers = [(-0.5, 0.5), (0.5, 0.5), (0, -0.4)]
        radius = 1.3

        for i, (cx, cy) in enumerate(centers):
            circle = plt.Circle(
                (cx, cy), radius,
                color=_PANEL_COLORS[i], alpha=0.20,
                linewidth=2, edgecolor=_PANEL_COLORS[i],
            )
            ax.add_patch(circle)
            circles.append(circle)

        a_only = overlap.get("a_only", 0)
        b_only = overlap.get("b_only", 0)
        c_only = overlap.get("c_only", 0)
        ab_only = overlap.get("ab_only", 0)
        ac_only = overlap.get("ac_only", 0)
        bc_only = overlap.get("bc_only", 0)
        abc = overlap.get("abc", 0)

        ax.text(-1.2, 1.2, f"{a_only}", ha="center", va="center",
                fontsize=14, fontweight="bold", color=_PANEL_COLORS[0])
        ax.text(1.2, 1.2, f"{b_only}", ha="center", va="center",
                fontsize=14, fontweight="bold", color=_PANEL_COLORS[1])
        ax.text(0, -1.2, f"{c_only}", ha="center", va="center",
                fontsize=14, fontweight="bold", color=_PANEL_COLORS[2])
        ax.text(0, 1.0, f"{ab_only}", ha="center", va="center",
                fontsize=13, fontweight="bold", color="#444")
        ax.text(-0.7, -0.2, f"{ac_only}", ha="center", va="center",
                fontsize=13, fontweight="bold", color="#444")
        ax.text(0.7, -0.2, f"{bc_only}", ha="center", va="center",
                fontsize=13, fontweight="bold", color="#444")
        ax.text(0, 0.3, f"{abc}", ha="center", va="center",
                fontsize=15, fontweight="bold", color="#000")

    legend_handles = [
        mpatches.Patch(color=_PANEL_COLORS[i], alpha=0.5, label=_truncate_label(names[i]))
        for i in range(n)
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=10,
              framealpha=0.9, edgecolor="#ccc")

    total = overlap.get("total", 0)
    ax.set_title(f"{title} (Total: {total:,})", fontsize=13, pad=15)

    return _fig_to_base64(fig)


def make_summary_comparison_chart(
    panel_names: list[str],
    panel_summaries: list[dict[str, Any]],
) -> str:
    """
    Generate grouped bar chart comparing key metrics across panels.

    Metrics: ClinVar variant coverage %, MANE CDS coverage %, MANE bp coverage %.

    Args:
        panel_names: Panel labels.
        panel_summaries: Per-panel summary dicts.

    Returns:
        base64 encoded PNG string.
    """
    metrics = ["ClinVar All\nCoverage (%)", "MANE CDS\nCoverage (%)", "MANE bp\nCoverage (%)"]
    metric_keys = ["cv_all_pct", "mane_cds_pct", "mane_avg_bp_pct"]

    n_panels = len(panel_names)
    n_metrics = len(metrics)

    fig, ax = plt.subplots(figsize=(10, 5))
    bar_width = 0.8 / n_panels
    x_base = list(range(n_metrics))

    for i, (name, summary) in enumerate(zip(panel_names, panel_summaries)):
        offset = (i - (n_panels - 1) / 2) * bar_width
        values = [summary.get(k, 0.0) for k in metric_keys]
        positions = [x + offset for x in x_base]
        bars = ax.bar(
            positions, values, bar_width * 0.9,
            label=name, color=_PANEL_COLORS[i], alpha=0.85,
        )
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{val:.1f}",
                ha="center", va="bottom", fontsize=8, fontweight="bold",
            )

    ax.set_xticks(x_base)
    ax.set_xticklabels(metrics, fontsize=10)
    ax.set_ylabel("Coverage (%)")
    ax.set_title("Panel Coverage Comparison")
    ax.set_ylim(0, 110)
    ax.axhline(y=100, color="#999", linestyle="--", linewidth=0.5)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    return _fig_to_base64(fig)


def make_risk_comparison_chart(
    panel_names: list[str],
    panel_summaries: list[dict[str, Any]],
) -> str:
    """
    Generate stacked bar chart comparing risk classification distribution.

    Args:
        panel_names: Panel labels.
        panel_summaries: Per-panel summary dicts.

    Returns:
        base64 encoded PNG string.
    """
    risk_keys = ["ok_count", "cds_gap", "variant_gap", "high_risk", "no_data"]
    risk_labels = ["OK", "CDS Gap", "Variant Gap", "High Risk", "No Data"]
    risk_colors = ["#28a745", "#ffc107", "#fd7e14", "#dc3545", "#adb5bd"]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = list(range(len(panel_names)))
    bar_width = 0.5

    bottoms = [0.0] * len(panel_names)

    for key, label, color in zip(risk_keys, risk_labels, risk_colors):
        values = [s.get(key, 0) for s in panel_summaries]
        ax.bar(x, values, bar_width, bottom=bottoms, label=label, color=color, alpha=0.85)
        for i, (b, v) in enumerate(zip(bottoms, values)):
            if v > 0:
                ax.text(i, b + v / 2, str(v), ha="center", va="center", fontsize=8, color="white", fontweight="bold")
        bottoms = [b + v for b, v in zip(bottoms, values)]

    ax.set_xticks(x)
    ax.set_xticklabels(panel_names, fontsize=11, fontweight="bold")
    ax.set_ylabel("Number of Genes")
    ax.set_title("Gene Risk Classification by Panel")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    return _fig_to_base64(fig)


def render_compare_html_report(
    panel_names: list[str],
    bed_paths: list[Path],
    panel_summaries: list[dict[str, Any]],
    ranking_df: pl.DataFrame,
    cv_overlap: dict[str, Any],
    gene_overlap: dict[str, Any],
    unique_missing: dict[str, dict[str, Any]],
    gene_comparison_df: pl.DataFrame,
    genome_build: str,
    output_path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """
    Render multi-panel comparison HTML report.

    Args:
        panel_names: Panel labels.
        bed_paths: BED file paths.
        panel_summaries: Per-panel summary dicts.
        ranking_df: Panel ranking DataFrame.
        cv_overlap: ClinVar variant overlap data.
        gene_overlap: Gene coverage overlap data.
        unique_missing: Per-panel unique missing data.
        gene_comparison_df: Gene-level comparison DataFrame.
        genome_build: Genome build string.
        output_path: Output HTML file path.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    env = Environment(loader=FileSystemLoader(str(_TEMPLATE_DIR)))
    template = env.get_template("compare_report.html")

    summary_chart = make_summary_comparison_chart(panel_names, panel_summaries)
    risk_chart = make_risk_comparison_chart(panel_names, panel_summaries)
    cv_venn = make_venn_chart(cv_overlap, "ClinVar Covered Variant Overlap")
    gene_venn = make_venn_chart(gene_overlap, "Fully Covered Gene Overlap")

    summary_rows = []
    metric_labels = [
        ("total_genes", "Total Genes"),
        ("ok_count", "OK"),
        ("high_risk", "High Risk"),
        ("variant_gap", "Variant Gap"),
        ("cds_gap", "CDS Gap"),
        ("cv_total_variants", "ClinVar Total Pathogenic Variants"),
        ("cv_covered_variants", "ClinVar Covered"),
        ("cv_all_pct", "ClinVar All Coverage (%)"),
        ("cv_strict_pct", "ClinVar Strict Coverage (% excl. single-submitter)"),
        ("cv_ss_count", "ClinVar Single-Submitter Variants"),
        ("cv_mane_pct", "ClinVar MANE Coverage (%)"),
        ("mane_total_cds", "MANE Total CDS"),
        ("mane_covered_cds", "MANE Covered CDS"),
        ("mane_cds_pct", "MANE CDS Coverage (%)"),
        ("mane_avg_bp_pct", "MANE Avg bp Coverage (%)"),
    ]

    for key, label in metric_labels:
        row_data = {"metric": label}
        for i, name in enumerate(panel_names):
            val = panel_summaries[i].get(key, 0)
            if isinstance(val, float):
                row_data[name] = f"{val:.2f}"
            else:
                row_data[name] = f"{val:,}"
        summary_rows.append(row_data)

    unique_missing_rows = []
    for name in panel_names:
        um = unique_missing.get(name, {})
        unique_missing_rows.append({
            "panel": name,
            "unique_missing_variants": um.get("unique_missing_variant_count", 0),
            "unique_missing_genes": um.get("unique_missing_gene_count", 0),
            "gene_list": ", ".join(um.get("unique_missing_genes", [])[:20]),
        })

    html = template.render(
        date=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        genome_build=genome_build.upper(),
        panel_names=panel_names,
        bed_filenames=[p.name for p in bed_paths],
        panel_count=len(panel_names),
        summary_rows=summary_rows,
        ranking_table_html=_df_to_html_table(ranking_df),
        summary_chart_base64=summary_chart,
        risk_chart_base64=risk_chart,
        cv_venn_base64=cv_venn,
        gene_venn_base64=gene_venn,
        unique_missing_rows=unique_missing_rows,
        gene_table_html=_df_to_html_table(gene_comparison_df),
        metadata=metadata or {},
    )

    output_path.write_text(html, encoding="utf-8")


def export_compare_tsv(
    gene_comparison_df: pl.DataFrame,
    output_path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """
    Export gene-level comparison table as TSV.

    Args:
        gene_comparison_df: Gene comparison DataFrame.
        output_path: TSV output file path.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_df = gene_comparison_df
    if metadata:
        export_df = export_df.with_columns([
            pl.lit(str(value)).alias(f"metadata_{key}")
            for key, value in metadata.items()
            if not isinstance(value, (dict, list))
        ])
    export_df.write_csv(output_path, separator="\t")
