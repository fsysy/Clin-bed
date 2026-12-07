"""
Batch benchmarking report renderer.

Generates ranking table, vendor version trend chart, and panel size
vs composite score scatter chart, then renders to Jinja2 HTML.
"""

import base64
import datetime
import io
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from jinja2 import Environment, FileSystemLoader

_TEMPLATE_DIR = Path(__file__).resolve().parent / "template"

_VENDOR_COLORS = {
    "Agilent": "#1a73e8",
    "Roche": "#dc3545",
    "Twist": "#28a745",
    "IDT": "#fd7e14",
    "Illumina": "#6f42c1",
    "MGI": "#20c997",
    "Other": "#adb5bd",
}


def _fig_to_base64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def _version_float(v: str | None) -> float | None:
    """Convert version string to float for axis ordering."""
    if v is None:
        return None
    try:
        return float(v)
    except ValueError:
        return None


def make_trend_chart(results: list[dict[str, Any]]) -> str:
    """
    Vendor series trend lines: X = version (numeric), Y = composite score.

    Only series with ≥2 versioned panels are drawn as lines.
    Unversioned panels are plotted as isolated markers.
    """
    fig, ax = plt.subplots(figsize=(11, 6))

    from collections import defaultdict
    series_groups: dict[tuple[str, str], list[tuple[float, float, str]]] = defaultdict(list)
    unversioned: list[tuple[str, float, str]] = []

    for r in results:
        meta = r["meta"]
        vf = _version_float(meta["version"])
        score = r["composite_score"]
        vendor = meta["vendor"]
        series_key = (vendor, meta["series"])
        label = meta["display"]

        if vf is not None:
            series_groups[series_key].append((vf, score, label))
        else:
            unversioned.append((label, score, vendor))

    plotted_vendors: set[str] = set()

    for (vendor, series), points in series_groups.items():
        points.sort(key=lambda x: x[0])
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        color = _VENDOR_COLORS.get(vendor, "#adb5bd")
        lbl = f"{vendor} {series}" if vendor not in plotted_vendors else None
        plotted_vendors.add(vendor)

        if len(points) >= 2:
            ax.plot(xs, ys, "o-", color=color, linewidth=2, markersize=7,
                    label=lbl, zorder=3)
        else:
            ax.plot(xs, ys, "o", color=color, markersize=9,
                    label=lbl, zorder=3)

        for vf, score, display in points:
            ax.annotate(
                display,
                (vf, score),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=7,
                color=color,
            )

    for display, score, vendor in unversioned:
        color = _VENDOR_COLORS.get(vendor, "#adb5bd")
        ax.plot([], [], "s", color=color, markersize=8,
                label=f"{display} (no version)")

    ax.set_xlabel("Version", fontsize=11)
    ax.set_ylabel("Composite Score", fontsize=11)
    ax.set_title("Panel Version Trend by Vendor Series", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 102)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right", ncol=2, framealpha=0.8)

    fig.tight_layout()
    return _fig_to_base64(fig)


def make_scatter_chart(results: list[dict[str, Any]]) -> str:
    """
    Panel size (total Mb) vs composite score scatter, colored by vendor.
    """
    fig, ax = plt.subplots(figsize=(11, 6))

    vendor_points: dict[str, list[tuple[float, float, str]]] = {}
    for r in results:
        vendor = r["meta"]["vendor"]
        x = r["total_bp"] / 1_000_000
        y = r["composite_score"]
        short = r["name"].replace("_hg38", "").replace("_hg19", "")
        vendor_points.setdefault(vendor, []).append((x, y, short))

    for vendor, pts in vendor_points.items():
        color = _VENDOR_COLORS.get(vendor, "#adb5bd")
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.scatter(xs, ys, color=color, s=70, label=vendor, zorder=3, alpha=0.85)
        for x, y, name in pts:
            ax.annotate(name, (x, y), textcoords="offset points",
                        xytext=(4, 3), fontsize=6.5, color=color)

    ax.set_xlabel("Panel Size (Mb covered)", fontsize=11)
    ax.set_ylabel("Composite Score", fontsize=11)
    ax.set_title("Panel Size vs Coverage Quality", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 102)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=9, loc="lower right", framealpha=0.8)

    fig.tight_layout()
    return _fig_to_base64(fig)


def build_ranking_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build ranking table rows from sorted results."""
    rows = []
    for rank, r in enumerate(results, 1):
        s = r["summary"]
        rows.append({
            "rank": rank,
            "name": r["name"],
            "label": r["label"],
            "vendor": r["meta"]["vendor"],
            "series": r["meta"]["series"],
            "version": r["meta"]["version"] or "—",
            "flags": " ".join(r["meta"]["flags"]) or "—",
            "total_bp_mb": round(r["total_bp"] / 1_000_000, 2),
            "cv_all_pct": s.get("cv_all_pct", 0.0),
            "cv_strict_pct": s.get("cv_strict_pct", 0.0),
            "cv_mane_pct": s.get("cv_mane_pct", 0.0),
            "mane_cds_pct": s.get("mane_cds_pct", 0.0),
            "mane_avg_bp_pct": s.get("mane_avg_bp_pct", 0.0),
            "composite_score": r["composite_score"],
            "high_risk": s.get("high_risk", 0),
            "ok_count": s.get("ok_count", 0),
            "total_genes": s.get("total_genes", 0),
            "probe_level": r.get("probe_detection", {}).get("level", "none"),
            "probe_gap_pct": r.get("probe_detection", {}).get("gap_pct", 0.0),
        })
    return rows


def render_batch_html_report(
    results: list[dict[str, Any]],
    genome_build: str,
    output_path: Path,
) -> None:
    """Render the batch report to an HTML file."""
    trend_b64 = make_trend_chart(results)
    scatter_b64 = make_scatter_chart(results)
    ranking_rows = build_ranking_rows(results)

    vendors = sorted({r["meta"]["vendor"] for r in results})
    vendor_counts = {v: sum(1 for r in results if r["meta"]["vendor"] == v) for v in vendors}

    env = Environment(loader=FileSystemLoader(str(_TEMPLATE_DIR)), autoescape=True)
    tmpl = env.get_template("batch_report.html")

    html = tmpl.render(
        genome_build=genome_build.upper().replace("GRCH", "GRCh"),
        date=datetime.date.today().isoformat(),
        panel_count=len(results),
        ranking_rows=ranking_rows,
        trend_chart_b64=trend_b64,
        scatter_chart_b64=scatter_b64,
        vendors=vendors,
        vendor_counts=vendor_counts,
        vendor_colors=_VENDOR_COLORS,
    )

    output_path.write_text(html, encoding="utf-8")
