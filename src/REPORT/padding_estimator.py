"""
Estimate how much padding the user's BED file has relative to MANE CDS/exon boundaries.

Helps users verify that they uploaded a correct target BED file by showing whether
the BED regions extend beyond transcript feature boundaries and by how much.
"""

import base64
import io
import statistics
from pathlib import Path
from typing import Any

import pybedtools
import polars as pl
from pybedtools import BedTool

from src.CONFIG.loader import CONFIG
from src.REPORT.boundary_extension import estimate_flanking_padding

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _get_min_region_bp() -> int:
    """Load minimum region size (bp) from config.toml [padding_estimation]."""
    cfg = CONFIG.get("padding_estimation", {})
    return cfg.get("min_region_bp", 30)


def compute_padding_estimates(
    mane_cds_df: pl.DataFrame,
    user_bed_path: str | Path,
    min_region_bp: int | None = None,
) -> list[int]:
    """
    Compute per-overlap padding estimates between user BED and MANE CDS regions.

    Only overlapping pairs (overlap >= 1 bp) are included. Regions with no
    intersection are excluded to avoid inflated padding from unrelated features.
    CDS regions smaller than min_region_bp are also excluded.

    Reference rows use GTF 1-based inclusive coordinates and are converted to
    BED 0-based half-open coordinates before measuring overlaps. For each pair:
        estimated_padding = max(0, min(CDS_start - BED_start, BED_end - CDS_end))
    This is the smaller outward extension at the two boundaries. A BED region
    missing either reference boundary contributes zero, never positive padding.

    Args:
        mane_cds_df: Representative CDS DataFrame with seqname, start, end columns
            in GTF 1-based inclusive coordinates.
        user_bed_path: Path to the user's BED file.
        min_region_bp: Minimum CDS region size to include (default from config).

    Returns:
        List of estimated padding values (bp) for each overlapping pair.
    """
    if min_region_bp is None:
        min_region_bp = _get_min_region_bp()

    user_bed_path = Path(user_bed_path)

    required_cols = {"seqname", "start", "end"}
    if not required_cols.issubset(set(mane_cds_df.columns)):
        return []
    if mane_cds_df.is_empty():
        return []

    filtered_df = mane_cds_df.filter(
        (pl.col("end") - pl.col("start") + 1) >= min_region_bp
    )
    if filtered_df.is_empty():
        return []

    cds_records = filtered_df.select(["seqname", "start", "end"]).to_dicts()
    if not cds_records:
        return []

    cds_bed_str = "\n".join(
        f"{r['seqname']}\t{r['start'] - 1}\t{r['end']}" for r in cds_records
    )
    cds_bedtool = BedTool(cds_bed_str, from_string=True)

    user_has_chr = _detect_chr_prefix(user_bed_path)
    cds_has_chr = str(cds_records[0]["seqname"]).startswith("chr")
    user_bedtool = _normalize_user_bed(user_bed_path, cds_has_chr, user_has_chr)

    intersected = cds_bedtool.intersect(user_bedtool, wo=True)

    padding_values: list[int] = []
    for feat in intersected:
        fields = str(feat).strip().split("\t")
        overlap_bp = int(fields[-1])
        if overlap_bp < 1:
            continue

        cds_start = int(fields[1])
        cds_end = int(fields[2])
        bed_start = int(fields[4])
        bed_end = int(fields[5])

        padding_values.append(estimate_flanking_padding(
            cds_start, cds_end, bed_start, bed_end,
        ))

    pybedtools.cleanup()
    return padding_values


def summarize_padding(padding_values: list[int]) -> dict[str, Any]:
    """
    Compute summary statistics for padding estimates.

    Args:
        padding_values: List of padding values (bp).

    Returns:
        Dict with median, mean, std, min_val, max_val, count, q1, q3.
    """
    if not padding_values:
        return {
            "median": 0, "mean": 0.0, "std": 0.0,
            "min_val": 0, "max_val": 0, "count": 0,
            "q1": 0, "q3": 0,
        }

    sorted_vals = sorted(padding_values)
    n = len(sorted_vals)
    q1_idx = n // 4
    q3_idx = (3 * n) // 4

    return {
        "median": int(statistics.median(sorted_vals)),
        "mean": round(statistics.mean(sorted_vals), 1),
        "std": round(statistics.stdev(sorted_vals), 1) if n > 1 else 0.0,
        "min_val": sorted_vals[0],
        "max_val": sorted_vals[-1],
        "count": n,
        "q1": sorted_vals[q1_idx],
        "q3": sorted_vals[q3_idx],
    }


def interpret_padding(summary: dict[str, Any]) -> dict[str, str]:
    """
    Classify the padding level and return a label + color for display.

    Args:
        summary: Result of summarize_padding().

    Returns:
        Dict with 'label' and 'color' keys.
    """
    if summary["count"] == 0:
        return {"label": "No overlapping regions found", "color": "#adb5bd"}

    median = summary["median"]
    std = summary["std"]

    if std > 50:
        return {"label": "Inconsistent padding (check BED file)", "color": "#dc3545"}
    if median == 0 and std < 5:
        return {"label": "Little or no flanking padding", "color": "#28a745"}
    if median < 20 and std < 10:
        return {"label": "Target BED with light padding", "color": "#28a745"}
    if median <= 100 and std < 30:
        return {"label": "Moderate padding (likely probe/capture BED)", "color": "#ffc107"}
    if median > 100:
        return {"label": "Heavy padding (may not be a target BED)", "color": "#fd7e14"}

    return {"label": "Mixed padding profile", "color": "#6c757d"}


_PADDING_ZONES = [
    ("None\n(0 bp)",           0,    0,   "#28a745"),
    ("Light\n(1–20 bp)",       1,   20,   "#17a2b8"),
    ("Moderate\n(21–100 bp)", 21,  100,   "#ffc107"),
    ("Heavy\n(101–500 bp)",  101,  500,   "#fd7e14"),
    ("Extreme\n(>500 bp)",   501, 10**9,  "#dc3545"),
]


def make_padding_histogram(padding_values: list[int]) -> str:
    """
    Generate a two-panel padding distribution chart as base64-encoded PNG.

    Left panel: categorical bar chart by padding zone (None / Light / Moderate / Heavy / Extreme).
    Right panel: 0–200 bp zoomed histogram with IQR band, median/mean lines, and CDF overlay.

    Args:
        padding_values: List of padding values (bp).

    Returns:
        Base64-encoded PNG string; empty string if no data.
    """
    if not padding_values or len(padding_values) < 2:
        return ""

    n = len(padding_values)
    sorted_vals = sorted(padding_values)
    median_v = statistics.median(padding_values)
    mean_v = statistics.mean(padding_values)
    q1 = sorted_vals[n // 4]
    q3 = sorted_vals[(3 * n) // 4]

    zone_counts = [
        sum(1 for v in padding_values if lo <= v <= hi)
        for _, lo, hi, _ in _PADDING_ZONES
    ]

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13, 4.5))

    # --- Left: categorical zone bar chart ---
    labels = [z[0] for z in _PADDING_ZONES]
    colors = [z[3] for z in _PADDING_ZONES]
    bars = ax_left.bar(labels, zone_counts, color=colors, edgecolor="white", linewidth=0.8)
    ax_left.set_ylabel("CDS–BED Overlap Count")
    ax_left.set_title("Padding Zone Distribution")
    ax_left.grid(axis="y", alpha=0.3)
    max_count = max(zone_counts) if max(zone_counts) > 0 else 1
    for bar, cnt in zip(bars, zone_counts):
        if cnt > 0:
            pct = cnt / n * 100
            ax_left.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max_count * 0.015,
                f"{pct:.1f}%",
                ha="center", va="bottom", fontsize=9,
            )

    # --- Right: zoomed histogram (0–200 bp) with CDF ---
    ZOOM = 200
    ax_right.hist(
        [min(v, ZOOM) for v in padding_values],
        bins=40, range=(0, ZOOM),
        color="#17a2b8", edgecolor="white", alpha=0.85,
    )

    # IQR shading
    ax_right.axvspan(
        min(q1, ZOOM), min(q3, ZOOM),
        alpha=0.12, color="#0056b3",
        label=f"IQR  {q1}–{q3} bp",
    )
    ax_right.axvline(
        min(median_v, ZOOM), color="#dc3545",
        linestyle="--", linewidth=1.5,
        label=f"Median  {median_v:.0f} bp",
    )
    ax_right.axvline(
        min(mean_v, ZOOM), color="#fd7e14",
        linestyle=":", linewidth=1.5,
        label=f"Mean  {mean_v:.1f} bp",
    )

    # CDF on secondary y-axis
    ax_cdf = ax_right.twinx()
    cdf_pairs = [(v, (i + 1) / n * 100) for i, v in enumerate(sorted_vals) if v <= ZOOM]
    if cdf_pairs:
        cx, cy = zip(*cdf_pairs)
        ax_cdf.plot(cx, cy, color="#6c757d", linewidth=1.2, alpha=0.7)
    ax_cdf.set_ylabel("Cumulative %", fontsize=9)
    ax_cdf.set_ylim(0, 105)
    ax_cdf.tick_params(axis="y", labelsize=8)

    ax_right.set_xlabel("Estimated Padding (bp)")
    ax_right.set_ylabel("Overlap Count")
    n_over = sum(1 for v in padding_values if v > ZOOM)
    title_note = f"  (+ {n_over:,} > {ZOOM} bp not shown)" if n_over else ""
    ax_right.set_title(f"Padding Distribution  0–{ZOOM} bp zoom  n={n:,}{title_note}")
    ax_right.set_xlim(0, ZOOM)
    ax_right.grid(axis="y", alpha=0.3)
    ax_right.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _detect_chr_prefix(bed_path: Path) -> bool:
    """Detect whether a BED file uses chr prefix."""
    import gzip
    open_fn = gzip.open if str(bed_path).endswith(".gz") else open
    with open_fn(bed_path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            return line.startswith("chr")
    return False


def _normalize_user_bed(
    bed_path: Path, target_has_chr: bool, user_has_chr: bool,
) -> BedTool:
    """Normalize user BED chr prefix to match target.

    Always reads into memory to avoid passing .gz to bedtools.
    """
    import gzip
    open_fn = gzip.open if str(bed_path).endswith(".gz") else open
    intervals: list[str] = []
    with open_fn(bed_path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            chrom = fields[0]
            if user_has_chr != target_has_chr:
                if target_has_chr and not chrom.startswith("chr"):
                    fields[0] = f"chr{chrom}"
                elif not target_has_chr and chrom.startswith("chr"):
                    fields[0] = chrom[3:]
            intervals.append("\t".join(fields))

    return BedTool("\n".join(intervals), from_string=True)
