"""
Intersection analysis of gap regions (fraction < 1.0) and RepeatMasker repeats.

Uses RepeatMasker BED to compute how much gap regions overlap with repeat elements
and classifies repeat types (SINE, LINE, LTR, etc.).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import polars as pl
import pybedtools

from src.CONFIG.loader import CONFIG, find_root, get_from_name

logger = logging.getLogger(__name__)


def _resolve_repeat_bed_path(genome_build: str) -> Optional[Path]:
    """
    Return the RepeatMasker BED path corresponding to genome_build.

    Args:
        genome_build: "grch37" or "grch38" (case-insensitive).

    Returns:
        Absolute path to RepeatMasker BED file. None if not found.
    """
    build_lower = genome_build.lower()
    if build_lower in ("grch38", "hg38"):
        dataset_name = "repeatmasker_hg38"
    elif build_lower in ("grch37", "hg19"):
        dataset_name = "repeatmasker_hg19"
    else:
        logger.warning("Unsupported genome_build: %s", genome_build)
        return None

    try:
        ds = get_from_name(CONFIG, "datasets", dataset_name)
    except ValueError:
        logger.warning("Dataset '%s' not found in config.toml.", dataset_name)
        return None

    root = find_root(__file__, "config.toml")
    p = Path(ds.get("path", ""))
    if not p.is_absolute():
        p = root / p

    if not p.exists():
        logger.warning("RepeatMasker file not found: %s", p)
        return None

    return p


def classify_repeat_type(name: str) -> str:
    """
    Classify repeat element type from RepeatMasker name field.

    Args:
        name: RepeatMasker BED name column value (e.g., AluY, L1P5, (ATCC)n).

    Returns:
        Classified type string (SINE, LINE, LTR/DNA, Simple_repeat/Low_complexity, Other).
    """
    name_upper = name.upper()

    if name_upper.startswith("ALU"):
        return "SINE"
    if any(name_upper.startswith(prefix) for prefix in ("L1", "L2", "CR1", "HAL1")):
        return "LINE"
    if any(keyword in name_upper for keyword in ("ERV", "LTR", "MER", "MLT")):
        return "LTR/DNA"
    if name_upper.endswith(")N") or "-RICH" in name_upper:
        return "Simple_repeat/Low_complexity"

    return "Other"


def _gap_df_to_bedtool(gap_df: pl.DataFrame) -> pybedtools.BedTool:
    """
    Convert gap CDS DataFrame to 0-based BED format BedTool.

    Converts GTF-based 1-based inclusive coordinates to 0-based half-open.
    Stores row index in name field for later result mapping.

    Args:
        gap_df: DataFrame with seqname, start, end columns (1-based).

    Returns:
        BedTool instance.
    """
    rows = [
        f"{row['seqname']}\t{row['start'] - 1}\t{row['end']}\t{i}"
        for i, row in enumerate(gap_df.iter_rows(named=True))
    ]
    return pybedtools.BedTool("\n".join(rows), from_string=True)


def _needs_chr_normalization(gap_df: pl.DataFrame, repeat_bt: pybedtools.BedTool) -> tuple[bool, bool]:
    """
    Return whether chr prefix is inconsistent between gap_df and repeat_bt.

    Args:
        gap_df: DataFrame with seqname column.
        repeat_bt: RepeatMasker BedTool.

    Returns:
        (gap_has_chr, repeat_has_chr) tuple.
    """
    gap_chrom = str(gap_df["seqname"][0])
    repeat_chrom = repeat_bt[0].chrom
    return gap_chrom.startswith("chr"), repeat_chrom.startswith("chr")


def compute_gap_repeat_overlap(
    gap_df: pl.DataFrame,
    genome_build: str,
    seqname_col: str = "seqname",
    start_col: str = "start",
    end_col: str = "end",
    repeat_bed_path: Optional[Path] = None,
) -> pl.DataFrame:
    """
    Intersect gap regions with RepeatMasker BED and add repeat overlap information.

    Args:
        gap_df: Gap CDS DataFrame with seqname, start, end columns (1-based GTF coords).
        genome_build: "grch37" or "grch38".
        seqname_col: Chromosome column name.
        start_col: Start coordinate column name.
        end_col: End coordinate column name.
        repeat_bed_path: RepeatMasker BED path (None = auto-resolve from config).

    Returns:
        DataFrame with repeat_overlap_bp (Int64), repeat_fraction (Float64),
        repeat_types (Utf8) columns added. Returns null/"-" for those columns if file not found.
    """
    if gap_df.is_empty():
        return _append_empty_repeat_columns(gap_df)

    work_df = gap_df
    if seqname_col != "seqname" or start_col != "start" or end_col != "end":
        work_df = gap_df.rename({
            seqname_col: "seqname",
            start_col: "start",
            end_col: "end",
        })

    bed_path = repeat_bed_path or _resolve_repeat_bed_path(genome_build)
    if bed_path is None:
        logger.warning(
            "Skipping repeat analysis: no RepeatMasker file for %s.", genome_build.upper()
        )
        return _append_null_repeat_columns(gap_df)

    repeat_bt = pybedtools.BedTool(str(bed_path))
    gap_bt = _gap_df_to_bedtool(work_df)

    gap_has_chr, repeat_has_chr = _needs_chr_normalization(work_df, repeat_bt)
    if gap_has_chr != repeat_has_chr:
        gap_bt = _add_chr_prefix_to_bedtool(gap_bt) if repeat_has_chr else _remove_chr_prefix_from_bedtool(gap_bt)

    intersect_res = gap_bt.intersect(repeat_bt, wa=True, wb=True)

    row_stats: dict[int, dict] = {i: {"overlap_bp": 0, "types": set()} for i in range(len(gap_df))}

    for feat in intersect_res:
        g_idx = int(feat.fields[3])
        overlap_bp = _calc_overlap_bp(feat)
        r_name = feat.fields[7]
        row_stats[g_idx]["overlap_bp"] += overlap_bp
        row_stats[g_idx]["types"].add(classify_repeat_type(r_name))

    overlap_bps, fractions, types_list = _aggregate_stats(row_stats, work_df)

    pybedtools.cleanup()

    return gap_df.with_columns([
        pl.Series("repeat_overlap_bp", overlap_bps, dtype=pl.Int64),
        pl.Series("repeat_fraction", fractions, dtype=pl.Float64),
        pl.Series("repeat_types", types_list, dtype=pl.Utf8),
    ])


# ── Internal Helpers ──────────────────────────────────────────────────────────

def _add_chr_prefix_to_bedtool(bt: pybedtools.BedTool) -> pybedtools.BedTool:
    """Add chr prefix to all intervals in the BedTool."""
    rows = [
        f"chr{feat.chrom}\t{feat.start}\t{feat.end}\t" + "\t".join(feat.fields[3:])
        for feat in bt
    ]
    return pybedtools.BedTool("\n".join(rows), from_string=True)


def _remove_chr_prefix_from_bedtool(bt: pybedtools.BedTool) -> pybedtools.BedTool:
    """Remove chr prefix from all intervals in the BedTool."""
    rows = [
        f"{feat.chrom[3:]}\t{feat.start}\t{feat.end}\t" + "\t".join(feat.fields[3:])
        if feat.chrom.startswith("chr")
        else "\t".join(feat.fields)
        for feat in bt
    ]
    return pybedtools.BedTool("\n".join(rows), from_string=True)


def _calc_overlap_bp(feat: pybedtools.Interval) -> int:
    """
    Compute overlap in bp from intersect(wa=True, wb=True) result feature.

    Args:
        feat: pybedtools.Interval (fields: g_chrom, g_start, g_end, g_idx, r_chrom, r_start, r_end, r_name, ...)

    Returns:
        Number of overlapping base pairs.
    """
    g_start = int(feat.fields[1])
    g_end = int(feat.fields[2])
    r_start = int(feat.fields[5])
    r_end = int(feat.fields[6])
    return max(0, min(g_end, r_end) - max(g_start, r_start))


def _aggregate_stats(
    row_stats: dict[int, dict],
    work_df: pl.DataFrame,
) -> tuple[list[int], list[float], list[str]]:
    """
    Convert per-row stats to bp counts, fractions, and type string lists.

    Args:
        row_stats: {row_index: {overlap_bp, types}} dictionary.
        work_df: DataFrame with seqname, start, end columns.

    Returns:
        (overlap_bps, fractions, types_list) tuple.
    """
    overlap_bps: list[int] = []
    fractions: list[float] = []
    types_list: list[str] = []

    for i, row in enumerate(work_df.iter_rows(named=True)):
        bp = row_stats[i]["overlap_bp"]
        length = row["end"] - row["start"] + 1
        sorted_types = sorted(row_stats[i]["types"])

        overlap_bps.append(bp)
        fractions.append(min(1.0, bp / length) if length > 0 else 0.0)
        types_list.append(",".join(sorted_types) if sorted_types else "-")

    return overlap_bps, fractions, types_list


def _append_empty_repeat_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Add empty repeat-related columns to an empty DataFrame."""
    return df.with_columns([
        pl.Series("repeat_overlap_bp", [], dtype=pl.Int64),
        pl.Series("repeat_fraction", [], dtype=pl.Float64),
        pl.Series("repeat_types", [], dtype=pl.Utf8),
    ])


def _append_null_repeat_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Add columns filled with null/default values when RepeatMasker file is absent."""
    n = len(df)
    return df.with_columns([
        pl.Series("repeat_overlap_bp", [None] * n, dtype=pl.Int64),
        pl.Series("repeat_fraction", [None] * n, dtype=pl.Float64),
        pl.Series("repeat_types", ["-"] * n, dtype=pl.Utf8),
    ])
