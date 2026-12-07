"""Transcript-aware BED normalization for explicit padding analyses."""

from __future__ import annotations

from bisect import bisect_right
from pathlib import Path
from typing import Iterable

import pandas as pd
import polars as pl
from pybedtools import BedTool


MANE_TAGS = frozenset({"MANE_Select", "MANE_Plus_Clinical"})
Interval = tuple[int, int]


def _chrom_key(chrom: str) -> str:
    """Canonicalize common chromosome aliases while retaining alt-contig names."""
    value = chrom.strip()
    if value.lower().startswith("chr"):
        value = value[3:]
    folded = value.casefold()
    if folded in {"m", "mt"}:
        return "mt"
    return folded


def read_fai_lengths(fai_path: str | Path) -> dict[str, tuple[str, int]]:
    """Read ``.fai`` contig lengths indexed by canonical chromosome alias."""
    fai_path = Path(fai_path)
    if not fai_path.is_file():
        raise FileNotFoundError(f"FASTA index (.fai) required for padding: {fai_path}")

    lengths: dict[str, tuple[str, int]] = {}
    with fai_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 2:
                raise ValueError(f"Invalid FASTA index row {line_number} in {fai_path}")
            try:
                length = int(fields[1])
            except ValueError as exc:
                raise ValueError(
                    f"Invalid contig length on FASTA index row {line_number} in {fai_path}"
                ) from exc
            if length <= 0:
                raise ValueError(f"Non-positive contig length on row {line_number} in {fai_path}")
            key = _chrom_key(fields[0])
            lengths[key] = (fields[0], length)
    return lengths


def _merge(intervals: Iterable[Interval]) -> list[Interval]:
    ordered = sorted((int(start), int(end)) for start, end in intervals if end > start)
    if not ordered:
        return []
    result: list[list[int]] = [[ordered[0][0], ordered[0][1]]]
    for start, end in ordered[1:]:
        if start <= result[-1][1]:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([start, end])
    return [(start, end) for start, end in result]


def _is_covered(interval: Interval, merged: list[Interval]) -> bool:
    """Check containment in a merged union in O(log n)."""
    start, end = interval
    index = bisect_right(merged, (start, float("inf"))) - 1
    return index >= 0 and merged[index][0] <= start and merged[index][1] >= end


def _intersect(left: list[Interval], right: list[Interval]) -> list[Interval]:
    result: list[Interval] = []
    i = j = 0
    while i < len(left) and j < len(right):
        start = max(left[i][0], right[j][0])
        end = min(left[i][1], right[j][1])
        if start < end:
            result.append((start, end))
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return result


def _subtract(source: list[Interval], mask: list[Interval]) -> list[Interval]:
    """Return ``source - mask`` for sorted, merged half-open interval lists."""
    result: list[Interval] = []
    j = 0
    for start, end in source:
        cursor = start
        while j < len(mask) and mask[j][1] <= cursor:
            j += 1
        k = j
        while k < len(mask) and mask[k][0] < end:
            if mask[k][0] > cursor:
                result.append((cursor, min(mask[k][0], end)))
            cursor = max(cursor, mask[k][1])
            if cursor >= end:
                break
            k += 1
        if cursor < end:
            result.append((cursor, end))
    return result


def _read_bed_intervals(
    bed_path: Path,
    fai_lengths: dict[str, tuple[str, int]],
) -> tuple[dict[str, list[Interval]], list[tuple[str, int, int]]]:
    """Read BED rows into merged intervals keyed by canonical contig.

    Rows on contigs absent from the FASTA index (for example alt or decoy
    contigs outside the primary assembly) carry no MANE CDS and cannot be
    padded against a known contig length, so they are returned separately and
    retained unchanged.
    """
    import gzip

    open_fn = gzip.open if str(bed_path).endswith(".gz") else open
    intervals: dict[str, list[Interval]] = {}
    passthrough: list[tuple[str, int, int]] = []
    with open_fn(bed_path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line or line.startswith(("#", "track", "browser")):
                continue
            fields = line.split("\t")
            if len(fields) < 3:
                raise ValueError(f"BED row {line_number} has fewer than 3 columns: {bed_path}")
            chrom = fields[0]
            key = _chrom_key(chrom)
            try:
                start, end = int(fields[1]), int(fields[2])
            except ValueError as exc:
                raise ValueError(f"Invalid BED coordinates on row {line_number}: {bed_path}") from exc
            if start < 0 or end <= start:
                raise ValueError(
                    f"Invalid BED interval on row {line_number} (expected 0 <= start < end): {bed_path}"
                )
            reference = fai_lengths.get(key)
            if reference is None:
                passthrough.append((chrom, start, end))
                continue
            if end > reference[1]:
                raise ValueError(
                    f"BED row {line_number} ends at {end}, beyond contig {chrom!r} length "
                    f"{reference[1]} from the configured FASTA .fai"
                )
            intervals.setdefault(key, []).append((start, end))
    return {key: _merge(values) for key, values in intervals.items()}, passthrough


def _row_tags(row: dict) -> set[str]:
    tags = row.get("tags")
    if tags is None:
        return set()
    if isinstance(tags, str):
        return {tags}
    return {str(tag) for tag in tags if tag is not None}


def normalize_transcript_aware_bed(
    user_bed_path: str | Path,
    all_cds_df: pl.DataFrame,
    fai_path: str | Path,
    normalization_padding_bp: int,
) -> BedTool:
    """Normalize BED intervals using MANE/MPC and fully covered alternative CDS.

    For each alternative transcript CDS interval, coverage is tested against the
    merged raw BED union. Its gene-specific MANE/MPC CDS union determines whether
    it contributes any additional coding sequence.
    """
    padding = int(normalization_padding_bp)
    if padding <= 0:
        raise ValueError("transcript-aware normalization requires padding > 0")
    required = {"seqname", "start", "end", "gene_id", "tags"}
    missing = required.difference(all_cds_df.columns)
    if missing:
        raise ValueError(f"Full CDS reference is missing columns: {sorted(missing)}")

    fai_lengths = read_fai_lengths(fai_path)
    gtf_chrom_names: dict[str, str] = {}
    mane_by_gene: dict[tuple[str, str], list[Interval]] = {}
    alternatives: dict[str, list[tuple[int, int, str]]] = {}

    for row in all_cds_df.select(
        ["seqname", "start", "end", "gene_id", "tags"]
    ).iter_rows(named=True):
        chrom = str(row["seqname"])
        key = _chrom_key(chrom)
        if key not in fai_lengths:
            raise ValueError(
                f"Cannot apply padding: GTF contig {chrom!r} is not present "
                "in the configured FASTA .fai"
            )
        gtf_chrom_names.setdefault(key, chrom)
        start, end = int(row["start"]) - 1, int(row["end"])
        if start < 0 or end <= start or end > fai_lengths[key][1]:
            raise ValueError(
                f"Invalid GTF CDS interval {chrom}:{row['start']}-{row['end']} "
                "for the configured FASTA .fai"
            )
        gene_id = str(row.get("gene_id") or "")
        if not gene_id:
            continue
        if _row_tags(row) & MANE_TAGS:
            mane_by_gene.setdefault((key, gene_id), []).append((start, end))
        else:
            alternatives.setdefault(key, []).append((start, end, gene_id))

    mane_by_gene = {
        key: _merge(intervals) for key, intervals in mane_by_gene.items()
    }
    mane_by_chrom: dict[str, list[Interval]] = {}
    for (chrom_key, _gene_id), intervals in mane_by_gene.items():
        mane_by_chrom.setdefault(chrom_key, []).extend(intervals)
    mane_by_chrom = {key: _merge(values) for key, values in mane_by_chrom.items()}

    bed_path = Path(user_bed_path)
    raw_by_chrom, passthrough = _read_bed_intervals(bed_path, fai_lengths)
    alternative_by_chrom: dict[str, list[Interval]] = {}
    for chrom_key, cds_rows in alternatives.items():
        raw = raw_by_chrom.get(chrom_key, [])
        if not raw:
            continue
        raw_starts = [start for start, _ in raw]
        for start, end, gene_id in cds_rows:
            index = bisect_right(raw_starts, start) - 1
            if index < 0 or raw[index][0] > start or raw[index][1] < end:
                continue
            gene_mane = mane_by_gene.get((chrom_key, gene_id), [])
            if _is_covered((start, end), gene_mane):
                continue
            alternative_by_chrom.setdefault(chrom_key, []).append((start, end))
    alternative_by_chrom = {
        key: _merge(values) for key, values in alternative_by_chrom.items()
    }

    output: list[tuple[str, int, int]] = []
    for chrom_key, raw in raw_by_chrom.items():
        mane = mane_by_chrom.get(chrom_key, [])
        alternatives_here = alternative_by_chrom.get(chrom_key, [])
        protected = _merge([*mane, *alternatives_here])
        clipped_mane = _intersect(raw, mane)
        to_pad = _merge([*clipped_mane, *alternatives_here])
        contig_length = fai_lengths[chrom_key][1]
        padded = _merge(
            (max(0, start - padding), min(contig_length, end + padding))
            for start, end in to_pad
        )
        untouched_remainder = _subtract(raw, protected)
        normalized = _merge([*padded, *untouched_remainder])
        chrom = gtf_chrom_names.get(chrom_key, fai_lengths[chrom_key][0])
        output.extend((chrom, start, end) for start, end in normalized)

    passthrough_by_chrom: dict[str, list[Interval]] = {}
    for chrom, start, end in passthrough:
        passthrough_by_chrom.setdefault(chrom, []).append((start, end))
    for chrom, values in passthrough_by_chrom.items():
        output.extend((chrom, start, end) for start, end in _merge(values))

    output.sort(key=lambda item: (item[0], item[1], item[2]))
    output_df = pd.DataFrame(output, columns=["chrom", "start", "end"])
    return BedTool.from_dataframe(output_df)
