"""Union-bp measurement for raw gene selection and unpadded coverage.

Reference rows use GTF 1-based inclusive coordinates; panel intervals use BED
0-based half-open coordinates. This module measures supplied coordinates. It
does not infer or generate a normalized panel from raw BED.
"""

from bisect import bisect_right
from collections import defaultdict
from decimal import Decimal
from math import isfinite
from typing import Mapping, Iterable

import polars as pl

from src.REPORT.padded_bed import _chrom_key, _merge


class PanelUnion:
    """Chromosome-aware BED union; overlapping/duplicate rows count once."""

    def __init__(self, intervals: Mapping[str, Iterable[tuple[int, int]]]):
        by_chrom = defaultdict(list)
        for chrom, values in intervals.items():
            for start, end in values:
                if start < 0 or end <= start:
                    raise ValueError("BED intervals require 0 <= start < end")
                by_chrom[_chrom_key(chrom)].append((int(start), int(end)))
        self.intervals = {chrom: _merge(values) for chrom, values in by_chrom.items()}
        self.ends = {chrom: [end for _, end in values] for chrom, values in self.intervals.items()}

    def overlap_bp(self, chrom: str, start: int, end: int) -> int:
        chrom = _chrom_key(chrom)
        values = self.intervals.get(chrom, [])
        i = bisect_right(self.ends.get(chrom, []), start)
        covered = 0
        while i < len(values) and values[i][0] < end:
            a, b = values[i]
            covered += max(0, min(end, b) - max(start, a))
            i += 1
        return covered


def _reference_interval(row):
    start, end = int(row["start"]) - 1, int(row["end"])
    if start < 0 or end <= start:
        raise ValueError("GTF intervals require 1 <= start <= end")
    return start, end


def measure_gene_reference(reference: pl.DataFrame, panel: PanelUnion) -> pl.DataFrame:
    """Measure panel overlap over each gene's supplied reference union.

    Caller supplies only the chosen reference transcript for each gene. A
    second transcript is rejected to prevent silent Select/Plus/alternative
    denominator mixing. Duplicate feature rows are unioned.
    """
    schema = {"gene_id": pl.String, "transcript_id": pl.String,
              "reference_total_bp": pl.Int64, "panel_covered_bp": pl.Int64,
              "reference_fraction": pl.Float64}
    if reference.is_empty():
        return pl.DataFrame(schema=schema)
    transcripts = defaultdict(set)
    regions = defaultdict(list)
    for row in reference.iter_rows(named=True):
        gene, transcript = row["gene_id"], row["transcript_id"]
        transcripts[gene].add(transcript)
        regions[(gene, _chrom_key(row["seqname"]))].append(_reference_interval(row))
    if any(len(values) != 1 for values in transcripts.values()):
        raise ValueError("Gene reference must contain exactly one chosen transcript per gene")
    totals = defaultdict(lambda: [0, 0])
    for (gene, chrom), values in regions.items():
        for start, end in _merge(values):
            totals[gene][0] += end - start
            totals[gene][1] += panel.overlap_bp(chrom, start, end)
    return pl.DataFrame([
        {"gene_id": gene, "transcript_id": next(iter(transcripts[gene])),
         "reference_total_bp": total, "panel_covered_bp": covered,
         "reference_fraction": covered / total}
        for gene, (total, covered) in sorted(totals.items())
    ], schema=schema)


def select_gene_scope(reference: pl.DataFrame, raw: PanelUnion, threshold: float) -> pl.DataFrame:
    """Select genes using raw/reference union overlap >= threshold.

    Decimal comparison preserves exact boundary inclusion without rounding a
    fraction before selection. This threshold never flags individual features.
    """
    threshold = float(threshold)
    if not isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Gene selection threshold must be between 0 and 1")
    measured = measure_gene_reference(reference, raw).rename({
        "panel_covered_bp": "raw_covered_bp", "reference_fraction": "gene_overlap_fraction",
    })
    boundary = Decimal(str(threshold))
    return measured.with_columns(pl.Series("gene_selected", [
        Decimal(row["raw_covered_bp"]) >= boundary * row["reference_total_bp"]
        for row in measured.iter_rows(named=True)
    ], dtype=pl.Boolean))


def measure_normalized_features(reference: pl.DataFrame, normalized: PanelUnion) -> pl.DataFrame:
    """Numerator is normalized overlap; denominator is the ORIGINAL feature.

    Padding outside the reference never enlarges the denominator or numerator.
    Completeness requires 100%; gene selection threshold is not applied here.
    """
    lengths, covered = [], []
    for row in reference.iter_rows(named=True):
        start, end = _reference_interval(row)
        lengths.append(end - start)
        covered.append(normalized.overlap_bp(row["seqname"], start, end))
    return reference.with_columns(
        pl.Series("total_len", lengths, dtype=pl.Int64),
        pl.Series("covered_bp", covered, dtype=pl.Int64),
    ).with_columns(
        (pl.col("covered_bp") / pl.col("total_len")).alias("fraction"),
        (pl.col("covered_bp") == pl.col("total_len")).alias("covered"),
        pl.when(pl.col("covered_bp") == pl.col("total_len")).then(pl.lit("complete"))
        .when(pl.col("covered_bp") == 0).then(pl.lit("absent"))
        .otherwise(pl.lit("partial")).alias("feature_status"),
    )


def measure_raw_features(reference: pl.DataFrame, raw: PanelUnion) -> pl.DataFrame:
    """Measure raw BED against unpadded transcript features (no padding)."""
    measured = measure_normalized_features(reference, raw)
    counts = []
    for row in reference.iter_rows(named=True):
        start, end = _reference_interval(row)
        chrom = _chrom_key(row["seqname"])
        values = raw.intervals.get(chrom, [])
        i = bisect_right(raw.ends.get(chrom, []), start)
        count = 0
        while i < len(values) and values[i][0] < end:
            count += 1
            i += 1
        counts.append(count)
    return measured.with_columns(pl.Series("count", counts, dtype=pl.Int64))
