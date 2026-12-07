"""Core helpers for the MANE-exon-normalized ClinVar endpoint.

This module intentionally does not reuse ``normalize_panel_bed``.  That
function preserves the non-CDS remainder of a panel, whereas this endpoint is
defined as the union of padded intersections between the raw BED and the
MANE Select *exon* intervals of 50%-scope genes.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


EXON_NORMALIZED_PADDING_BP = 20
SCOPE_FRACTION_NUMERATOR = 1
SCOPE_FRACTION_DENOMINATOR = 2
UPSTREAM_PROMOTER_BP = 2_000


@dataclass(frozen=True)
class Interval:
    chrom: str
    start: int  # 0-based, half-open
    end: int


@dataclass(frozen=True)
class Exon:
    chrom: str
    start: int
    end: int
    gene: str
    transcript: str
    strand: str
    ordinal: int


@dataclass
class TranscriptModel:
    gene: str
    transcript: str
    strand: str
    exons: list[Exon]
    cds_intervals: list[Interval]

    @property
    def tss(self) -> int:
        return min(exon.start for exon in self.exons) if self.strand == "+" else max(exon.end for exon in self.exons)


def normalize_chrom(chrom: str) -> str:
    return chrom if chrom.startswith("chr") else f"chr{chrom}"


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Merge overlapping or book-ended intervals by chromosome."""
    ordered = sorted(
        (item for item in intervals if item.end > item.start),
        key=lambda item: (item.chrom, item.start, item.end),
    )
    merged: list[Interval] = []
    for item in ordered:
        if merged and merged[-1].chrom == item.chrom and item.start <= merged[-1].end:
            previous = merged[-1]
            merged[-1] = Interval(previous.chrom, previous.start, max(previous.end, item.end))
        else:
            merged.append(item)
    return merged


def read_bed_intervals(path: Path) -> list[Interval]:
    """Read a BED (plain or gzip) and return normalized, merged intervals."""
    import gzip

    opener = gzip.open if str(path).endswith(".gz") else open
    intervals: list[Interval] = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 3:
                continue
            start, end = int(fields[1]), int(fields[2])
            if start < 0 or end < start:
                raise ValueError(f"Invalid BED interval in {path}: {line.rstrip()}")
            intervals.append(Interval(normalize_chrom(fields[0]), start, end))
    return merge_intervals(intervals)


def interval_index(intervals: Iterable[Interval]) -> dict[str, list[Interval]]:
    result: dict[str, list[Interval]] = {}
    for item in intervals:
        result.setdefault(item.chrom, []).append(item)
    for chrom in result:
        result[chrom].sort(key=lambda item: (item.start, item.end))
    return result


def overlap_bp(start: int, end: int, intervals: list[Interval]) -> int:
    """Return union overlap length for one half-open interval."""
    if not intervals or end <= start:
        return 0
    starts = [item.start for item in intervals]
    return _overlap_bp_indexed(start, end, intervals, starts)


def _overlap_bp_indexed(start: int, end: int, intervals: list[Interval], starts: list[int]) -> int:
    """Fast overlap helper when the sorted interval starts are already cached."""
    if not intervals or end <= start:
        return 0
    index = max(0, bisect_left(starts, start) - 1)
    total = 0
    while index < len(intervals) and intervals[index].start < end:
        item = intervals[index]
        total += max(0, min(end, item.end) - max(start, item.start))
        index += 1
    return total


def intersect_intervals(a: Interval, b: Interval) -> Interval | None:
    if a.chrom != b.chrom:
        return None
    start, end = max(a.start, b.start), min(a.end, b.end)
    return Interval(a.chrom, start, end) if end > start else None


def scope_genes_and_normalized_intervals(
    raw_intervals: list[Interval],
    exons: list[Exon],
    chromosome_lengths: dict[str, int],
    padding_bp: int = EXON_NORMALIZED_PADDING_BP,
) -> tuple[set[str], dict[str, dict[str, int]], list[Interval]]:
    """Compute 50%-scope genes and their normalized BED.

    The 50% test uses integer arithmetic, so exactly half is included.  The
    normalized intervals are built only from ``raw ∩ scope-gene exon`` and are
    padded before the final global merge.
    """
    if padding_bp < 0:
        raise ValueError("padding_bp must be non-negative")
    raw_by_chrom = interval_index(raw_intervals)
    raw_starts = {chrom: [item.start for item in items] for chrom, items in raw_by_chrom.items()}
    gene_stats: dict[str, dict[str, int]] = {}
    exon_by_gene: dict[str, list[Exon]] = {}
    for exon in exons:
        exon_by_gene.setdefault(exon.gene, []).append(exon)
        covered = _overlap_bp_indexed(
            exon.start, exon.end, raw_by_chrom.get(exon.chrom, []), raw_starts.get(exon.chrom, [])
        )
        stats = gene_stats.setdefault(exon.gene, {"total_exon_bp": 0, "raw_covered_exon_bp": 0})
        stats["total_exon_bp"] += exon.end - exon.start
        stats["raw_covered_exon_bp"] += covered

    scope_genes = {
        gene for gene, stats in gene_stats.items()
        if stats["raw_covered_exon_bp"] * SCOPE_FRACTION_DENOMINATOR
        >= stats["total_exon_bp"] * SCOPE_FRACTION_NUMERATOR
    }
    for gene, stats in gene_stats.items():
        stats["scope_50pct"] = int(gene in scope_genes)
        stats["raw_exon_fraction_pct"] = round(
            stats["raw_covered_exon_bp"] / stats["total_exon_bp"] * 100, 6
        ) if stats["total_exon_bp"] else 0.0

    padded: list[Interval] = []
    for gene in scope_genes:
        for exon in exon_by_gene[gene]:
            exon_interval = Interval(exon.chrom, exon.start, exon.end)
            raw_candidates = raw_by_chrom.get(exon.chrom, [])
            raw_candidate_starts = raw_starts.get(exon.chrom, [])
            candidate_index = max(0, bisect_left(raw_candidate_starts, exon.start) - 1)
            for raw_index in range(candidate_index, len(raw_candidates)):
                raw = raw_candidates[raw_index]
                if raw.start >= exon.end:
                    break
                intersection = intersect_intervals(exon_interval, raw)
                if intersection is None:
                    continue
                start = max(0, intersection.start - padding_bp)
                end = intersection.end + padding_bp
                if exon.chrom in chromosome_lengths:
                    end = min(end, chromosome_lengths[exon.chrom])
                if end > start:
                    padded.append(Interval(exon.chrom, start, end))
    return scope_genes, gene_stats, merge_intervals(padded)


def normalized_intervals_by_gene(
    raw_intervals: list[Interval],
    exons: list[Exon],
    chromosome_lengths: dict[str, int],
    scope_genes: set[str],
    padding_bp: int = EXON_NORMALIZED_PADDING_BP,
) -> dict[str, list[Interval]]:
    """Build padded normalized intervals separately for each scope gene.

    The union normalized BED is the primary endpoint.  This per-gene form is
    retained for the strict gene-concordant sensitivity endpoint, where a
    record must overlap an interval belonging to one of its annotated genes.
    """
    if padding_bp < 0:
        raise ValueError("padding_bp must be non-negative")
    raw_by_chrom = interval_index(raw_intervals)
    raw_starts = {chrom: [item.start for item in items] for chrom, items in raw_by_chrom.items()}
    exon_by_gene: dict[str, list[Exon]] = {}
    for exon in exons:
        if exon.gene in scope_genes:
            exon_by_gene.setdefault(exon.gene, []).append(exon)
    result: dict[str, list[Interval]] = {}
    for gene in sorted(scope_genes):
        padded: list[Interval] = []
        for exon in exon_by_gene.get(gene, []):
            candidates = raw_by_chrom.get(exon.chrom, [])
            starts = raw_starts.get(exon.chrom, [])
            candidate_index = max(0, bisect_left(starts, exon.start) - 1)
            exon_interval = Interval(exon.chrom, exon.start, exon.end)
            for raw in candidates[candidate_index:]:
                if raw.start >= exon.end:
                    break
                intersection = intersect_intervals(exon_interval, raw)
                if intersection is None:
                    continue
                start = max(0, intersection.start - padding_bp)
                end = intersection.end + padding_bp
                if exon.chrom in chromosome_lengths:
                    end = min(end, chromosome_lengths[exon.chrom])
                if end > start:
                    padded.append(Interval(exon.chrom, start, end))
        result[gene] = merge_intervals(padded)
    return result


def variant_span(pos: int, ref: str) -> tuple[int, int]:
    """Return the existing VCF-to-BED reference span policy."""
    start = pos - 1
    return start, start + max(1, len(ref))


def _junctions(model: TranscriptModel) -> list[dict[str, object]]:
    ordered = model.exons if model.strand == "+" else list(reversed(model.exons))
    result: list[dict[str, object]] = []
    for left, right in zip(ordered, ordered[1:]):
        if model.strand == "+":
            donor = [(left.end + offset - 1, f"donor:+{offset}") for offset in (1, 2)]
            # ``right.start`` is the first exon base in 0-based coordinates;
            # the last two intronic bases are immediately before it.
            acceptor = [(right.start - offset, f"acceptor:-{offset}") for offset in (1, 2)]
        else:
            donor = [(left.start - offset, f"donor:+{offset}") for offset in (1, 2)]
            acceptor = [(right.end + offset - 1, f"acceptor:-{offset}") for offset in (1, 2)]
        result.append({
            "left": left,
            "right": right,
            "donor": donor,
            "acceptor": acceptor,
            "label": f"{model.gene}:{model.transcript}:junction:{left.chrom}:{left.end}-{right.start}",
        })
    return result


def classify_variant_for_model(
    model: TranscriptModel,
    chrom: str,
    pos: int,
    ref: str,
) -> tuple[str, str]:
    """Classify one reference-span locus against a MANE Select model.

    Priority is canonical splice (±1/2), other intronic splice region
    (±3..20), exonic coding, exonic UTR, deep intronic, upstream/promoter,
    then other/uncertain.  Coordinates are genomic, while donor/acceptor
    labels are strand-aware.
    """
    chrom = normalize_chrom(chrom)
    start, end = variant_span(pos, ref)
    if not model.exons or model.exons[0].chrom != chrom:
        return "other/non-MANE/uncertain", ""

    junctions = _junctions(model)
    canonical_hits: list[str] = []
    other_splice_hits: list[str] = []
    for junction in junctions:
        for coordinate, name in junction["donor"] + junction["acceptor"]:  # type: ignore[operator]
            if start <= coordinate < end:
                canonical_hits.append(f"{junction['label']}:{name}:pos={coordinate + 1}")
        left: Exon = junction["left"]  # type: ignore[assignment]
        right: Exon = junction["right"]  # type: ignore[assignment]
        intron_start, intron_end = left.end, right.start
        intron_overlap_start, intron_overlap_end = max(start, intron_start), min(end, intron_end)
        for coordinate in range(intron_overlap_start, intron_overlap_end):
            distance = min(coordinate - intron_start + 1, intron_end - coordinate)
            if 3 <= distance <= 20:
                other_splice_hits.append(f"{junction['label']}:distance={distance}:pos={coordinate + 1}")
    if canonical_hits:
        return "canonical splice-site ±1/2", ";".join(sorted(set(canonical_hits)))
    if other_splice_hits:
        return "other splice-region within ±20 bp", ";".join(sorted(set(other_splice_hits)))

    exon_hits = [
        exon for exon in model.exons
        if exon.start < end and start < exon.end and exon.chrom == chrom
    ]
    exon_labels = ";".join(
        f"exon{exon.ordinal}:{exon.chrom}:{exon.start + 1}-{exon.end}"
        for exon in exon_hits
    )
    if exon_hits:
        coding = any(
            cds.chrom == chrom and cds.start < end and start < cds.end
            for cds in model.cds_intervals
        )
        return ("exonic coding" if coding else "exonic UTR"), exon_labels

    intron_hits: list[str] = []
    for junction in junctions:
        left: Exon = junction["left"]  # type: ignore[assignment]
        right: Exon = junction["right"]  # type: ignore[assignment]
        if left.end < end and start < right.start:
            intron_hits.append(str(junction["label"]))
    if intron_hits:
        return "intronic beyond ±20 bp", ";".join(sorted(set(intron_hits)))

    tss = model.tss
    if model.strand == "+" and tss - UPSTREAM_PROMOTER_BP <= start < tss:
        return "upstream/promoter-associated", f"TSS:{chrom}:{tss + 1}"
    if model.strand == "-" and tss < end <= tss + UPSTREAM_PROMOTER_BP:
        return "upstream/promoter-associated", f"TSS:{chrom}:{tss}"
    return "other/non-MANE/uncertain", ""


def build_models(exon_rows: Iterable[dict], cds_rows: Iterable[dict]) -> dict[str, TranscriptModel]:
    """Build one MANE Select model per gene from loader rows."""
    exons_by_gene: dict[str, list[dict]] = {}
    for row in exon_rows:
        if row.get("selection_class") != "MANE_Select":
            continue
        exons_by_gene.setdefault(str(row["gene_name"]), []).append(row)
    cds_by_gene: dict[str, list[Interval]] = {}
    for row in cds_rows:
        if row.get("selection_class") != "MANE_Select":
            continue
        cds_by_gene.setdefault(str(row["gene_name"]), []).append(
            Interval(normalize_chrom(str(row["seqname"])), int(row["start"]) - 1, int(row["end"]))
        )
    models: dict[str, TranscriptModel] = {}
    for gene, rows in exons_by_gene.items():
        rows = sorted(rows, key=lambda row: (int(row["start"]), int(row["end"])))
        strand = str(rows[0]["strand"])
        transcript = str(rows[0]["transcript_id"])
        ordered = rows if strand == "+" else list(reversed(rows))
        exons = [
            Exon(
                normalize_chrom(str(row["seqname"])), int(row["start"]) - 1, int(row["end"]),
                gene, transcript, strand, ordinal,
            )
            for ordinal, row in enumerate(ordered, 1)
        ]
        models[gene] = TranscriptModel(gene, transcript, strand, exons, cds_by_gene.get(gene, []))
    return models
