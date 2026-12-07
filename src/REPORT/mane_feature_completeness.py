"""MANE Select/Plus Clinical exon and CDS completeness at a 50% scope.

This module is intentionally independent from the historical MANE report
endpoint.  It uses the GENCODE v48 embedded MANE tags, exact raw-BED
coordinates, integer base-pair arithmetic, and interval unions for all
coverage totals.
"""

from __future__ import annotations

import gzip
import hashlib
import re
from collections import defaultdict
from bisect import bisect_right
from pathlib import Path
from typing import Iterable

import pandas as pd
import pybedtools
from pybedtools import BedTool

Interval = tuple[int, int]
Row = dict[str, object]


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the sorted union of half-open intervals."""
    ordered = sorted((int(start), int(end)) for start, end in intervals if end > start)
    if not ordered:
        return []
    merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]
    for start, end in ordered[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def subtract_interval(interval: Interval, blockers: Iterable[Interval]) -> list[Interval]:
    """Subtract a union of half-open intervals from one interval."""
    start, end = interval
    fragments: list[Interval] = [(start, end)]
    for block_start, block_end in merge_intervals(blockers):
        next_fragments: list[Interval] = []
        for frag_start, frag_end in fragments:
            if block_end <= frag_start or block_start >= frag_end:
                next_fragments.append((frag_start, frag_end))
                continue
            if frag_start < block_start:
                next_fragments.append((frag_start, min(block_start, frag_end)))
            if block_end < frag_end:
                next_fragments.append((max(block_end, frag_start), frag_end))
        fragments = next_fragments
        if not fragments:
            break
    return [(start, end) for start, end in fragments if end > start]


def interval_status(covered_bp: int, total_bp: int) -> str:
    """Classify one interval using exact integer bp counts."""
    if total_bp <= 0:
        raise ValueError("Feature interval length must be positive")
    if covered_bp == 0:
        return "absent"
    if covered_bp >= total_bp:
        return "fully covered"
    return "partially covered"


def scope_status(covered_bp: int, total_bp: int) -> str:
    """Apply the transcript-feature scope rule; exactly 50% is included."""
    if total_bp <= 0:
        return "not applicable"
    return "in scope (>=50%)" if covered_bp * 2 >= total_bp else "excluded (<50%)"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _open_text(path: Path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else path.open("rt")


def load_bed_union(path: str | Path, target_has_chr: bool = True) -> tuple[dict[str, list[Interval]], str]:
    """Load a raw BED without changing it and return an in-memory union index."""
    source = Path(path)
    by_chrom: dict[str, list[Interval]] = defaultdict(list)
    with _open_text(source) as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 3:
                raise ValueError(f"BED line has fewer than 3 columns: {line!r}")
            chrom = fields[0]
            if target_has_chr and not chrom.startswith("chr"):
                chrom = f"chr{chrom}"
            elif not target_has_chr and chrom.startswith("chr"):
                chrom = chrom[3:]
            start, end = int(fields[1]), int(fields[2])
            if end > start:
                by_chrom[chrom].append((start, end))
    return {chrom: merge_intervals(intervals) for chrom, intervals in by_chrom.items()}, sha256_file(source)


def covered_length(interval: Interval, covered: Iterable[Interval]) -> int:
    """Return overlap bp with an already-unioned interval list."""
    start, end = interval
    total = 0
    covered_list = covered if isinstance(covered, list) else list(covered)
    first = max(0, bisect_right(covered_list, (start, 10**18)) - 1)
    for cover_start, cover_end in covered_list[first:]:
        if cover_end <= start:
            continue
        if cover_start >= end:
            break
        total += max(0, min(end, cover_end) - max(start, cover_start))
    return total


def missing_fragments(interval: Interval, covered: Iterable[Interval]) -> list[Interval]:
    """Return exact uncovered fragments of one interval."""
    start, end = interval
    covered_list = covered if isinstance(covered, list) else list(covered)
    first = max(0, bisect_right(covered_list, (start, 10**18)) - 1)
    overlaps = []
    for cover_start, cover_end in covered_list[first:]:
        if cover_end <= start:
            continue
        if cover_start >= end:
            break
        overlaps.append((max(start, cover_start), min(end, cover_end)))
    return subtract_interval((start, end), overlaps)


def overlap_fragments(interval: Interval, covered: Iterable[Interval]) -> list[Interval]:
    """Return the unioned covered fragments inside one interval."""
    start, end = interval
    covered_list = covered if isinstance(covered, list) else list(covered)
    first = max(0, bisect_right(covered_list, (start, 10**18)) - 1)
    return merge_intervals(
        (max(start, cover_start), min(end, cover_end))
        for cover_start, cover_end in covered_list[first:]
        if cover_end > start and cover_start < end
    )


def bedtools_coverage_lookup(rows: list[Row], bed: dict[str, list[Interval]]) -> dict[int, int]:
    """Calculate per-row coverage with bedtools while using a BED union."""
    if not rows or not bed:
        return {index: 0 for index in range(len(rows))}
    target = pd.DataFrame({
        "chrom": [row["chrom"] for row in rows],
        "start": [row["start"] for row in rows],
        "end": [row["end"] for row in rows],
        "name": list(range(len(rows))),
        "score": [0] * len(rows),
        "strand": [row["strand"] for row in rows],
    })
    panel = pd.DataFrame(
        [(chrom, start, end, ".", 0, ".") for chrom, intervals in bed.items() for start, end in intervals],
        columns=["chrom", "start", "end", "name", "score", "strand"],
    )
    coverage = BedTool.from_dataframe(target).coverage(BedTool.from_dataframe(panel))
    result = {index: 0 for index in range(len(rows))}
    for interval in coverage:
        result[int(interval.fields[3])] = int(interval.fields[7])
    pybedtools.cleanup()
    return result


def _coordinate(chrom: str, interval: Interval) -> str:
    return f"{chrom}:{interval[0] + 1}-{interval[1]}"


def _feature_number_key(row: Row) -> tuple[str, str, str]:
    return str(row["gene_id"]), str(row["transcript_id"]), str(row["feature"])


def assign_biological_numbers(rows: list[Row]) -> list[Row]:
    """Assign exon/CDS numbers in transcript 5'-to-3' biological order."""
    grouped: dict[tuple[str, str, str], list[Row]] = defaultdict(list)
    for row in rows:
        grouped[_feature_number_key(row)].append(row)
    numbered: list[Row] = []
    for group in grouped.values():
        reverse = str(group[0]["strand"]) == "-"
        ordered = sorted(group, key=lambda item: (int(item["start"]), int(item["end"])), reverse=reverse)
        for number, row in enumerate(ordered, 1):
            copy = dict(row)
            copy["feature_number"] = number
            numbered.append(copy)
    return sorted(numbered, key=lambda row: (
        str(row["gene_id"]), str(row["transcript_id"]), str(row["feature"]), int(row["feature_number"])
    ))


def classify_exon_region(exon: Row, cds_rows: Iterable[Row]) -> str:
    """Label an exon as UTR/coding without splitting its displayed interval."""
    cds_intervals = merge_intervals((int(row["start"]), int(row["end"])) for row in cds_rows)
    if not cds_intervals:
        return "non-coding exon"
    exon_interval = (int(exon["start"]), int(exon["end"]))
    coding_bp = covered_length(exon_interval, cds_intervals)
    total_bp = exon_interval[1] - exon_interval[0]
    if coding_bp == total_bp:
        return "coding"
    if coding_bp > 0:
        return "mixed UTR/coding exon"
    cds_start = min(start for start, _ in cds_intervals)
    cds_end = max(end for _, end in cds_intervals)
    if str(exon["strand"]) == "+":
        return "5' UTR" if exon_interval[1] <= cds_start else "3' UTR"
    return "5' UTR" if exon_interval[0] >= cds_end else "3' UTR"


def load_mane_feature_rows(
    gtf_path: str | Path, feature: str | None = None, *, include_stop_codon: bool = True,
) -> list[Row]:
    """Read only tagged exon/CDS rows from GENCODE v48.

    The project GTF is large enough that materialising every basic-annotation
    row is needlessly memory hungry for this standalone report.  Streaming the
    same tab/attribute representation keeps the annotation source identical
    while retaining only rows needed by the requested MANE categories.
    """
    if feature not in {None, "exon", "CDS"}:
        raise ValueError("feature must be None, 'exon', or 'CDS'")
    rows: list[Row] = []
    cds_for_exon_region: dict[tuple[str, str], list[Row]] = defaultdict(list)
    attr_pattern = {
        "gene_id": re.compile(r'gene_id "([^"]+)"'),
        "gene_name": re.compile(r'gene_name "([^"]+)"'),
        "transcript_id": re.compile(r'transcript_id "([^"]+)"'),
    }
    with _open_text(Path(gtf_path)) as handle:
        for line in handle:
            if not line or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            allowed = {"exon", "CDS", "stop_codon"} if include_stop_codon else {"exon", "CDS"}
            if len(fields) != 9 or fields[2] not in allowed:
                continue
            attributes = fields[8]
            tags = re.findall(r'tag "([^"]+)"', attributes)
            category = "MANE_Select" if "MANE_Select" in tags else (
                "MANE_Plus_Clinical" if "MANE_Plus_Clinical" in tags else None
            )
            if category is None:
                continue
            values = {
                key: (match.search(attributes).group(1) if match.search(attributes) else None)
                for key, match in attr_pattern.items()
            }
            if not values["gene_id"] or not values["transcript_id"]:
                continue
            interval = (int(fields[3]) - 1, int(fields[4]))
            if fields[2] in {"CDS", "stop_codon"} and feature == "exon":
                cds_for_exon_region[(str(values["gene_id"]), str(values["transcript_id"]))].append({
                    "start": interval[0], "end": interval[1], "strand": fields[6]
                })
            if feature is not None and fields[2] != feature and not (
                feature == "CDS" and include_stop_codon and fields[2] == "stop_codon"
            ):
                continue
            item = {
                "gene_id": values["gene_id"],
                "gene_name": values["gene_name"] or values["gene_id"],
                "transcript_id": values["transcript_id"],
                "mane_category": category,
                "feature": fields[2],
                "chrom": fields[0],
                "start": interval[0],
                "end": interval[1],
                "strand": fields[6],
            }
            rows.append(item)
    if include_stop_codon and feature != "exon":
        from src.PROCESS.io.coding_reference import coding_reference_rows

        rows = [row for row in rows if row["feature"] == "exon"] + coding_reference_rows(
            row for row in rows if row["feature"] in {"CDS", "stop_codon"}
        )
    rows = assign_biological_numbers(rows)
    by_transcript_cds: dict[tuple[str, str], list[Row]] = defaultdict(list)
    if feature == "exon":
        by_transcript_cds = cds_for_exon_region
    else:
        for row in rows:
            if row["feature"] == "CDS":
                by_transcript_cds[(str(row["gene_id"]), str(row["transcript_id"]))].append(row)
    for row in rows:
        row["region_type"] = (
            classify_exon_region(row, by_transcript_cds[(str(row["gene_id"]), str(row["transcript_id"]))])
            if row["feature"] == "exon" else "coding"
        )
    return rows


def _detail_row(
    row: Row,
    bed: dict[str, list[Interval]],
    analysis_set: str,
    scope: str | None = None,
    coverage_override: int | None = None,
) -> Row:
    interval = (int(row["start"]), int(row["end"]))
    total = interval[1] - interval[0]
    if coverage_override is None:
        covered_intervals = overlap_fragments(interval, bed.get(str(row["chrom"]), []))
        covered = sum(end - start for start, end in covered_intervals)
        gaps = subtract_interval(interval, covered_intervals)
        fast_coverage = False
    else:
        covered = coverage_override
        covered_intervals = []
        gaps = [] if covered >= total else (
            [interval] if covered == 0 else missing_fragments(interval, bed.get(str(row["chrom"]), []))
        )
        fast_coverage = True
    return {
        **{key: row[key] for key in (
            "gene_id", "gene_name", "transcript_id", "mane_category", "feature",
            "chrom", "start", "end", "strand", "feature_number", "region_type",
        )},
        "analysis_set": analysis_set,
        "scope_status": scope or "pending",
        "total_bp": total,
        "covered_bp": covered,
        "coverage_percentage": round(covered / total * 100, 8),
        "interval_status": interval_status(covered, total),
        "genomic_coordinates": _coordinate(str(row["chrom"]), interval),
        "missing_interval_coordinates": ";".join(_coordinate(str(row["chrom"]), gap) for gap in gaps),
        "_covered_fragments": covered_intervals,
        "_fast_coverage": fast_coverage,
    }


def _set_scope(rows: list[Row]) -> Row:
    intervals_by_chrom: dict[str, list[Interval]] = defaultdict(list)
    for row in rows:
        intervals_by_chrom[str(row["chrom"])].append((int(row["start"]), int(row["end"])))
    total = sum(
        end - start for intervals in intervals_by_chrom.values() for start, end in merge_intervals(intervals)
    )
    if any(row["_fast_coverage"] for row in rows):
        # GENCODE exon/CDS segments are non-overlapping within a transcript;
        # the BED union guarantees that each row's covered bp is unique.
        covered_bp = sum(int(row["covered_bp"]) for row in rows)
    else:
        covered_by_chrom: dict[str, list[Interval]] = defaultdict(list)
        for row in rows:
            covered_by_chrom[str(row["chrom"])].extend(row["_covered_fragments"])
        covered_bp = sum(
            end - start for intervals in covered_by_chrom.values() for start, end in merge_intervals(intervals)
        )
    scope = scope_status(covered_bp, total)
    all_complete = all(row["interval_status"] == "fully covered" for row in rows)
    absent = sum(row["interval_status"] == "absent" for row in rows)
    partial = sum(row["interval_status"] == "partially covered" for row in rows)
    first = rows[0]
    return {
        "gene_id": first["gene_id"],
        "gene_name": first["gene_name"],
        "transcript_id": first["transcript_id"],
        "mane_category": first["mane_category"],
        "feature": first["feature"],
        "total_bp": total,
        "covered_bp": covered_bp,
        "coverage_percentage": round(covered_bp / total * 100, 8) if total else 0.0,
        "scope_status": scope,
        "transcript_status": "fully complete" if all_complete else "incomplete",
        "fully_absent_interval_count": absent,
        "partially_covered_interval_count": partial,
        "feature_interval_count": len(rows),
        "missing_interval_count": absent,
    }


def _unique_plus_rows(rows: list[Row]) -> list[Row]:
    select_blocks: dict[tuple[str, str], list[Interval]] = defaultdict(list)
    for row in rows:
        if row["mane_category"] == "MANE_Select":
            select_blocks[(str(row["gene_id"]), str(row["feature"]))].append((int(row["start"]), int(row["end"])))
    unique: list[Row] = []
    for row in rows:
        if row["mane_category"] != "MANE_Plus_Clinical":
            continue
        key = (str(row["gene_id"]), str(row["feature"]))
        fragments = subtract_interval((int(row["start"]), int(row["end"])), select_blocks.get(key, []))
        for start, end in fragments:
            copy = dict(row)
            copy["mane_category"] = "MANE_Plus_Clinical"
            copy["start"], copy["end"] = start, end
            copy["region_type"] = "Plus Clinical unique region"
            unique.append(copy)
    # A Plus transcript may have overlapping source intervals.  Deduplicate
    # exact unique fragments so neither total nor covered bp is counted twice.
    dedup: dict[tuple[object, ...], Row] = {}
    for row in unique:
        key = (row["gene_id"], row["transcript_id"], row["feature"], row["start"], row["end"])
        dedup[key] = row
    return assign_biological_numbers(list(dedup.values()))


def compute_panel_feature_records(
    rows: list[Row], bed: dict[str, list[Interval]]
) -> tuple[list[Row], list[Row], list[Row]]:
    """Return interval detail, transcript summaries, and panel summaries."""
    detail: list[Row] = []
    full_sets = {
        "MANE_Select": "mane_select",
        "MANE_Plus_Clinical": "plus_clinical_full",
    }
    coverage = bedtools_coverage_lookup(rows, bed)
    for index, row in enumerate(rows):
        detail.append(_detail_row(
            row, bed, full_sets[str(row["mane_category"])], coverage_override=coverage[index]
        ))
    unique_rows = _unique_plus_rows(rows)
    unique_coverage = bedtools_coverage_lookup(unique_rows, bed)
    for index, row in enumerate(unique_rows):
        detail.append(_detail_row(
            row, bed, "plus_clinical_unique", coverage_override=unique_coverage[index]
        ))

    # Scope is assessed per transcript and feature using the union of its
    # annotation intervals, not the sum of overlapping annotation rows.
    transcript_records: list[Row] = []
    grouped: dict[tuple[str, str, str, str], list[Row]] = defaultdict(list)
    for row in detail:
        grouped[(str(row["analysis_set"]), str(row["gene_id"]), str(row["transcript_id"]), str(row["feature"]))].append(row)
    for key, group in grouped.items():
        summary = _set_scope(group)
        summary["analysis_set"] = key[0]
        transcript_records.append(summary)
        for row in group:
            row["scope_status"] = summary["scope_status"]
    return detail, transcript_records, build_panel_summaries(transcript_records, detail)


def _bucket(value: int) -> str:
    return "1" if value == 1 else "2" if value == 2 else "3_plus" if value >= 3 else "0"


def build_panel_summaries(transcripts: list[Row], detail: list[Row]) -> list[Row]:
    """Build the requested panel-level counts for each set and feature."""
    output: list[Row] = []
    sets = sorted({(str(row["analysis_set"]), str(row["feature"])) for row in transcripts})
    for analysis_set, feature in sets:
        group = [row for row in transcripts if row["analysis_set"] == analysis_set and row["feature"] == feature]
        scoped = [row for row in group if row["scope_status"] == "in scope (>=50%)"]
        candidate_genes = {str(row["gene_id"]) for row in group}
        scoped_genes = {str(row["gene_id"]) for row in scoped}
        detail_group = [row for row in detail if row["analysis_set"] == analysis_set and row["feature"] == feature]
        complete = [row for row in scoped if row["transcript_status"] == "fully complete"]
        incomplete = [row for row in scoped if row["transcript_status"] == "incomplete"]
        gene_group: dict[str, list[Row]] = defaultdict(list)
        for row in scoped:
            gene_group[str(row["gene_id"])].append(row)
        gene_absent = sum(any(row["fully_absent_interval_count"] > 0 for row in group_rows) for group_rows in gene_group.values())
        gene_partial = sum(any(row["partially_covered_interval_count"] > 0 for row in group_rows) for group_rows in gene_group.values())
        gene_missing = {gene: sum(int(row["missing_interval_count"]) for row in group_rows) for gene, group_rows in gene_group.items()}
        absent_tx = sum(row["fully_absent_interval_count"] > 0 for row in scoped)
        partial_tx = sum(row["partially_covered_interval_count"] > 0 for row in scoped)
        row: Row = {
            "analysis_set": analysis_set,
            "feature": feature,
            "candidate_transcript_count": len(group),
            "candidate_gene_count": len(candidate_genes),
            "analyzed_transcript_count": len(scoped),
            "analyzed_gene_count": len(scoped_genes),
            "excluded_transcript_below_50_count": sum(r["scope_status"] == "excluded (<50%)" for r in group),
            "excluded_gene_below_50_count": len(candidate_genes - scoped_genes),
            "fully_complete_transcript_count": len(complete),
            "fully_complete_transcript_percentage": round(len(complete) / len(scoped) * 100, 8) if scoped else 0.0,
            "incomplete_transcript_count": len(incomplete),
            "incomplete_transcript_percentage": round(len(incomplete) / len(scoped) * 100, 8) if scoped else 0.0,
            "fully_absent_exon_or_cds_transcript_count": int(absent_tx),
            "partially_covered_exon_or_cds_transcript_count": int(partial_tx),
            "fully_absent_exon_or_cds_gene_count": int(gene_absent),
            "partially_covered_exon_or_cds_gene_count": int(gene_partial),
            "missing_interval_1_transcript_count": sum(_bucket(int(r["missing_interval_count"])) == "1" for r in scoped),
            "missing_interval_2_transcript_count": sum(_bucket(int(r["missing_interval_count"])) == "2" for r in scoped),
            "missing_interval_3_plus_transcript_count": sum(_bucket(int(r["missing_interval_count"])) == "3_plus" for r in scoped),
            "missing_interval_1_gene_count": sum(_bucket(value) == "1" for value in gene_missing.values()),
            "missing_interval_2_gene_count": sum(_bucket(value) == "2" for value in gene_missing.values()),
            "missing_interval_3_plus_gene_count": sum(_bucket(value) == "3_plus" for value in gene_missing.values()),
            "fully_absent_interval_count": sum(int(r["fully_absent_interval_count"]) for r in scoped),
            "partially_covered_interval_count": sum(int(r["partially_covered_interval_count"]) for r in scoped),
            "total_bp": sum(int(r["total_bp"]) for r in scoped),
            "covered_bp": sum(int(r["covered_bp"]) for r in scoped),
            "bp_completeness_percentage": round(sum(int(r["covered_bp"]) for r in scoped) / sum(int(r["total_bp"]) for r in scoped) * 100, 8) if scoped else 0.0,
            "total_feature_interval_count": len(detail_group),
            "fully_covered_feature_interval_count": sum(r["interval_status"] == "fully covered" for r in detail_group),
            "partially_covered_feature_interval_count": sum(r["interval_status"] == "partially covered" for r in detail_group),
            "fully_absent_feature_interval_count": sum(r["interval_status"] == "absent" for r in detail_group),
        }
        output.append(row)
    return output
