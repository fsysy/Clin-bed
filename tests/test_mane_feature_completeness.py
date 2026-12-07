"""Tests for the isolated 2026-08-31 MANE feature-completeness endpoint."""

from pathlib import Path

from src.REPORT.mane_feature_completeness import (
    assign_biological_numbers,
    classify_exon_region,
    compute_panel_feature_records,
    interval_status,
    load_bed_union,
    merge_intervals,
    scope_status,
    subtract_interval,
)


def _row(gene: str, transcript: str, feature: str, start: int, end: int, strand: str = "+") -> dict[str, object]:
    return {
        "gene_id": gene,
        "gene_name": gene,
        "transcript_id": transcript,
        "mane_category": "MANE_Select",
        "feature": feature,
        "chrom": "chr1",
        "start": start,
        "end": end,
        "strand": strand,
        "tags": ["MANE_Select"],
        "feature_number": 1,
        "region_type": "coding" if feature == "CDS" else "coding",
    }


def test_exact_50_is_in_scope_and_just_below_is_excluded() -> None:
    assert scope_status(50, 100) == "in scope (>=50%)"
    assert scope_status(49, 100) == "excluded (<50%)"
    assert interval_status(100, 100) == "fully covered"
    assert interval_status(1, 100) == "partially covered"
    assert interval_status(0, 100) == "absent"

    rows = [_row("G1", "T1", "exon", 0, 100)]
    detail, transcripts, summaries = compute_panel_feature_records(rows, {"chr1": [(0, 50)]})
    assert detail[0]["scope_status"] == "in scope (>=50%)"
    assert transcripts[0]["scope_status"] == "in scope (>=50%)"
    assert summaries[0]["analyzed_transcript_count"] == 1

    detail, transcripts, summaries = compute_panel_feature_records(rows, {"chr1": [(0, 49)]})
    assert detail[0]["scope_status"] == "excluded (<50%)"
    assert transcripts[0]["scope_status"] == "excluded (<50%)"
    assert summaries[0]["excluded_transcript_below_50_count"] == 1
    assert summaries[0]["analyzed_transcript_count"] == 0


def test_overlapping_bed_intervals_are_unioned(tmp_path: Path) -> None:
    bed = tmp_path / "overlap.bed"
    bed.write_text("chr1\t0\t50\nchr1\t25\t75\n", encoding="utf-8")
    union, _ = load_bed_union(bed)
    assert union == {"chr1": [(0, 75)]}
    rows = [_row("G1", "T1", "exon", 0, 100)]
    detail, _, _ = compute_panel_feature_records(rows, union)
    assert detail[0]["covered_bp"] == 75
    assert detail[0]["missing_interval_coordinates"] == "chr1:76-100"


def test_minus_strand_uses_biological_feature_order() -> None:
    rows = [
        _row("G1", "T1", "exon", 100, 200, "-"),
        _row("G1", "T1", "exon", 300, 400, "-"),
        _row("G1", "T1", "CDS", 120, 180, "-"),
        _row("G1", "T1", "CDS", 320, 380, "-"),
    ]
    numbered = assign_biological_numbers(rows)
    exon = [row for row in numbered if row["feature"] == "exon"]
    cds = [row for row in numbered if row["feature"] == "CDS"]
    assert [(row["start"], row["feature_number"]) for row in exon] == [(300, 1), (100, 2)]
    assert [(row["start"], row["feature_number"]) for row in cds] == [(320, 1), (120, 2)]


def test_region_types_and_plus_unique_subtraction() -> None:
    cds = [_row("G1", "T1", "CDS", 150, 200)]
    assert classify_exon_region(_row("G1", "T1", "exon", 100, 200), cds) == "mixed UTR/coding exon"
    assert classify_exon_region(_row("G1", "T1", "exon", 50, 100), cds) == "5' UTR"
    assert classify_exon_region(_row("G1", "T1", "exon", 200, 250), cds) == "3' UTR"
    assert classify_exon_region(_row("G2", "T2", "exon", 50, 100), []) == "non-coding exon"

    select = _row("G1", "TS", "exon", 100, 200)
    plus = _row("G1", "TP", "exon", 150, 250)
    plus["mane_category"] = "MANE_Plus_Clinical"
    rows = [select, plus]
    detail, transcripts, summaries = compute_panel_feature_records(rows, {"chr1": [(200, 250)]})
    unique = [row for row in detail if row["analysis_set"] == "plus_clinical_unique"]
    assert [(row["start"], row["end"]) for row in unique] == [(200, 250)]
    assert unique[0]["covered_bp"] == 50
    unique_tx = [row for row in transcripts if row["analysis_set"] == "plus_clinical_unique"]
    assert unique_tx[0]["scope_status"] == "in scope (>=50%)"
    unique_summary = [row for row in summaries if row["analysis_set"] == "plus_clinical_unique"]
    assert unique_summary[0]["bp_completeness_percentage"] == 100.0


def test_interval_helpers_merge_and_subtract() -> None:
    assert merge_intervals([(0, 10), (5, 20), (20, 25)]) == [(0, 25)]
    assert subtract_interval((0, 100), [(20, 40), (35, 60)]) == [(0, 20), (60, 100)]
