"""Hand-derived union counts; oracle uses integer base sets, not interval code."""

import polars as pl
import pytest

from src.REPORT.reference_coverage import (
    PanelUnion, measure_gene_reference, measure_normalized_features, select_gene_scope,
)


def reference(intervals):
    return pl.DataFrame({"gene_id": ["G"] * len(intervals),
                         "transcript_id": ["T"] * len(intervals),
                         "seqname": ["chr1"] * len(intervals),
                         "start": [a + 1 for a, _ in intervals],
                         "end": [b for _, b in intervals]})


@pytest.mark.parametrize("included,selected", [(499, False), (500, True), (501, True)])
def test_exact_gene_threshold_boundary(included, selected):
    actual = select_gene_scope(reference([(100, 1100)]), PanelUnion({"1": [(100, 100+included)]}), .5)
    assert actual["reference_total_bp"].to_list() == [1000]
    assert actual["raw_covered_bp"].to_list() == [included]
    assert actual["gene_selected"].to_list() == [selected]


def test_small_complete_feature_does_not_select_ten_percent_gene():
    actual = select_gene_scope(reference([(100, 200), (1000, 1900)]),
                               PanelUnion({"chr1": [(100, 200), (100, 200)]}), .5)
    assert actual["reference_total_bp"].item() == 1000
    assert actual["raw_covered_bp"].item() == 100
    assert actual["gene_selected"].item() is False


def test_sixty_percent_gene_keeps_both_features_partial():
    ref = reference([(100, 600), (1000, 1500)])
    raw = PanelUnion({"chr1": [(100, 400), (1000, 1300)]})
    selected = select_gene_scope(ref, raw, .5)
    assert selected["raw_covered_bp"].item() == 600
    assert selected["gene_selected"].item() is True
    # Explicit supplied N only; this test does not define raw -> N generation.
    measured = measure_normalized_features(ref, raw)
    assert measured["covered_bp"].to_list() == [300, 300]
    assert measured["total_len"].to_list() == [500, 500]
    assert measured["feature_status"].to_list() == ["partial", "partial"]
    assert measured["covered"].to_list() == [False, False]


def test_normalized_numerator_and_original_feature_denominator():
    ref = reference([(100, 300)])
    # F = 200 bases. Explicit N covers 80 of them and extends outside F.
    normalized = PanelUnion({"chr1": [(80, 180), (90, 170)]})
    actual = measure_normalized_features(ref, normalized)
    assert actual["total_len"].item() == 200
    assert actual["covered_bp"].item() == 80
    assert actual["fraction"].item() == .4
    # With a different supplied N covering all of F, bp remains 200/200,
    # even though N contains 240 bases. No 240-bp reference denominator.
    complete = measure_normalized_features(ref, PanelUnion({"1": [(80, 320)]}))
    assert complete["covered_bp"].item() == complete["total_len"].item() == 200


def test_duplicate_overlapping_reference_rows_use_union_denominator():
    ref = reference([(100, 300), (100, 300), (200, 400)])
    panel = PanelUnion({"1": [(90, 250), (200, 320)]})
    actual = measure_gene_reference(ref, panel)
    reference_bases = set(range(100, 300)) | set(range(200, 400))
    panel_bases = set(range(90, 250)) | set(range(200, 320))
    assert actual["reference_total_bp"].item() == len(reference_bases) == 300
    assert actual["panel_covered_bp"].item() == len(reference_bases & panel_bases) == 220


def test_prevents_mixing_unselected_transcript_into_gene_reference():
    ref = reference([(0, 1000), (2000, 3000)]).with_columns(pl.Series("transcript_id", ["MANE", "ALT"]))
    with pytest.raises(ValueError, match="exactly one chosen transcript"):
        select_gene_scope(ref, PanelUnion({"1": [(0, 600)]}), .5)
    selected = select_gene_scope(ref.filter(pl.col("transcript_id") == "MANE"),
                                 PanelUnion({"1": [(0, 600)]}), .5)
    assert selected["reference_total_bp"].item() == 1000
    assert selected["raw_covered_bp"].item() == 600
    assert selected["gene_selected"].item() is True


def test_empty_reference_keeps_explicit_schemas():
    ref = reference([(1, 2)]).head(0)
    assert select_gene_scope(ref, PanelUnion({}), .5).is_empty()
    actual = measure_normalized_features(ref, PanelUnion({}))
    assert actual.is_empty()
    assert actual.schema["covered"] == pl.Boolean


def test_full_transcript_reference_does_not_imply_full_normalized_panel():
    # BOTH exons remain in the unpadded transcript denominator.
    ref = reference([(100, 700), (1000, 1400)])
    scope = select_gene_scope(ref, PanelUnion({"1": [(100, 700)]}), .5)
    assert scope["gene_selected"].item() is True
    # Supply a normalized panel with only the first target represented.
    # This test verifies measurement, not the raw -> normalized operator.
    normalized = PanelUnion({"1": [(80, 720)]})
    features = measure_normalized_features(ref, normalized)
    assert features["total_len"].to_list() == [600, 400]
    assert features["covered_bp"].to_list() == [600, 0]
    assert features["feature_status"].to_list() == ["complete", "absent"]
    gene = measure_gene_reference(ref, normalized)
    assert gene["reference_total_bp"].item() == 1000
    assert gene["panel_covered_bp"].item() == 600
    assert gene["reference_fraction"].item() == .6
