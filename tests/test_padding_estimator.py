"""Padding must describe outward extension, never missing reference bases."""

import shutil

import polars as pl
import pytest

from src.REPORT.padding_estimator import (
    compute_padding_estimates,
    interpret_padding,
    summarize_padding,
)


@pytest.fixture
def estimate(tmp_path):
    if shutil.which("bedtools") is None:
        pytest.skip("bedtools is required for padding-estimator integration tests")

    def run(start, end, *, reference_start=101, reference_end=200, minimum=30):
        bed = tmp_path / "panel.bed"
        bed.write_text(f"chr1\t{start}\t{end}\n")
        # Application reference rows are GTF 1-based inclusive, BED is half-open.
        reference = pl.DataFrame({
            "seqname": ["chr1"], "start": [reference_start], "end": [reference_end],
        })
        return compute_padding_estimates(reference, bed, min_region_bp=minimum)

    return run


@pytest.mark.parametrize("start,end,expected", [
    (90, 210, 10),       # Ten flanking bases at both boundaries.
    (110, 190, 0),      # Missing bases at both boundaries are not padding.
    (90, 190, 0),       # A right-hand deficit cancels bilateral padding.
    (110, 210, 0),      # Likewise for a left-hand deficit.
    (100, 200, 0),      # Exact reference boundaries.
    (100, 210, 0),      # One exact boundary: minimum flanking padding is zero.
    (90, 200, 0),
    (90, 225, 10),      # Retain the conservative smaller flanking extension.
])
def test_outward_padding_only(estimate, start, end, expected):
    assert estimate(start, end) == [expected]


def test_first_reference_base_is_an_overlap(estimate):
    assert estimate(100, 101) == [0]


@pytest.mark.parametrize("start,end", [(90, 100), (200, 210), (300, 310)])
def test_nonoverlapping_intervals_do_not_enter_summary(estimate, start, end):
    assert estimate(start, end) == []


def test_minimum_reference_length_uses_inclusive_gtf_coordinates(estimate):
    assert estimate(90, 140, reference_end=130) == [10]
    assert estimate(90, 140, reference_end=129) == []


def test_zero_padding_does_not_assert_complete_targets():
    # Partial and exact intervals can both have zero outward padding.
    interpretation = interpret_padding(summarize_padding([0, 0, 0]))
    assert "exact" not in interpretation["label"].lower()
