"""Regression tests for integrated MANE zero-overlap classification."""

import polars as pl
import pytest

from src.REPORT.integrated_stats import _classify_risk


def _risk_row(
    *,
    cv_total: int = 0,
    cv_pct: float = 100.0,
    mane_total_cds: int = 1,
    mane_covered_cds: int = 0,
    mane_cds_pct: float = 0.0,
    mane_total_bp: int = 100,
    mane_covered_bp: int = 0,
    mane_bp_pct: float = 0.0,
) -> dict[str, object]:
    return {
        "gene": "TEST",
        "cv_total": cv_total,
        "cv_covered": round(cv_total * cv_pct / 100),
        "cv_uncovered": cv_total - round(cv_total * cv_pct / 100),
        "cv_pct": cv_pct,
        "mane_total_cds": mane_total_cds,
        "mane_covered_cds": mane_covered_cds,
        "mane_cds_pct": mane_cds_pct,
        "mane_total_bp": mane_total_bp,
        "mane_covered_bp": mane_covered_bp,
        "mane_bp_pct": mane_bp_pct,
    }


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (_risk_row(mane_total_cds=0, mane_total_bp=0), "No Data"),
        (_risk_row(), "No Data"),
        (_risk_row(cv_total=2, cv_pct=50, mane_covered_cds=0,
                   mane_cds_pct=0, mane_covered_bp=25, mane_bp_pct=25), "High Risk"),
        (_risk_row(mane_covered_cds=0, mane_cds_pct=0,
                   mane_covered_bp=25, mane_bp_pct=25), "CDS Gap"),
        (_risk_row(cv_total=2, cv_pct=50, mane_covered_cds=1,
                   mane_cds_pct=100, mane_covered_bp=100, mane_bp_pct=100), "Variant Gap"),
        (_risk_row(mane_covered_cds=1, mane_cds_pct=100,
                   mane_covered_bp=100, mane_bp_pct=100), "OK"),
        (_risk_row(mane_covered_cds=1, mane_cds_pct=100,
                   mane_covered_bp=100, mane_bp_pct=100), "OK"),
    ],
    ids=[
        "no-mane-annotation",
        "zero-bp-overlap",
        "partial-plus-clinvar-gap",
        "partial-without-clinvar-gap",
        "complete-plus-clinvar-gap",
        "complete-no-clinvar",
        "complete-mane-only",
    ],
)
def test_integrated_risk_uses_continuous_mane_bp_for_zero(row: dict[str, object], expected: str) -> None:
    result = _classify_risk(pl.DataFrame([row]))
    assert result["risk_class"].item() == expected


def test_threshold_change_does_not_turn_partial_overlap_into_no_data() -> None:
    sensitivity = _risk_row(
        mane_covered_cds=1, mane_cds_pct=100, mane_covered_bp=99, mane_bp_pct=99,
    )
    primary = _risk_row(
        mane_covered_cds=0, mane_cds_pct=0, mane_covered_bp=99, mane_bp_pct=99,
    )
    result = _classify_risk(pl.DataFrame([sensitivity, primary]))
    assert result["risk_class"].to_list() == ["OK", "CDS Gap"]


def test_integrated_category_counts_equal_denominator() -> None:
    rows = [
        _risk_row(mane_total_cds=0, mane_total_bp=0),
        _risk_row(mane_covered_bp=25, mane_bp_pct=25),
        _risk_row(cv_total=2, cv_pct=50, mane_covered_bp=25, mane_bp_pct=25),
        _risk_row(cv_total=2, cv_pct=50, mane_covered_cds=1,
                  mane_cds_pct=100, mane_covered_bp=100, mane_bp_pct=100),
        _risk_row(mane_covered_cds=1, mane_cds_pct=100,
                  mane_covered_bp=100, mane_bp_pct=100),
    ]
    result = _classify_risk(pl.DataFrame(rows))
    categories = result.group_by("risk_class").len()
    assert int(categories["len"].sum()) == len(rows)
