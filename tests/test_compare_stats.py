"""compare_stats module unit tests."""

import polars as pl
import pytest

from src.REPORT.compare_stats import (
    _build_overlap_result,
    _variant_key,
    compute_gene_comparison,
    compute_gene_overlap_sets,
    compute_panel_ranking,
    compute_unique_missing,
    compute_variant_overlap_sets,
)


def _make_clinvar_df(covered_flags: list[bool]) -> pl.DataFrame:
    """Build a minimal ClinVar-like DataFrame with variant columns."""
    return pl.DataFrame({
        "CHROM": ["chr1"] * len(covered_flags),
        "POS": list(range(100, 100 + len(covered_flags))),
        "REF": ["A"] * len(covered_flags),
        "ALT": ["T"] * len(covered_flags),
        "GENE": ["GENE_A"] * len(covered_flags),
        "covered": covered_flags,
    })


def _make_mane_cds_df(
    genes: list[str],
    covered_flags: list[bool],
) -> pl.DataFrame:
    """Build a minimal MANE CDS-like DataFrame."""
    return pl.DataFrame({
        "gene_name": genes,
        "transcript_id": [f"ENST{i:04d}" for i in range(len(genes))],
        "top_tag": ["MANE_Select"] * len(genes),
        "covered": covered_flags,
        "total_len": [100] * len(genes),
        "covered_bp": [100 if c else 0 for c in covered_flags],
        "fraction": [1.0 if c else 0.0 for c in covered_flags],
    })


class TestVariantKey:
    def test_basic(self) -> None:
        row = {"CHROM": "chr1", "POS": 12345, "REF": "A", "ALT": "G"}
        assert _variant_key(row) == "chr1:12345:A>G"


class TestBuildOverlapResult:
    def test_two_sets(self) -> None:
        sets = [{"a", "b", "c"}, {"b", "c", "d"}]
        result = _build_overlap_result(["A", "B"], sets, 4)

        assert result["sizes"] == [3, 3]
        assert result["ab"] == 2
        assert result["a_only"] == 1
        assert result["b_only"] == 1

    def test_three_sets(self) -> None:
        sets = [{"a", "b"}, {"b", "c"}, {"a", "c"}]
        result = _build_overlap_result(["A", "B", "C"], sets, 3)

        assert result["abc"] == 0
        assert result["ab_only"] == 1
        assert result["ac_only"] == 1
        assert result["bc_only"] == 1
        assert result["a_only"] == 0
        assert result["b_only"] == 0
        assert result["c_only"] == 0

    def test_empty_sets(self) -> None:
        result = _build_overlap_result(["A", "B"], [set(), set()], 0)
        assert result["ab"] == 0
        assert result["a_only"] == 0
        assert result["b_only"] == 0


class TestComputeVariantOverlapSets:
    def test_partial_overlap(self) -> None:
        df_a = _make_clinvar_df([True, True, False, False])
        df_b = _make_clinvar_df([True, False, True, False])

        result = compute_variant_overlap_sets(["A", "B"], [df_a, df_b])

        assert result["sizes"][0] == 2
        assert result["sizes"][1] == 2
        assert result["ab"] == 1
        assert result["a_only"] == 1
        assert result["b_only"] == 1

    def test_all_covered(self) -> None:
        df_a = _make_clinvar_df([True, True])
        df_b = _make_clinvar_df([True, True])

        result = compute_variant_overlap_sets(["A", "B"], [df_a, df_b])
        assert result["ab"] == 2
        assert result["a_only"] == 0
        assert result["b_only"] == 0


class TestComputeGeneOverlapSets:
    def test_basic(self) -> None:
        df_a = _make_mane_cds_df(
            ["BRCA1", "BRCA1", "TP53"], [True, True, True]
        )
        df_b = _make_mane_cds_df(
            ["BRCA1", "BRCA1", "TP53"], [True, False, True]
        )

        result = compute_gene_overlap_sets(["A", "B"], [df_a, df_b])
        assert "BRCA1" in result["sets"][0]
        assert "BRCA1" not in result["sets"][1]
        assert "TP53" in result["sets"][0]
        assert "TP53" in result["sets"][1]

    def test_empty_df(self) -> None:
        empty = pl.DataFrame(schema={
            "gene_name": pl.Utf8,
            "transcript_id": pl.Utf8,
            "top_tag": pl.Utf8,
            "covered": pl.Boolean,
        })
        result = compute_gene_overlap_sets(["A", "B"], [empty, empty])
        assert result["sizes"] == [0, 0]


class TestComputePanelRanking:
    def test_ranking_order(self) -> None:
        summaries = [
            {"cv_all_pct": 90.0, "mane_cds_pct": 95.0, "mane_avg_bp_pct": 92.0,
             "total_genes": 100, "high_risk": 5, "ok_count": 90},
            {"cv_all_pct": 98.0, "mane_cds_pct": 99.0, "mane_avg_bp_pct": 98.0,
             "total_genes": 100, "high_risk": 1, "ok_count": 98},
        ]
        ranking = compute_panel_ranking(["Low", "High"], summaries)

        assert ranking["panel"].to_list()[0] == "High"
        assert ranking["rank"].to_list()[0] == 1

    def test_composite_score(self) -> None:
        summaries = [
            {"cv_all_pct": 100.0, "mane_cds_pct": 100.0, "mane_avg_bp_pct": 100.0,
             "total_genes": 50, "high_risk": 0, "ok_count": 50},
        ]
        ranking = compute_panel_ranking(["Perfect"], summaries)
        assert ranking["composite_score"].item() == 100.0

    def test_custom_composite_weights(self) -> None:
        summaries = [
            {"cv_all_pct": 100.0, "mane_cds_pct": 50.0, "mane_avg_bp_pct": 0.0},
        ]
        ranking = compute_panel_ranking(
            ["Custom"],
            summaries,
            {"cv_all_pct": 0.5, "mane_cds_pct": 0.5, "mane_avg_bp_pct": 0.0},
        )
        assert ranking["composite_score"].item() == 75.0

    def test_invalid_composite_weights(self) -> None:
        with pytest.raises(ValueError, match="sum to 1.0"):
            compute_panel_ranking(
                ["Invalid"],
                [{"cv_all_pct": 100.0}],
                {"cv_all_pct": 0.4, "mane_cds_pct": 0.4, "mane_avg_bp_pct": 0.4},
            )


class TestComputeGeneComparison:
    def test_basic_comparison(self) -> None:
        merged_a = pl.DataFrame({
            "gene": ["BRCA1", "TP53"],
            "cv_pct": [50.0, 100.0],
            "mane_cds_pct": [80.0, 100.0],
            "risk_class": ["High Risk", "OK"],
        })
        merged_b = pl.DataFrame({
            "gene": ["BRCA1", "EGFR"],
            "cv_pct": [100.0, 0.0],
            "mane_cds_pct": [100.0, 50.0],
            "risk_class": ["OK", "CDS Gap"],
        })

        result = compute_gene_comparison(["A", "B"], [merged_a, merged_b])

        assert "gene" in result.columns
        assert "A_cv_pct" in result.columns
        assert "B_cv_pct" in result.columns
        assert result.height == 3

        brca1 = result.filter(pl.col("gene") == "BRCA1")
        assert brca1["A_cv_pct"].item() == 50.0
        assert brca1["B_cv_pct"].item() == 100.0

    def test_missing_gene_filled_with_defaults(self) -> None:
        merged_a = pl.DataFrame({
            "gene": ["BRCA1"],
            "cv_pct": [50.0],
            "mane_cds_pct": [80.0],
            "risk_class": ["High Risk"],
        })
        merged_b = pl.DataFrame({
            "gene": ["TP53"],
            "cv_pct": [100.0],
            "mane_cds_pct": [100.0],
            "risk_class": ["OK"],
        })

        result = compute_gene_comparison(["A", "B"], [merged_a, merged_b])
        tp53_a = result.filter(pl.col("gene") == "TP53")
        assert tp53_a["A_cv_pct"].item() == 0.0
        assert tp53_a["A_risk"].item() == "No Data"


class TestComputeUniqueMissing:
    def test_unique_missing_variants(self) -> None:
        df_a = _make_clinvar_df([True, True, True])
        df_b = _make_clinvar_df([True, True, False])

        mane_a = {"representative_cds_df": _make_mane_cds_df(["A", "B"], [True, True])}
        mane_b = {"representative_cds_df": _make_mane_cds_df(["A", "B"], [True, True])}

        result = compute_unique_missing(["A", "B"], [df_a, df_b], [mane_a, mane_b])

        assert result["A"]["unique_missing_variant_count"] == 0
        assert result["B"]["unique_missing_variant_count"] == 1

    def test_no_unique_missing(self) -> None:
        df_a = _make_clinvar_df([True, True])
        df_b = _make_clinvar_df([True, True])

        mane_a = {"representative_cds_df": _make_mane_cds_df(["A"], [True])}
        mane_b = {"representative_cds_df": _make_mane_cds_df(["A"], [True])}

        result = compute_unique_missing(["A", "B"], [df_a, df_b], [mane_a, mane_b])
        assert result["A"]["unique_missing_variant_count"] == 0
        assert result["B"]["unique_missing_variant_count"] == 0
