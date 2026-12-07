"""integrated_stats module unit tests."""

import polars as pl
import pytest

from src.REPORT.integrated_stats import (
    _merge_intervals,
    compute_cv_all_stats,
    compute_clinvar_gene_stats,
    compute_integrated_summary,
    compute_mane_gene_stats,
    get_risk_genes,
    merge_gene_stats,
    merge_gene_stats_mane_only,
)


def _sample_clinvar_df() -> pl.DataFrame:
    return pl.DataFrame({
        "GENE": ["BRCA1", "BRCA1", "TP53", "MLH1", "MLH1"],
        "covered": [True, False, True, True, True],
    })


def _sample_mane_cds_df() -> pl.DataFrame:
    return pl.DataFrame({
        "gene_name": ["BRCA1", "BRCA1", "TP53", "EGFR", "EGFR"],
        "transcript_id": ["ENST001", "ENST001", "ENST002", "ENST003", "ENST003"],
        "top_tag": ["MANE_Select", "MANE_Select", "MANE_Select", "MANE_Plus_Clinical", "MANE_Plus_Clinical"],
        "covered": [True, False, True, False, False],
        "total_len": [100, 80, 120, 60, 40],
        "covered_bp": [100, 40, 120, 0, 0],
    })


class TestComputeCvAllStats:
    def test_basic_all(self) -> None:
        df = pl.DataFrame({
            "CHROM": ["chr1", "chr1", "chr1"],
            "POS": [100, 200, 300],
            "REF": ["A", "A", "A"],
            "ALT": ["T", "T", "T"],
            "covered": [True, True, False],
        })
        result = compute_cv_all_stats(df)
        assert result["cv_all_total"] == 3
        assert result["cv_all_covered"] == 2
        assert result["cv_all_pct"] == pytest.approx(66.67)

    def test_strict_with_clnrevstat(self) -> None:
        df = pl.DataFrame({
            "covered": [True, True, False, True],
            "CLNREVSTAT": [
                "criteria_provided,_multiple_submitters,_no_conflicts",
                "criteria_provided,_single_submitter",
                "criteria_provided,_single_submitter",
                "reviewed_by_expert_panel",
            ],
        })
        result = compute_cv_all_stats(df)
        assert result["cv_all_total"] == 4
        assert result["cv_strict_total"] == 2
        assert result["cv_strict_covered"] == 2
        assert result["cv_strict_pct"] == 100.0
        assert result["cv_ss_count"] == 2

    def test_no_clnrevstat_skips_strict(self) -> None:
        df = pl.DataFrame({"covered": [True, False]})
        result = compute_cv_all_stats(df)
        assert "cv_strict_pct" not in result
        assert result["cv_all_total"] == 2

    def test_empty_df(self) -> None:
        df = pl.DataFrame({"covered": []}, schema={"covered": pl.Boolean})
        result = compute_cv_all_stats(df)
        assert result["cv_all_total"] == 0
        assert result["cv_all_pct"] == 0.0


class TestComputeClinvarGeneStats:
    def test_multi_gene_variant_is_counted_for_each_gene(self) -> None:
        df = pl.DataFrame({
            "GENE": ["GENE1"],
            "GENEINFO": ["GENE1:1|GENE2:2"],
            "covered": [False],
        })

        result = compute_clinvar_gene_stats(df)

        assert result["gene"].to_list() == ["GENE1", "GENE2"]
        assert result["cv_uncovered"].to_list() == [1, 1]

    def test_basic(self) -> None:
        stats = compute_clinvar_gene_stats(_sample_clinvar_df())
        assert stats.height == 3
        brca1 = stats.filter(pl.col("gene") == "BRCA1")
        assert brca1["cv_total"].item() == 2
        assert brca1["cv_covered"].item() == 1
        assert brca1["cv_pct"].item() == 50.0

    def test_empty_df(self) -> None:
        empty = pl.DataFrame({"GENE": [], "covered": []}, schema={"GENE": pl.Utf8, "covered": pl.Boolean})
        stats = compute_clinvar_gene_stats(empty)
        assert stats.is_empty()

    def test_all_covered(self) -> None:
        df = pl.DataFrame({"GENE": ["A", "A"], "covered": [True, True]})
        stats = compute_clinvar_gene_stats(df)
        assert stats["cv_pct"].item() == 100.0
        assert stats["cv_uncovered"].item() == 0


class TestComputeManeGeneStats:
    def test_with_bp(self) -> None:
        stats = compute_mane_gene_stats(_sample_mane_cds_df())
        assert stats.height == 3

        brca1 = stats.filter(pl.col("gene") == "BRCA1")
        assert brca1["mane_total_cds"].item() == 2
        assert brca1["mane_covered_cds"].item() == 1
        assert brca1["mane_bp_pct"].item() == 77.78

    def test_empty_df(self) -> None:
        empty = pl.DataFrame(schema={
            "gene_name": pl.Utf8, "transcript_id": pl.Utf8,
            "top_tag": pl.Utf8, "covered": pl.Boolean,
        })
        stats = compute_mane_gene_stats(empty)
        assert stats.is_empty()


class TestMergeGeneStats:
    def test_merge_full_outer(self) -> None:
        cv_stats = compute_clinvar_gene_stats(_sample_clinvar_df())
        mane_stats = compute_mane_gene_stats(_sample_mane_cds_df())
        merged = merge_gene_stats(cv_stats, mane_stats)

        gene_set = set(merged["gene"].to_list())
        assert "BRCA1" in gene_set
        assert "MLH1" in gene_set
        assert "EGFR" in gene_set

    def test_risk_classification(self) -> None:
        cv_stats = compute_clinvar_gene_stats(_sample_clinvar_df())
        mane_stats = compute_mane_gene_stats(_sample_mane_cds_df())
        merged = merge_gene_stats(cv_stats, mane_stats)

        brca1 = merged.filter(pl.col("gene") == "BRCA1")
        assert brca1["risk_class"].item() == "High Risk"

        mlh1 = merged.filter(pl.col("gene") == "MLH1")
        assert mlh1["risk_class"].item() == "OK"

        tp53 = merged.filter(pl.col("gene") == "TP53")
        assert tp53["risk_class"].item() == "OK"

        egfr = merged.filter(pl.col("gene") == "EGFR")
        assert egfr["risk_class"].item() == "No Data"

    def test_null_fill(self) -> None:
        cv_stats = compute_clinvar_gene_stats(_sample_clinvar_df())
        mane_stats = compute_mane_gene_stats(_sample_mane_cds_df())
        merged = merge_gene_stats(cv_stats, mane_stats)

        egfr = merged.filter(pl.col("gene") == "EGFR")
        assert egfr["cv_total"].item() == 0
        assert egfr["cv_pct"].item() == 0.0


class TestIntegratedSummary:
    def test_basic_summary(self) -> None:
        cv_stats = compute_clinvar_gene_stats(_sample_clinvar_df())
        mane_stats = compute_mane_gene_stats(_sample_mane_cds_df())
        merged = merge_gene_stats(cv_stats, mane_stats)
        summary = compute_integrated_summary(merged)

        assert summary["total_genes"] == 4
        assert summary["high_risk"] == 1
        assert summary["ok_count"] == 2
        assert summary["cds_gap"] == 0
        assert summary["no_data"] == 1
        assert summary["cv_total_variants"] > 0
        assert summary["mane_total_cds"] > 0

    def test_mane_avg_bp_pct_is_bp_weighted(self) -> None:
        """mane_avg_bp_pct should use sum(covered_bp)/sum(total_bp), not gene mean."""
        # Gene A: 10/1000 bp covered (1%) — large gene, pulls down weighted avg
        # Gene B: 90/100 bp covered (90%) — small gene
        # Unweighted gene mean: (1 + 90) / 2 = 45.5%
        # BP-weighted: (10 + 90) / (1000 + 100) = 100/1100 ≈ 9.09%
        merged = pl.DataFrame({
            "gene": ["A", "B"],
            "mane_total_cds": pl.Series([10, 1], dtype=pl.UInt32),
            "mane_covered_cds": pl.Series([10, 1], dtype=pl.UInt32),
            "mane_cds_pct": [100.0, 100.0],
            "mane_total_bp": pl.Series([1000, 100], dtype=pl.Int64),
            "mane_covered_bp": pl.Series([10, 90], dtype=pl.Int64),
            "mane_bp_pct": [1.0, 90.0],
            "cv_total": pl.Series([0, 0], dtype=pl.UInt32),
            "cv_covered": pl.Series([0, 0], dtype=pl.UInt32),
            "cv_uncovered": pl.Series([0, 0], dtype=pl.UInt32),
            "cv_pct": [0.0, 0.0],
            "risk_class": ["OK", "OK"],
        })
        summary = compute_integrated_summary(merged)
        expected = round(100 / 1100 * 100, 2)
        assert summary["mane_avg_bp_pct"] == pytest.approx(expected, abs=0.01)


class TestGetRiskGenes:
    def test_filters_ok_and_nodata(self) -> None:
        cv_stats = compute_clinvar_gene_stats(_sample_clinvar_df())
        mane_stats = compute_mane_gene_stats(_sample_mane_cds_df())
        merged = merge_gene_stats(cv_stats, mane_stats)
        risk = get_risk_genes(merged)

        risk_genes = set(risk["gene"].to_list())
        assert "BRCA1" in risk_genes
        assert "EGFR" not in risk_genes
        assert "MLH1" not in risk_genes
        assert "TP53" not in risk_genes

    def test_sort_order(self) -> None:
        cv_stats = compute_clinvar_gene_stats(_sample_clinvar_df())
        mane_stats = compute_mane_gene_stats(_sample_mane_cds_df())
        merged = merge_gene_stats(cv_stats, mane_stats)
        risk = get_risk_genes(merged)

        classes = risk["risk_class"].to_list()
        assert len(classes) >= 1
        assert classes[0] == "High Risk"


class TestMergeIntervals:
    def test_no_overlap(self) -> None:
        result = _merge_intervals([(10, 20), (30, 40)])
        assert result == [(10, 20), (30, 40)]

    def test_overlap(self) -> None:
        result = _merge_intervals([(10, 25), (20, 40)])
        assert result == [(10, 40)]

    def test_adjacent(self) -> None:
        result = _merge_intervals([(10, 20), (20, 30)])
        assert result == [(10, 30)]

    def test_contained(self) -> None:
        result = _merge_intervals([(10, 50), (20, 30)])
        assert result == [(10, 50)]

    def test_unsorted_input(self) -> None:
        result = _merge_intervals([(30, 40), (10, 20)])
        assert result == [(10, 20), (30, 40)]

    def test_empty(self) -> None:
        assert _merge_intervals([]) == []

    def test_single(self) -> None:
        assert _merge_intervals([(10, 20)]) == [(10, 20)]

    def test_multiple_overlaps(self) -> None:
        result = _merge_intervals([(1, 5), (3, 8), (7, 12), (20, 25)])
        assert result == [(1, 12), (20, 25)]


class TestMergeGeneStatsManeOnly:
    def test_excludes_non_mane_genes(self) -> None:
        cv_stats = compute_clinvar_gene_stats(_sample_clinvar_df())
        mane_stats = compute_mane_gene_stats(_sample_mane_cds_df())

        merged, excluded = merge_gene_stats_mane_only(cv_stats, mane_stats)
        gene_set = set(merged["gene"].to_list())

        assert "BRCA1" in gene_set
        assert "EGFR" in gene_set
        assert "TP53" in gene_set
        assert "MLH1" not in gene_set
        assert excluded == 1

    def test_empty_mane(self) -> None:
        cv_stats = compute_clinvar_gene_stats(_sample_clinvar_df())
        empty_mane = pl.DataFrame(schema={
            "gene": pl.Utf8,
            "mane_total_cds": pl.UInt32,
            "mane_covered_cds": pl.UInt32,
            "mane_cds_pct": pl.Float64,
            "mane_total_bp": pl.Int64,
            "mane_covered_bp": pl.Int64,
            "mane_bp_pct": pl.Float64,
        })
        merged, excluded = merge_gene_stats_mane_only(cv_stats, empty_mane)
        assert merged.is_empty()
        assert excluded == 3
