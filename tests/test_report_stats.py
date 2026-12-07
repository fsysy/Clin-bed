"""stats 모듈 단위 테스트."""

import polars as pl
import pytest

from src.REPORT.stats import (
    compute_chromosome_coverage,
    compute_clnrevstat_coverage,
    compute_coverage_summary,
    compute_gene_coverage,
    compute_variant_type_coverage,
)


@pytest.fixture()
def sample_df() -> pl.DataFrame:
    return pl.DataFrame({
        "CHROM": ["chr1", "chr1", "chr1", "chr2", "chr2", "chrX"],
        "POS": [100, 200, 300, 400, 500, 600],
        "REF": ["A", "C", "G", "T", "AA", "G"],
        "ALT": ["G", "T", "A", "C", "TT", "A"],
        "GENE": ["BRCA1", "BRCA1", "TP53", "EGFR", "EGFR", "AR"],
        "CLNSIG": ["Pathogenic"] * 6,
        "CLNREVSTAT": [
            "reviewed_by_expert_panel",
            "criteria_provided,_multiple_submitters,_no_conflicts",
            "reviewed_by_expert_panel",
            "practice_guideline",
            "criteria_provided,_multiple_submitters,_no_conflicts",
            "reviewed_by_expert_panel",
        ],
        "CLNVC": [
            "single_nucleotide_variant",
            "single_nucleotide_variant",
            "single_nucleotide_variant",
            "single_nucleotide_variant",
            "Deletion",
            "single_nucleotide_variant",
        ],
        "covered": [True, True, False, True, False, True],
    })


class TestComputeCoverageSummary:
    def test_basic_counts(self, sample_df: pl.DataFrame) -> None:
        result = compute_coverage_summary(sample_df)
        assert result["total"] == 6
        assert result["covered"] == 4
        assert result["uncovered"] == 2
        assert result["coverage_pct"] == pytest.approx(66.67, abs=0.01)

    def test_empty_df(self) -> None:
        empty = pl.DataFrame({"covered": pl.Series([], dtype=pl.Boolean)})
        result = compute_coverage_summary(empty)
        assert result["total"] == 0
        assert result["coverage_pct"] == 0.0


class TestComputeGeneCoverage:
    def test_gene_breakdown(self, sample_df: pl.DataFrame) -> None:
        result = compute_gene_coverage(sample_df)
        assert "GENE" in result.columns
        assert "total" in result.columns
        assert "coverage_pct" in result.columns
        assert result.height == 4

    def test_brca1_stats(self, sample_df: pl.DataFrame) -> None:
        result = compute_gene_coverage(sample_df)
        brca1 = result.filter(pl.col("GENE") == "BRCA1")
        assert brca1["total"].item() == 2
        assert brca1["covered"].item() == 2
        assert brca1["coverage_pct"].item() == 100.0


class TestComputeChromosomeCoverage:
    def test_chromosome_breakdown(self, sample_df: pl.DataFrame) -> None:
        result = compute_chromosome_coverage(sample_df)
        assert result.height == 3
        chroms = result["CHROM"].to_list()
        assert "chr1" in chroms
        assert "chr2" in chroms
        assert "chrX" in chroms

    def test_chromosome_sort_order(self, sample_df: pl.DataFrame) -> None:
        result = compute_chromosome_coverage(sample_df)
        chroms = result["CHROM"].to_list()
        assert chroms.index("chr1") < chroms.index("chr2")
        assert chroms.index("chr2") < chroms.index("chrX")


class TestComputeVariantTypeCoverage:
    def test_variant_type_breakdown(self, sample_df: pl.DataFrame) -> None:
        result = compute_variant_type_coverage(sample_df)
        assert result.height == 2
        types = result["CLNVC"].to_list()
        assert "single_nucleotide_variant" in types
        assert "Deletion" in types


class TestComputeClnrevstatCoverage:
    def test_revstat_breakdown(self, sample_df: pl.DataFrame) -> None:
        result = compute_clnrevstat_coverage(sample_df)
        assert result.height == 3
        assert "CLNREVSTAT" in result.columns
