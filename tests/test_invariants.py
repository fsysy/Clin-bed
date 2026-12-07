"""Invariant property tests for clin_bed pipeline metrics and BED normalization."""

from pathlib import Path
import polars as pl
import pandas as pd
import pytest

from src.REPORT.integrated_stats import (
    compute_cv_all_stats,
    compute_clinvar_gene_stats,
    compute_mane_gene_stats,
    compute_integrated_summary,
    merge_gene_stats,
    _merge_intervals,
)
from src.REPORT.acmg_sf import (
    compute_sf_clinvar_gene_stats,
    compute_sf_mane_gene_stats,
    merge_sf_gene_stats,
    compute_sf_summary,
)
from src.REPORT.mane_coverage import normalize_panel_bed


class TestPercentageInvariants:
    """All computed percentage metrics must strictly lie within [0.0, 100.0]."""

    @pytest.mark.parametrize(
        "covered,total",
        [
            (0, 10),
            (5, 10),
            (10, 10),
            (0, 0),
            (100, 100),
        ],
    )
    def test_cv_all_pct_range(self, covered: int, total: int) -> None:
        df = pl.DataFrame({
            "covered": [True] * covered + [False] * (total - covered),
        }) if total > 0 else pl.DataFrame({"covered": []}, schema={"covered": pl.Boolean})
        res = compute_cv_all_stats(df)
        assert 0.0 <= res["cv_all_pct"] <= 100.0
        if "cv_strict_pct" in res:
            assert 0.0 <= res["cv_strict_pct"] <= 100.0

    def test_integrated_summary_pct_ranges(self) -> None:
        cv_df = pl.DataFrame({
            "GENE": ["BRCA1", "BRCA1", "TP53", "ATM"],
            "covered": [True, False, True, False],
        })
        mane_df = pl.DataFrame({
            "gene_name": ["BRCA1", "BRCA1", "TP53", "MLH1"],
            "transcript_id": ["T1", "T1", "T2", "T3"],
            "top_tag": ["MANE_Select"] * 4,
            "covered": [True, False, True, True],
            "total_len": [100, 200, 150, 80],
            "covered_bp": [100, 50, 150, 80],
        })
        cv_stats = compute_clinvar_gene_stats(cv_df)
        mane_stats = compute_mane_gene_stats(mane_df)
        merged = merge_gene_stats(cv_stats, mane_stats)
        summary = compute_integrated_summary(merged)

        assert 0.0 <= summary["mane_cds_pct"] <= 100.0
        assert 0.0 <= summary["mane_avg_bp_pct"] <= 100.0
        assert 0.0 <= summary["cv_mane_pct"] <= 100.0


class TestScoreHierarchyInvariants:
    """SF Score (CDS-only) is a necessary condition for Dual Score (CDS + ClinVar).

    Therefore, Dual Score <= SF Score must ALWAYS hold.
    """

    def test_dual_score_always_leq_sf_score(self) -> None:
        sf_genes = ["BRCA1", "TP53", "MLH1", "MSH2"]

        # Case 1: Partial ClinVar coverage on fully covered CDS gene
        cv_df = pl.DataFrame({
            "GENE": ["BRCA1", "BRCA1", "TP53"],
            "covered": [True, False, True],
        })
        mane_df = pl.DataFrame({
            "gene_name": ["BRCA1", "TP53", "MLH1", "MSH2"],
            "transcript_id": ["T1", "T2", "T3", "T4"],
            "top_tag": ["MANE_Select"] * 4,
            "covered": [True, True, True, False],
            "total_len": [100, 100, 100, 100],
            "covered_bp": [100, 100, 100, 0],
        })

        cv_stats = compute_sf_clinvar_gene_stats(cv_df)
        mane_stats = compute_sf_mane_gene_stats(mane_df)
        merged = merge_sf_gene_stats(sf_genes, cv_stats, mane_stats)
        summary = compute_sf_summary(merged)

        assert summary["dual_score"] <= summary["sf_score"]
        assert 0.0 <= summary["dual_score"] <= 100.0
        assert 0.0 <= summary["sf_score"] <= 100.0


class TestBedNormalizationInvariants:
    """BED normalization invariants: non-overlapping merged intervals & bp preservation."""

    def test_interval_merge_no_overlap_and_sorted(self) -> None:
        raw_intervals = [(50, 100), (20, 40), (90, 150), (200, 300), (250, 350)]
        merged = _merge_intervals(raw_intervals)

        # Invariant 1: Strictly sorted by start ascending
        for i in range(len(merged) - 1):
            assert merged[i][0] < merged[i + 1][0]
            # Invariant 2: No adjacent or overlapping intervals
            assert merged[i][1] < merged[i + 1][0]

    def test_clinvar_reference_is_separate_from_raw_intronic_targets(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Intronic targets belong to raw endpoint; final OR preserves them."""
        panel_bed = tmp_path / "panel.bed"
        # chr1: 100-200 (overlaps CDS 150-180), chr1: 500-600 (non-CDS deep intronic)
        panel_bed.write_text("chr1\t100\t200\nchr1\t500\t600\n")

        from src.REPORT import mane_coverage

        fai = tmp_path / "test.fai"
        fai.write_text("1\t1000\n", encoding="utf-8")
        all_cds = pl.DataFrame({
            "seqname": ["chr1"],
            "start": [151],
            "end": [180],
            "gene_id": ["GENE1"],
            "transcript_id": ["ENST1"],
            "tags": [["MANE_Select"]],
        })

        class MockGTF:
            gtf_path = ""
            df = all_cds

        class MockAllCDS:
            df = all_cds

        monkeypatch.setattr(mane_coverage, "_resolve_fai_path", lambda _build: fai)
        monkeypatch.setattr(mane_coverage, "load_all_cds_gtf", lambda _build: MockAllCDS())

        norm_tool = normalize_panel_bed(
            panel_bed, MockGTF(), normalization_padding_bp=10,
            genome_build="grch38",
        )
        norm_df = pd.read_csv(norm_tool.fn, sep="\t", header=None, names=["chrom", "start", "end"])

        # Reference padding uses full selected feature [150,180) +/-10.
        assert norm_df[["start", "end"]].values.tolist() == [[140, 190]]
        # Intronic 500-600 is kept by raw OR reference, not inserted into reference.
        intronic = norm_df[(norm_df["chrom"] == "chr1") & (norm_df["start"] == 500) & (norm_df["end"] == 600)]
        assert len(intronic) == 0
