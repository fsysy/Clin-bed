"""Snapshot / Characterization tests with synthetic pinned fixtures."""

from pathlib import Path
import polars as pl
import pytest

from src.REPORT.bed_intersect import intersect_variants_with_bed
from src.REPORT.integrated_stats import (
    compute_clinvar_gene_stats,
    compute_mane_gene_stats,
    merge_gene_stats,
    compute_integrated_summary,
)


@pytest.fixture
def synthetic_panel_bed(tmp_path: Path) -> Path:
    """Synthetic 5-interval BED fixture."""
    content = (
        "chr1\t100\t200\n"
        "chr1\t300\t400\n"
        "chr2\t1000\t1500\n"
        "chr3\t500\t600\n"
        "chr17\t41196311\t41277500\n"  # BRCA1 locus region
    )
    bed = tmp_path / "synthetic_panel.bed"
    bed.write_text(content)
    return bed


@pytest.fixture
def synthetic_clinvar_df() -> pl.DataFrame:
    """Synthetic pinned ClinVar DataFrame with 6 variants across genes."""
    return pl.DataFrame({
        "CHROM": ["chr1", "chr1", "chr1", "chr2", "chr3", "chr17"],
        "POS": [150, 250, 350, 1200, 700, 41200000],
        "REF": ["A", "C", "G", "T", "A", "G"],
        "ALT": ["T", "T", "A", "C", "G", "A"],
        "CLNSIG": [
            "Pathogenic",
            "Pathogenic",
            "Likely_pathogenic",
            "Pathogenic",
            "Pathogenic",
            "Pathogenic",
        ],
        "CLNREVSTAT": [
            "criteria_provided,_multiple_submitters,_no_conflicts",
            "criteria_provided,_single_submitter",
            "reviewed_by_expert_panel",
            "criteria_provided,_multiple_submitters,_no_conflicts",
            "criteria_provided,_single_submitter",
            "reviewed_by_expert_panel",
        ],
        "GENEINFO": ["GENE_A:1", "GENE_A:1", "GENE_B:2", "GENE_C:3", "GENE_D:4", "BRCA1:672"],
        "GENE": ["GENE_A", "GENE_A", "GENE_B", "GENE_C", "GENE_D", "BRCA1"],
        "CLNVC": ["single_nucleotide_variant"] * 6,
        "MC": ["missense_variant"] * 6,
    })


@pytest.fixture
def synthetic_mane_cds_df() -> pl.DataFrame:
    """Synthetic pinned MANE CDS DataFrame."""
    return pl.DataFrame({
        "gene_name": ["GENE_A", "GENE_A", "GENE_B", "GENE_C", "BRCA1"],
        "transcript_id": ["ENST_A", "ENST_A", "ENST_B", "ENST_C", "ENST_BRCA1"],
        "top_tag": ["MANE_Select"] * 5,
        "covered": [True, False, True, True, True],
        "total_len": [100, 100, 200, 500, 300],
        "covered_bp": [100, 0, 200, 500, 300],
    })


def test_characterization_pipeline_snapshot(
    synthetic_panel_bed: Path,
    synthetic_clinvar_df: pl.DataFrame,
    synthetic_mane_cds_df: pl.DataFrame,
) -> None:
    """
    Characterization test running bed_intersect + integrated stats pipeline.
    Snapshot output is asserted against the exact pinned dictionary.
    """
    intersected_cv = intersect_variants_with_bed(
        synthetic_clinvar_df,
        synthetic_panel_bed,
    )

    # Verify intersected variant flags
    covered_flags = intersected_cv["covered"].to_list()
    # POS 150 (covered in 100-200), POS 250 (not covered), POS 350 (covered in 300-400),
    # POS 1200 (covered in 1000-1500), POS 700 (not covered), POS 41200000 (covered)
    assert covered_flags == [True, False, True, True, False, True]

    cv_stats = compute_clinvar_gene_stats(intersected_cv)
    mane_stats = compute_mane_gene_stats(synthetic_mane_cds_df)
    merged = merge_gene_stats(cv_stats, mane_stats)
    summary = compute_integrated_summary(merged)

    # Pinned golden snapshot of full summary dictionary
    expected_snapshot = {
        "total_genes": 5,
        "high_risk": 1,
        "variant_gap": 1,
        "cds_gap": 0,
        "ok_count": 3,
        "no_data": 0,
        "cv_total_variants": 6,
        "cv_covered_variants": 4,
        "cv_mane_pct": 66.67,
        "mane_total_cds": 5,
        "mane_covered_cds": 4,
        "mane_cds_pct": 80.0,
        "mane_avg_bp_pct": 91.67,
        "genes_with_clinvar": 5,
        "genes_with_mane": 4,
    }

    assert summary == expected_snapshot
