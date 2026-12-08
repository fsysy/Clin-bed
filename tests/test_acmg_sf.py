"""acmg_sf 모듈 단위 테스트."""

import polars as pl
import pytest

from src.REPORT.acmg_sf import (
    compute_sf_clinvar_gene_stats,
    compute_sf_mane_gene_stats,
    compute_sf_summary,
    load_acmg_sf_genes,
    merge_sf_gene_stats,
)


def test_load_acmg_sf_genes_default() -> None:
    genes = load_acmg_sf_genes("v3.3")
    assert genes
    assert "BRCA1" in genes


@pytest.mark.parametrize("version", ["v3.2", "v3.3"])
def test_acmg_sf_lists_match_published_versions(version: str) -> None:
    # Published SF list and the version in which each gene was added:
    # https://search.clinicalgenome.org/kb/genes/acmgsf
    # https://doi.org/10.1016/j.gim.2023.100866
    # https://doi.org/10.1016/j.gim.2025.101454
    expected = set("""
        ACTA2 ACTC1 ACVRL1 APC APOB ATP7B BAG3 BMPR1A BRCA1 BRCA2 BTD
        CACNA1S CALM1 CALM2 CALM3 CASQ2 COL3A1 DES DSC2 DSG2 DSP ENG FBN1
        FLNC GAA GLA HFE HNF1A KCNH2 KCNQ1 LDLR LMNA MAX MEN1 MLH1 MSH2
        MSH6 MUTYH MYBPC3 MYH11 MYH7 MYL2 MYL3 NF2 OTC PALB2 PCSK9 PKP2
        PMS2 PRKAG2 PTEN RB1 RBM20 RET RPE65 RYR1 RYR2 SCN5A SDHAF2 SDHB
        SDHC SDHD SMAD3 SMAD4 STK11 TGFBR1 TGFBR2 TMEM127 TMEM43 TNNC1
        TNNI3 TNNT2 TP53 TPM1 TRDN TSC1 TSC2 TTN TTR VHL WT1
    """.split())
    if version == "v3.3":
        expected |= {"ABCD1", "CYP27A1", "PLN"}

    genes = load_acmg_sf_genes(version)
    assert len(genes) == len(set(genes))
    assert set(genes) == expected


def test_load_acmg_sf_genes_invalid_version() -> None:
    with pytest.raises(ValueError):
        load_acmg_sf_genes("v9.9")


def test_compute_sf_clinvar_gene_stats() -> None:
    sf_clinvar_df = pl.DataFrame(
        {
            "GENE": ["BRCA1", "BRCA1", "TP53"],
            "covered": [True, False, True],
        }
    )
    stats_df = compute_sf_clinvar_gene_stats(sf_clinvar_df)
    brca1 = stats_df.filter(pl.col("gene") == "BRCA1")
    assert brca1["cv_total"].item() == 2
    assert brca1["cv_covered"].item() == 1
    assert brca1["cv_coverage_pct"].item() == 50.0


def test_compute_sf_mane_gene_stats_with_bp() -> None:
    sf_mane_df = pl.DataFrame(
        {
            "gene_name": ["BRCA1", "BRCA1", "TP53"],
            "transcript_id": ["NM_007294", "NM_007294", "NM_000546"],
            "top_tag": ["MANE_Select", "MANE_Select", "MANE_Select"],
            "covered": [True, False, True],
            "total_len": [100, 50, 120],
            "covered_bp": [100, 25, 120],
        }
    )
    stats_df = compute_sf_mane_gene_stats(sf_mane_df)
    brca1 = stats_df.filter(pl.col("gene") == "BRCA1")
    assert brca1["mane_total_cds"].item() == 2
    assert brca1["mane_covered_cds"].item() == 1
    assert brca1["mane_bp_pct"].item() == 83.33


def test_merge_and_summary() -> None:
    sf_genes = ["BRCA1", "TP53", "RET"]
    clinvar_stats = pl.DataFrame(
        {
            "gene": ["BRCA1", "TP53"],
            "cv_total": [2, 1],
            "cv_covered": [2, 1],
            "cv_uncovered": [0, 0],
            "cv_coverage_pct": [100.0, 100.0],
        }
    )
    mane_stats = pl.DataFrame(
        {
            "gene": ["BRCA1", "TP53"],
            "transcript_id": ["NM_007294", "NM_000546"],
            "top_tag": ["MANE_Select", "MANE_Select"],
            "mane_total_cds": [2, 1],
            "mane_covered_cds": [2, 1],
            "mane_cds_pct": [100.0, 100.0],
            "mane_total_bp": [150, 120],
            "mane_covered_bp": [150, 120],
            "mane_bp_pct": [100.0, 100.0],
        }
    )
    merged_df = merge_sf_gene_stats(sf_genes, clinvar_stats, mane_stats)
    summary = compute_sf_summary(merged_df)
    assert merged_df.height == 3
    assert summary["fully_covered"] == 2
    assert summary["not_covered"] == 1
    assert summary["sf_score"] == 66.67
