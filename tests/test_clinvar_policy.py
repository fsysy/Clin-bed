"""Regression tests for the ClinVar inclusion and endpoint policy."""

from pathlib import Path

import polars as pl

from src.REPORT.bed_intersect import intersect_variants_with_bed
from src.REPORT.clinvar_pipeline import intersect_clinvar_variants
from src.REPORT.clinvar_filter import (
    filter_clear_pathogenic,
    parse_clinvar_vcf,
)
from src.REPORT.integrated_stats import compute_cv_all_stats


def _vcf_line(
    vcf_id: str,
    ref: str,
    alt: str,
    sig: str = "Pathogenic",
    revstat: str = "criteria_provided,_single_submitter",
    extra: str = "",
) -> str:
    info = (
        f"ALLELEID=9001;CLNSIG={sig};CLNREVSTAT={revstat};"
        f"GENEINFO=GENE1:1|GENE2:2;CLNVC=Variation;MC=missense_variant"
    )
    if extra:
        info += f";{extra}"
    return f"1\t100\t{vcf_id}\t{ref}\t{alt}\t.\t.\t{info}\n"


def _write_vcf(path: Path, rows: list[str]) -> Path:
    path.write_text(
        "##fileformat=VCFv4.3\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        + "".join(rows),
        encoding="utf-8",
    )
    return path


def test_vcf_id_is_not_reported_as_allele_id(tmp_path: Path) -> None:
    df = parse_clinvar_vcf(_write_vcf(tmp_path / "ids.vcf", [_vcf_line("123", "A", "G")]))

    row = df.row(0, named=True)
    assert row["VCF_ID"] == "123"
    assert row["VARIATION_ID"] == "123"
    assert row["ALLELE_ID"] == "9001"


def test_multiallelic_and_variant_types_are_explicit(tmp_path: Path) -> None:
    df = parse_clinvar_vcf(_write_vcf(tmp_path / "types.vcf", [
        _vcf_line("snv", "A", "G"),
        _vcf_line("ins", "A", "AT"),
        _vcf_line("del", "AT", "A"),
        _vcf_line("mnv", "AT", "GC"),
        _vcf_line("multi", "A", "G,C"),
        _vcf_line("symbolic", "N", "<DEL>"),
    ]))

    assert df.height == 7
    filtered = filter_clear_pathogenic(df)
    assert filtered["VARIANT_TYPE"].to_list() == [
        "SNV", "insertion", "deletion", "MNV", "SNV", "SNV"
    ]
    assert filtered.filter(pl.col("VCF_ID") == "symbolic").is_empty()


def test_explicit_clnsig_policy_includes_low_penetrance_but_excludes_risk_and_conflicts(
    tmp_path: Path,
) -> None:
    df = parse_clinvar_vcf(_write_vcf(tmp_path / "sig.vcf", [
        _vcf_line("ok", "A", "G"),
        _vcf_line("low", "A", "G", sig="Pathogenic,_low_penetrance"),
        _vcf_line(
            "low-combined",
            "A",
            "G",
            sig="Pathogenic/Likely_pathogenic/Pathogenic,_low_penetrance",
        ),
        _vcf_line("risk", "A", "G", sig="Pathogenic,risk_factor"),
        _vcf_line("conflicting", "A", "G", sig="Conflicting_classifications_of_pathogenicity"),
        _vcf_line("conflict-info", "A", "G", extra="CLNSIGCONF=Benign|Pathogenic"),
    ]))

    filtered = filter_clear_pathogenic(df)
    assert filtered["VCF_ID"].to_list() == ["ok", "low", "low-combined"]


def test_broad_and_strict_sets_are_reported_separately() -> None:
    df = pl.DataFrame({
        "CLNREVSTAT": [
            "criteria_provided,_single_submitter",
            "criteria_provided,_multiple_submitters,_no_conflicts",
            "reviewed_by_expert_panel",
            "practice_guideline",
        ],
        "covered": [True, False, True, True],
    })

    stats = compute_cv_all_stats(df)
    assert stats["cv_broad_total"] == 4
    assert stats["cv_broad_covered"] == 3
    assert stats["cv_broad_pct"] == 75.0
    assert stats["cv_strict_total"] == 3
    assert stats["cv_strict_covered"] == 2
    assert stats["cv_strict_pct"] == 66.67


def test_coordinate_overlap_policy_handles_boundaries_and_partial_deletion(
    tmp_path: Path,
) -> None:
    variants = pl.DataFrame({
        "CHROM": ["1", "1", "1"],
        "POS": [100, 100, 100],
        "REF": ["A", "A", "ACGT"],
        "ALT": ["G", "AT", "A"],
    })
    bed = tmp_path / "boundary.bed"
    bed.write_text("1\t99\t100\n1\t102\t103\n", encoding="utf-8")

    result = intersect_variants_with_bed(variants, bed)
    assert result["covered"].to_list() == [True, True, True]
    assert result["coverage_policy"].unique().to_list() == ["coordinate_overlap"]


def test_primary_raw_endpoint_is_shared_and_padding_is_sensitivity(
    tmp_path: Path, monkeypatch,
) -> None:
    class FakeGtf:
        df = pl.DataFrame()

        @staticmethod
        def get_pandas_bed():
            import pandas as pd

            return pd.DataFrame({"chrom": ["1"], "start": [90], "end": [110]})

    monkeypatch.setattr(
        "src.REPORT.mane_coverage.load_mane_gtf",
        lambda *_args, **_kwargs: FakeGtf(),
    )
    fai = tmp_path / "reference.fai"
    fai.write_text("1\t1000\n", encoding="utf-8")
    all_cds = pl.DataFrame({
        "seqname": ["1"],
        "start": [90],
        "end": [110],
        "gene_id": ["G1"],
        "transcript_id": ["T1"],
        "tags": [["MANE_Select"]],
    })

    FakeGtf.df = all_cds

    class FakeAllCds:
        df = all_cds

    monkeypatch.setattr(
        "src.REPORT.mane_coverage.load_all_cds_gtf",
        lambda *_args, **_kwargs: FakeAllCds(),
    )
    monkeypatch.setattr(
        "src.REPORT.mane_coverage._resolve_fai_path",
        lambda *_args, **_kwargs: fai,
    )
    bed = tmp_path / "raw.bed"
    bed.write_text("1\t100\t101\n", encoding="utf-8")
    variants = pl.DataFrame({"CHROM": ["1"], "POS": [90], "REF": ["A"], "ALT": ["G"]})

    standalone_primary = intersect_clinvar_variants(variants, bed, "grch38", "raw")
    integrated_primary = intersect_clinvar_variants(variants, bed, "grch38", "raw")
    padded_sensitivity = intersect_clinvar_variants(variants, bed, "grch38", "padded", 20)

    assert standalone_primary["covered"].to_list() == integrated_primary["covered"].to_list() == [False]
    assert padded_sensitivity["covered"].to_list() == [True]
