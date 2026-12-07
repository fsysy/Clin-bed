"""clinvar_filter 모듈 단위 테스트."""

from pathlib import Path

import pytest

from src.REPORT.clinvar_filter import (
    _extract_gene_symbol,
    _parse_info_value,
    filter_clear_pathogenic,
    parse_clinvar_vcf,
)

SAMPLE_VCF_LINES = """\
##fileformat=VCFv4.1
##INFO=<ID=CLNSIG,Number=.,Type=String,Description="Clinical significance">
##INFO=<ID=CLNREVSTAT,Number=.,Type=String,Description="Review status">
##INFO=<ID=GENEINFO,Number=.,Type=String,Description="Gene info">
##INFO=<ID=CLNVC,Number=.,Type=String,Description="Variant type">
##INFO=<ID=MC,Number=.,Type=String,Description="Molecular consequence">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO
1\t100\t.\tA\tG\t.\t.\tCLNSIG=Pathogenic;CLNREVSTAT=reviewed_by_expert_panel;GENEINFO=BRCA1:672;CLNVC=single_nucleotide_variant;MC=missense_variant
1\t200\t.\tC\tT\t.\t.\tCLNSIG=Likely_pathogenic;CLNREVSTAT=criteria_provided,_single_submitter;GENEINFO=TP53:7157;CLNVC=single_nucleotide_variant;MC=nonsense
2\t300\t.\tATCGATCGATCGATCGATCGATCG\tA\t.\t.\tCLNSIG=Pathogenic;CLNREVSTAT=criteria_provided,_multiple_submitters,_no_conflicts;GENEINFO=EGFR:1956;CLNVC=Deletion;MC=frameshift
3\t400\t.\tG\tA\t.\t.\tCLNSIG=Benign;CLNREVSTAT=criteria_provided,_multiple_submitters,_no_conflicts;GENEINFO=MLH1:4292;CLNVC=single_nucleotide_variant;MC=synonymous
5\t500\t.\tGG\tTT\t.\t.\tCLNSIG=Pathogenic/Likely_pathogenic;CLNREVSTAT=criteria_provided,_multiple_submitters,_no_conflicts;GENEINFO=MSH2:4436;CLNVC=single_nucleotide_variant;MC=missense_variant
6\t600\t.\tA\tG\t.\t.\tCLNSIG=Pathogenic;CLNREVSTAT=no_assertion_criteria_provided;GENEINFO=ATM:472;CLNVC=single_nucleotide_variant;MC=missense_variant
"""


@pytest.fixture()
def sample_vcf_path(tmp_path: Path) -> Path:
    vcf_file = tmp_path / "test_clinvar.vcf"
    vcf_file.write_text(SAMPLE_VCF_LINES)
    return vcf_file


class TestParseInfoValue:
    def test_existing_key(self) -> None:
        info = "CLNSIG=Pathogenic;CLNREVSTAT=reviewed_by_expert_panel"
        assert _parse_info_value(info, "CLNSIG") == "Pathogenic"
        assert _parse_info_value(info, "CLNREVSTAT") == "reviewed_by_expert_panel"

    def test_missing_key(self) -> None:
        assert _parse_info_value("CLNSIG=Pathogenic", "GENEINFO") is None

    def test_value_with_equals(self) -> None:
        info = "KEY=a=b;OTHER=c"
        assert _parse_info_value(info, "KEY") == "a=b"


class TestExtractGeneSymbol:
    def test_single_gene(self) -> None:
        assert _extract_gene_symbol("BRCA1:672") == "BRCA1"

    def test_multiple_genes(self) -> None:
        assert _extract_gene_symbol("BRCA1:672|BRCA1-AS1:100133089") == "BRCA1"

    def test_empty(self) -> None:
        assert _extract_gene_symbol(None) == ""
        assert _extract_gene_symbol("") == ""


class TestParseClinvarVcf:
    def test_parse_all_rows(self, sample_vcf_path: Path) -> None:
        df = parse_clinvar_vcf(sample_vcf_path)
        assert df.height == 6

    def test_columns_present(self, sample_vcf_path: Path) -> None:
        df = parse_clinvar_vcf(sample_vcf_path)
        expected_cols = {"CHROM", "POS", "REF", "ALT", "CLNSIG", "CLNREVSTAT",
                         "GENEINFO", "GENE", "CLNVC", "MC"}
        assert expected_cols.issubset(set(df.columns))

    def test_gene_extraction(self, sample_vcf_path: Path) -> None:
        df = parse_clinvar_vcf(sample_vcf_path)
        genes = df["GENE"].to_list()
        assert genes[0] == "BRCA1"
        assert genes[1] == "TP53"

    def test_file_not_found(self) -> None:
        with pytest.raises(FileNotFoundError):
            parse_clinvar_vcf("/nonexistent/path.vcf")

    def test_empty_vcf(self, tmp_path: Path) -> None:
        empty_vcf = tmp_path / "empty.vcf"
        empty_vcf.write_text("##fileformat=VCFv4.1\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
        df = parse_clinvar_vcf(empty_vcf)
        assert df.height == 0
        assert "CHROM" in df.columns


class TestFilterClearPathogenic:
    def test_default_filter(self, sample_vcf_path: Path) -> None:
        df = parse_clinvar_vcf(sample_vcf_path)
        filtered = filter_clear_pathogenic(df)
        # row 0: Pathogenic + expert_panel + 1bp -> PASS
        # row 1: Likely_pathogenic + single_submitter + 1bp -> PASS (single_submitter now allowed)
        # row 2: Pathogenic + multiple_submitters + REF 24bp -> EXCLUDED (length)
        # row 3: Benign -> EXCLUDED (CLNSIG)
        # row 4: Pathogenic/Likely_pathogenic + multiple_submitters + 2bp -> PASS (starts_with Pathogenic)
        # row 5: Pathogenic + no_assertion_criteria_provided + 1bp -> EXCLUDED (CLNREVSTAT not allowed)
        assert filtered.height == 3
        genes = sorted(filtered["GENE"].to_list())
        assert genes == ["BRCA1", "MSH2", "TP53"]

    def test_clnsig_starts_with(self, sample_vcf_path: Path) -> None:
        """Pathogenic/Likely_pathogenic은 'Pathogenic'으로 시작하므로 포함된다."""
        df = parse_clinvar_vcf(sample_vcf_path)
        filtered = filter_clear_pathogenic(df)
        clnsig_values = filtered["CLNSIG"].to_list()
        assert "Pathogenic/Likely_pathogenic" in clnsig_values

    def test_custom_max_length(self, sample_vcf_path: Path) -> None:
        df = parse_clinvar_vcf(sample_vcf_path)
        filtered = filter_clear_pathogenic(df, max_variant_length=30)
        # row 2 (REF=24bp) now also passes the length filter
        assert filtered.height == 4

    def test_allowed_clnrevstat(self, sample_vcf_path: Path) -> None:
        """no_assertion_criteria_provided는 허용 목록에 없어 제외된다."""
        df = parse_clinvar_vcf(sample_vcf_path)
        filtered = filter_clear_pathogenic(df)
        revstats = filtered["CLNREVSTAT"].to_list()
        for rs in revstats:
            assert rs != "no_assertion_criteria_provided"

    def test_single_submitter_included(self, sample_vcf_path: Path) -> None:
        """criteria_provided,_single_submitter는 허용 목록에 있어 포함된다."""
        df = parse_clinvar_vcf(sample_vcf_path)
        filtered = filter_clear_pathogenic(df)
        revstats = filtered["CLNREVSTAT"].to_list()
        assert "criteria_provided,_single_submitter" in revstats
