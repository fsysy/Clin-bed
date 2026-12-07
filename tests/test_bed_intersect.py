"""bed_intersect 모듈 단위 테스트."""

from pathlib import Path

import polars as pl
import pytest

from src.REPORT.bed_intersect import (
    _detect_chr_prefix,
    _normalize_chrom,
    _variants_to_bedtool,
    intersect_variants_with_bed,
)


@pytest.fixture()
def variants_df_no_chr() -> pl.DataFrame:
    """ClinVar 스타일: chr prefix 없음."""
    return pl.DataFrame({
        "CHROM": ["1", "1", "2", "3"],
        "POS": [100, 500, 200, 300],
        "REF": ["A", "C", "G", "TT"],
        "ALT": ["G", "T", "A", "CC"],
        "CLNSIG": ["Pathogenic"] * 4,
        "CLNREVSTAT": ["reviewed_by_expert_panel"] * 4,
        "GENEINFO": ["GENE1:1", "GENE2:2", "GENE3:3", "GENE4:4"],
        "GENE": ["GENE1", "GENE2", "GENE3", "GENE4"],
        "CLNVC": ["single_nucleotide_variant"] * 4,
        "MC": ["missense_variant"] * 4,
    })


@pytest.fixture()
def bed_file_with_chr(tmp_path: Path) -> Path:
    """사용자 BED: chr prefix 있음."""
    bed_content = "chr1\t50\t200\nchr2\t100\t300\n"
    bed_path = tmp_path / "test_chr.bed"
    bed_path.write_text(bed_content)
    return bed_path


@pytest.fixture()
def bed_file_no_chr(tmp_path: Path) -> Path:
    """사용자 BED: chr prefix 없음."""
    bed_content = "1\t50\t200\n2\t100\t300\n"
    bed_path = tmp_path / "test_nochr.bed"
    bed_path.write_text(bed_content)
    return bed_path


class TestDetectChrPrefix:
    def test_with_chr(self, bed_file_with_chr: Path) -> None:
        assert _detect_chr_prefix(bed_file_with_chr) is True

    def test_without_chr(self, bed_file_no_chr: Path) -> None:
        assert _detect_chr_prefix(bed_file_no_chr) is False

    def test_with_header(self, tmp_path: Path) -> None:
        bed_path = tmp_path / "header.bed"
        bed_path.write_text("#comment\ntrack name=foo\nchr1\t100\t200\n")
        assert _detect_chr_prefix(bed_path) is True


class TestNormalizeChrom:
    def test_add_prefix(self) -> None:
        assert _normalize_chrom("1", add_prefix=True) == "chr1"
        assert _normalize_chrom("X", add_prefix=True) == "chrX"

    def test_no_double_prefix(self) -> None:
        assert _normalize_chrom("chr1", add_prefix=True) == "chr1"

    def test_remove_prefix(self) -> None:
        assert _normalize_chrom("chr1", add_prefix=False) == "1"

    def test_no_change_needed(self) -> None:
        assert _normalize_chrom("1", add_prefix=False) == "1"

    def test_mitochondrial_alias_is_opt_in(self) -> None:
        assert _normalize_chrom("MT", add_prefix=True) == "chrMT"
        assert _normalize_chrom(
            "MT", add_prefix=True, normalize_mitochondrial_alias=True
        ) == "chrM"
        assert _normalize_chrom(
            "chrM", add_prefix=False, normalize_mitochondrial_alias=True
        ) == "MT"


class TestIntersectVariantsWithBed:
    def test_insertion_uses_reference_anchor_span(self) -> None:
        variants = pl.DataFrame({
            "CHROM": ["1"],
            "POS": [100],
            "REF": ["A"],
            "ALT": ["ATCG"],
        })

        interval = next(iter(_variants_to_bedtool(variants, add_chr_prefix=False)))

        assert interval.start == 99
        assert interval.end == 100

    def test_chr_mismatch_resolved(
        self, variants_df_no_chr: pl.DataFrame, bed_file_with_chr: Path
    ) -> None:
        """ClinVar(no chr) + user BED(chr) 조합에서도 정상 교차된다."""
        result = intersect_variants_with_bed(variants_df_no_chr, bed_file_with_chr)
        assert "covered" in result.columns
        covered_list = result["covered"].to_list()
        # 1:100 -> chr1:50-200 범위 안 -> covered
        assert covered_list[0] is True
        # 1:500 -> chr1:50-200 범위 밖 -> not covered
        assert covered_list[1] is False

    def test_same_convention(
        self, variants_df_no_chr: pl.DataFrame, bed_file_no_chr: Path
    ) -> None:
        """둘 다 chr prefix 없을 때도 정상 동작한다."""
        result = intersect_variants_with_bed(variants_df_no_chr, bed_file_no_chr)
        covered_list = result["covered"].to_list()
        assert covered_list[0] is True
        assert covered_list[1] is False

    def test_covered_column_added(
        self, variants_df_no_chr: pl.DataFrame, bed_file_with_chr: Path
    ) -> None:
        result = intersect_variants_with_bed(variants_df_no_chr, bed_file_with_chr)
        assert "covered" in result.columns
        assert result.height == variants_df_no_chr.height

    def test_empty_df(self, bed_file_with_chr: Path) -> None:
        empty = pl.DataFrame({
            "CHROM": [], "POS": [], "REF": [], "ALT": [],
            "CLNSIG": [], "CLNREVSTAT": [], "GENEINFO": [],
            "GENE": [], "CLNVC": [], "MC": [],
        }).cast({"POS": pl.Int64})
        result = intersect_variants_with_bed(empty, bed_file_with_chr)
        assert "covered" in result.columns
        assert result.height == 0

    def test_bed_not_found(self, variants_df_no_chr: pl.DataFrame) -> None:
        with pytest.raises(FileNotFoundError):
            intersect_variants_with_bed(variants_df_no_chr, Path("/nonexistent/bed.bed"))

    def test_all_original_columns_preserved(
        self, variants_df_no_chr: pl.DataFrame, bed_file_with_chr: Path
    ) -> None:
        result = intersect_variants_with_bed(variants_df_no_chr, bed_file_with_chr)
        for col in variants_df_no_chr.columns:
            assert col in result.columns
