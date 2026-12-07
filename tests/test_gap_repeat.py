"""
gap_repeat 모듈 단위 테스트.

tiny BED fixture를 임시 생성하여 overlap 계산, chr prefix 정규화,
repeat 유형 분류, 파일 부재 시 graceful 처리를 검증한다.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from src.REPORT.gap_repeat import (
    classify_repeat_type,
    compute_gap_repeat_overlap,
    _resolve_repeat_bed_path,
)


# ---------- fixtures ----------

@pytest.fixture()
def tiny_repeat_bed(tmp_path: Path) -> Path:
    """chr prefix 있는 6컬럼 RepeatMasker BED (UCSC 형식)."""
    bed = tmp_path / "repeat.bed"
    bed.write_text(
        "chr1\t100\t200\tAluY\t100\t+\n"
        "chr1\t300\t400\tL1P5\t100\t+\n"
        "chr2\t100\t200\t(CA)n\t100\t+\n"
    )
    return bed


@pytest.fixture()
def tiny_repeat_bed_no_chr(tmp_path: Path) -> Path:
    """chr prefix 없는 RepeatMasker BED."""
    bed = tmp_path / "repeat_nochr.bed"
    bed.write_text(
        "1\t100\t200\tAluY\t100\t+\n"
    )
    return bed


@pytest.fixture()
def gap_df_no_chr() -> pl.DataFrame:
    """chr prefix 없는 갭 CDS DataFrame (1-based GTF 좌표)."""
    return pl.DataFrame({
        "seqname": ["1", "1", "2", "3"],
        "start":   [150, 450, 150, 100],
        "end":     [250, 500, 250, 200],
        "gene_name": ["A", "A", "B", "C"],
    })


@pytest.fixture()
def gap_df_with_chr() -> pl.DataFrame:
    """chr prefix 있는 갭 CDS DataFrame (1-based GTF 좌표)."""
    return pl.DataFrame({
        "seqname": ["chr1", "chr2"],
        "start":   [150, 150],
        "end":     [250, 250],
        "gene_name": ["A", "B"],
    })


# ---------- classify_repeat_type ----------

class TestClassifyRepeatType:

    def test_alu_is_sine(self) -> None:
        assert classify_repeat_type("AluY") == "SINE"

    def test_alu_sp_is_sine(self) -> None:
        assert classify_repeat_type("AluSp") == "SINE"

    def test_l1_is_line(self) -> None:
        assert classify_repeat_type("L1P5") == "LINE"

    def test_l2_is_line(self) -> None:
        assert classify_repeat_type("L2") == "LINE"

    def test_cr1_is_line(self) -> None:
        assert classify_repeat_type("CR1") == "LINE"

    def test_erv_is_ltr(self) -> None:
        assert classify_repeat_type("ERV1") == "LTR/DNA"

    def test_ltr_is_ltr(self) -> None:
        assert classify_repeat_type("LTR12") == "LTR/DNA"

    def test_mer_is_ltr(self) -> None:
        assert classify_repeat_type("MER4") == "LTR/DNA"

    def test_simple_repeat_parentheses_n(self) -> None:
        assert classify_repeat_type("(ATCC)n") == "Simple_repeat/Low_complexity"

    def test_simple_repeat_ca_n(self) -> None:
        assert classify_repeat_type("(CA)n") == "Simple_repeat/Low_complexity"

    def test_a_rich(self) -> None:
        assert classify_repeat_type("A-rich") == "Simple_repeat/Low_complexity"

    def test_unknown_is_other(self) -> None:
        assert classify_repeat_type("Unknown") == "Other"


# ---------- compute_gap_repeat_overlap (chr prefix 불일치: gap=no-chr, repeat=chr) ----------

class TestComputeGapRepeatOverlapChrNorm:

    def test_overlap_bp_basic(
        self, tiny_repeat_bed: Path, gap_df_no_chr: pl.DataFrame
    ) -> None:
        """
        gap seqname에 chr 없고, repeat BED에 chr 있는 경우 자동 정규화 후 정상 계산.
        row 0: seqname=1, start=150, end=250 → 0-based BED [149,250).
        repeat chr1: [100,200). overlap = [149,200) = 51bp.
        """
        result = compute_gap_repeat_overlap(
            gap_df_no_chr, genome_build="grch38", repeat_bed_path=tiny_repeat_bed
        )
        assert result[0, "repeat_overlap_bp"] == 51
        assert result[0, "repeat_types"] == "SINE"

    def test_no_overlap(
        self, tiny_repeat_bed: Path, gap_df_no_chr: pl.DataFrame
    ) -> None:
        """row 1: [449,500)과 repeat chr1:[300,400)은 겹치지 않음."""
        result = compute_gap_repeat_overlap(
            gap_df_no_chr, genome_build="grch38", repeat_bed_path=tiny_repeat_bed
        )
        assert result[1, "repeat_overlap_bp"] == 0
        assert result[1, "repeat_types"] == "-"

    def test_chr2_overlap(
        self, tiny_repeat_bed: Path, gap_df_no_chr: pl.DataFrame
    ) -> None:
        """row 2: seqname=2, [149,250). repeat chr2:[100,200). overlap = 51bp."""
        result = compute_gap_repeat_overlap(
            gap_df_no_chr, genome_build="grch38", repeat_bed_path=tiny_repeat_bed
        )
        assert result[2, "repeat_overlap_bp"] == 51
        assert result[2, "repeat_types"] == "Simple_repeat/Low_complexity"

    def test_chrom_not_in_repeat(
        self, tiny_repeat_bed: Path, gap_df_no_chr: pl.DataFrame
    ) -> None:
        """row 3: seqname=3, repeat에 chr3 없음 → overlap 0."""
        result = compute_gap_repeat_overlap(
            gap_df_no_chr, genome_build="grch38", repeat_bed_path=tiny_repeat_bed
        )
        assert result[3, "repeat_overlap_bp"] == 0
        assert result[3, "repeat_types"] == "-"


# ---------- compute_gap_repeat_overlap (chr prefix 일치: gap=chr, repeat=chr) ----------

class TestComputeGapRepeatOverlapChrMatch:

    def test_both_have_chr(
        self, tiny_repeat_bed: Path, gap_df_with_chr: pl.DataFrame
    ) -> None:
        """gap과 repeat 모두 chr prefix. 정규화 없이 정상 계산."""
        result = compute_gap_repeat_overlap(
            gap_df_with_chr, genome_build="grch38", repeat_bed_path=tiny_repeat_bed
        )
        assert result[0, "repeat_overlap_bp"] == 51
        assert result[1, "repeat_overlap_bp"] == 51


# ---------- repeat_fraction 계산 ----------

class TestRepeatFraction:

    def test_fraction_range(
        self, tiny_repeat_bed: Path, gap_df_no_chr: pl.DataFrame
    ) -> None:
        result = compute_gap_repeat_overlap(
            gap_df_no_chr, genome_build="grch38", repeat_bed_path=tiny_repeat_bed
        )
        for frac in result["repeat_fraction"].to_list():
            assert frac is not None
            assert 0.0 <= frac <= 1.0


# ---------- 파일 부재 시 graceful 처리 ----------

class TestMissingRepeatFile:

    def test_null_columns_when_file_missing(
        self, gap_df_no_chr: pl.DataFrame, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """RepeatMasker 파일이 없으면 null 컬럼으로 채워진 DataFrame을 반환한다."""
        monkeypatch.setattr(
            "src.REPORT.gap_repeat._resolve_repeat_bed_path",
            lambda _: None,
        )
        result = compute_gap_repeat_overlap(gap_df_no_chr, genome_build="grch38")

        assert "repeat_overlap_bp" in result.columns
        assert "repeat_fraction" in result.columns
        assert "repeat_types" in result.columns
        assert result["repeat_overlap_bp"].null_count() == result.height
        assert all(t == "-" for t in result["repeat_types"].to_list())


# ---------- 빈 DataFrame 처리 ----------

class TestEmptyDataFrame:

    def test_empty_df_returns_empty_with_columns(
        self, tiny_repeat_bed: Path
    ) -> None:
        empty = pl.DataFrame({
            "seqname": [], "start": [], "end": [], "gene_name": [],
        })
        result = compute_gap_repeat_overlap(
            empty, genome_build="grch38", repeat_bed_path=tiny_repeat_bed
        )
        assert result.height == 0
        assert "repeat_overlap_bp" in result.columns
        assert "repeat_fraction" in result.columns
        assert "repeat_types" in result.columns


# ---------- _resolve_repeat_bed_path ----------

class TestResolveRepeatBedPath:

    def test_grch38_returns_path_or_none(self) -> None:
        path = _resolve_repeat_bed_path("grch38")
        if path is not None:
            assert path.exists()
            assert "hg38" in path.name

    def test_grch37_returns_path_or_none(self) -> None:
        path = _resolve_repeat_bed_path("grch37")
        if path is not None:
            assert path.exists()

    def test_invalid_build_returns_none(self) -> None:
        path = _resolve_repeat_bed_path("hg99")
        assert path is None
