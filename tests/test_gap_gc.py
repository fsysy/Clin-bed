"""
gap_gc 모듈 단위 테스트.

FASTA fixture 파일을 임시 생성하여 GC content 계산 로직을 검증한다.
"""

import textwrap
from pathlib import Path

import polars as pl
import pytest
from pyfaidx import Fasta

from src.REPORT.gap_gc import (
    _compute_gc_for_sequence,
    _detect_fasta_chr_prefix,
    _normalize_chrom_for_fasta,
    _strip_gz_extension,
    assign_gc_label,
    compute_gap_gc_content,
    extract_gap_cds,
)


# ---------- fixtures ----------

@pytest.fixture()
def tiny_fasta(tmp_path: Path) -> Path:
    """GC 계산 테스트용 소형 FASTA 파일을 생성한다."""
    fa_path = tmp_path / "test.fa"
    fa_path.write_text(textwrap.dedent("""\
        >1
        AAAAAAAAAA
        GGGGGGGGGG
        CCCCCCCCCC
        TTTTTTTTTT
        >2
        GCGCGCGCGC
        >3
        ATATATATAT
        >4
        NNNNNNNNNN
    """))
    return fa_path


@pytest.fixture()
def tiny_fasta_with_chr(tmp_path: Path) -> Path:
    """chr prefix가 있는 소형 FASTA 파일."""
    fa_path = tmp_path / "test_chr.fa"
    fa_path.write_text(textwrap.dedent("""\
        >chr1
        AAAAAAAAAA
        GGGGGGGGGG
        CCCCCCCCCC
        TTTTTTTTTT
        >chr2
        GCGCGCGCGC
    """))
    return fa_path


@pytest.fixture()
def sample_gap_df() -> pl.DataFrame:
    """테스트용 갭 CDS DataFrame."""
    return pl.DataFrame({
        "seqname": ["1", "1", "2", "3"],
        "start": [1, 11, 1, 1],
        "end": [10, 20, 10, 9],
        "gene_name": ["GENE_A", "GENE_A", "GENE_B", "GENE_C"],
        "fraction": [0.5, 0.0, 0.3, 0.0],
    })


@pytest.fixture()
def sample_full_df() -> pl.DataFrame:
    """extract_gap_cds 테스트용 전체 CDS DataFrame."""
    return pl.DataFrame({
        "seqname": ["1", "1", "2", "2", "3"],
        "start": [1, 11, 1, 11, 1],
        "end": [10, 20, 10, 20, 9],
        "gene_name": ["A", "A", "B", "B", "C"],
        "fraction": [1.0, 0.5, 0.0, 1.0, 0.8],
    })


# ---------- _compute_gc_for_sequence ----------

class TestComputeGcForSequence:

    def test_all_gc(self) -> None:
        assert _compute_gc_for_sequence("GGGGCCCC") == 100.0

    def test_all_at(self) -> None:
        assert _compute_gc_for_sequence("AAAATTTT") == 0.0

    def test_half_gc(self) -> None:
        assert _compute_gc_for_sequence("AATTGGCC") == 50.0

    def test_empty_string(self) -> None:
        assert _compute_gc_for_sequence("") is None

    def test_all_n(self) -> None:
        assert _compute_gc_for_sequence("NNNNNNNN") is None

    def test_n_excluded_from_denominator(self) -> None:
        result = _compute_gc_for_sequence("GGNNNN")
        assert result is None  # effective(2) < total(6)*0.5

    def test_n_within_tolerance(self) -> None:
        result = _compute_gc_for_sequence("GGCCAANN")
        assert result is not None  # effective(6) >= total(8)*0.5
        assert result == pytest.approx(66.67, abs=0.01)

    def test_case_insensitive(self) -> None:
        assert _compute_gc_for_sequence("ggcc") == 100.0


# ---------- assign_gc_label ----------

class TestAssignGcLabel:

    def test_none_returns_na(self) -> None:
        assert assign_gc_label(None) == "N/A"

    def test_at_rich(self) -> None:
        assert assign_gc_label(20.0) == "AT-rich"

    def test_low_gc(self) -> None:
        assert assign_gc_label(30.0) == "Low GC"

    def test_normal(self) -> None:
        assert assign_gc_label(50.0) == "Normal"

    def test_high_gc(self) -> None:
        assert assign_gc_label(70.0) == "High GC"

    def test_gc_rich(self) -> None:
        assert assign_gc_label(80.0) == "GC-rich"

    def test_boundary_25(self) -> None:
        assert assign_gc_label(25.0) == "Low GC"

    def test_boundary_65(self) -> None:
        assert assign_gc_label(65.0) == "High GC"


# ---------- _strip_gz_extension ----------

class TestStripGzExtension:

    def test_removes_gz(self) -> None:
        assert _strip_gz_extension(Path("/a/b.fa.gz")) == Path("/a/b.fa")

    def test_no_gz(self) -> None:
        assert _strip_gz_extension(Path("/a/b.fa")) == Path("/a/b.fa")


# ---------- chr prefix ----------

class TestChrPrefix:

    def test_detect_chr_prefix_true(self, tiny_fasta_with_chr: Path) -> None:
        ref = Fasta(str(tiny_fasta_with_chr))
        assert _detect_fasta_chr_prefix(ref) is True

    def test_detect_chr_prefix_false(self, tiny_fasta: Path) -> None:
        ref = Fasta(str(tiny_fasta))
        assert _detect_fasta_chr_prefix(ref) is False

    def test_normalize_add_chr(self) -> None:
        assert _normalize_chrom_for_fasta("1", fasta_has_chr=True) == "chr1"

    def test_normalize_remove_chr(self) -> None:
        assert _normalize_chrom_for_fasta("chr1", fasta_has_chr=False) == "1"

    def test_normalize_no_change_with_chr(self) -> None:
        assert _normalize_chrom_for_fasta("chr1", fasta_has_chr=True) == "chr1"

    def test_normalize_no_change_without_chr(self) -> None:
        assert _normalize_chrom_for_fasta("1", fasta_has_chr=False) == "1"


# ---------- extract_gap_cds ----------

class TestExtractGapCds:

    def test_default_threshold(self, sample_full_df: pl.DataFrame) -> None:
        gaps = extract_gap_cds(sample_full_df)
        assert gaps.height == 3
        assert 1.0 not in gaps["fraction"].to_list()

    def test_custom_threshold(self, sample_full_df: pl.DataFrame) -> None:
        gaps = extract_gap_cds(sample_full_df, threshold=0.6)
        assert gaps.height == 2
        fracs = gaps["fraction"].to_list()
        assert all(f < 0.6 for f in fracs)

    def test_no_gaps(self) -> None:
        full_covered = pl.DataFrame({
            "seqname": ["1"], "start": [1], "end": [10],
            "gene_name": ["A"], "fraction": [1.0],
        })
        gaps = extract_gap_cds(full_covered)
        assert gaps.height == 0


# ---------- compute_gap_gc_content (통합) ----------

class TestComputeGapGcContent:

    def test_gc_values_computed(
        self, tiny_fasta: Path, sample_gap_df: pl.DataFrame, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """FASTA에서 실제 GC%가 정상 계산되는지 검증."""
        monkeypatch.setattr(
            "src.REPORT.gap_gc._resolve_fasta_path",
            lambda _gb: tiny_fasta,
        )
        result = compute_gap_gc_content(sample_gap_df, "grch38")

        assert "gc_pct" in result.columns
        assert "gc_label" in result.columns
        assert result.height == sample_gap_df.height

        gc_values = result["gc_pct"].to_list()
        # chr1, pos 1-10: "AAAAAAAAAA" → GC=0%
        assert gc_values[0] == 0.0
        # chr1, pos 11-20: "GGGGGGGGGG" → GC=100%
        assert gc_values[1] == 100.0
        # chr2, pos 1-10: "GCGCGCGCGC" → GC=100%
        assert gc_values[2] == 100.0

    def test_gc_labels_assigned(
        self, tiny_fasta: Path, sample_gap_df: pl.DataFrame, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            "src.REPORT.gap_gc._resolve_fasta_path",
            lambda _gb: tiny_fasta,
        )
        result = compute_gap_gc_content(sample_gap_df, "grch38")
        labels = result["gc_label"].to_list()
        assert labels[0] == "AT-rich"  # 0%
        assert labels[1] == "GC-rich"  # 100%

    def test_missing_fasta_returns_null(
        self, sample_gap_df: pl.DataFrame, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """FASTA 파일이 없을 때 gc_pct가 모두 null이어야 한다."""
        monkeypatch.setattr(
            "src.REPORT.gap_gc._resolve_fasta_path",
            lambda _gb: None,
        )
        result = compute_gap_gc_content(sample_gap_df, "grch37")

        assert "gc_pct" in result.columns
        assert result["gc_pct"].null_count() == result.height
        assert all(label == "N/A" for label in result["gc_label"].to_list())

    def test_unknown_chrom_returns_null(
        self, tiny_fasta: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """FASTA에 없는 염색체의 GC%는 null이어야 한다."""
        monkeypatch.setattr(
            "src.REPORT.gap_gc._resolve_fasta_path",
            lambda _gb: tiny_fasta,
        )
        df = pl.DataFrame({
            "seqname": ["99"],
            "start": [1],
            "end": [10],
            "fraction": [0.0],
        })
        result = compute_gap_gc_content(df, "grch38")
        assert result["gc_pct"][0] is None

    def test_all_n_region(
        self, tiny_fasta: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """N만으로 구성된 영역의 GC%는 null이어야 한다."""
        monkeypatch.setattr(
            "src.REPORT.gap_gc._resolve_fasta_path",
            lambda _gb: tiny_fasta,
        )
        df = pl.DataFrame({
            "seqname": ["4"],
            "start": [1],
            "end": [10],
            "fraction": [0.0],
        })
        result = compute_gap_gc_content(df, "grch38")
        assert result["gc_pct"][0] is None
        assert result["gc_label"][0] == "N/A"
