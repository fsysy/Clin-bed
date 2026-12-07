"""batch_stats unit tests — focused on pure utility functions."""

import tempfile
from pathlib import Path

import pytest

from src.REPORT.batch_stats import _bed_total_bp


def _write_bed(lines: list[str]) -> Path:
    tmp = tempfile.NamedTemporaryFile(suffix=".bed", delete=False, mode="w")
    tmp.write("\n".join(lines) + "\n")
    tmp.flush()
    return Path(tmp.name)


class TestBedTotalBp:
    def test_simple_non_overlapping(self) -> None:
        bed = _write_bed([
            "chr1\t100\t200",
            "chr1\t300\t400",
        ])
        assert _bed_total_bp(bed) == 200

    def test_overlapping_intervals_merged(self) -> None:
        bed = _write_bed([
            "chr1\t100\t300",
            "chr1\t200\t400",
        ])
        assert _bed_total_bp(bed) == 300

    def test_contained_interval_not_double_counted(self) -> None:
        bed = _write_bed([
            "chr1\t100\t500",
            "chr1\t200\t300",
        ])
        assert _bed_total_bp(bed) == 400

    def test_multi_chrom_independent(self) -> None:
        bed = _write_bed([
            "chr1\t0\t100",
            "chr2\t0\t100",
            "chr1\t50\t150",  # overlaps chr1 first interval
        ])
        # chr1: merge [0,100]+[50,150] → [0,150] = 150bp; chr2: 100bp → total 250
        assert _bed_total_bp(bed) == 250

    def test_header_lines_skipped(self) -> None:
        bed = _write_bed([
            "# comment",
            "track name=foo",
            "chr1\t0\t100",
        ])
        assert _bed_total_bp(bed) == 100

    def test_empty_bed(self) -> None:
        bed = _write_bed([])
        assert _bed_total_bp(bed) == 0

    def test_adjacent_intervals_merged(self) -> None:
        bed = _write_bed([
            "chr1\t0\t100",
            "chr1\t100\t200",
        ])
        assert _bed_total_bp(bed) == 200


class TestCacheKey:
    def test_cache_key_reflects_clnsig_prefixes(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        from src.REPORT.batch_stats import _cache_key
        import src.REPORT.batch_stats as bs

        bed_file = tmp_path / "test.bed"
        clinvar_file = tmp_path / "clinvar.vcf.gz"
        gtf_file = tmp_path / "test.gtf.gz"
        bed_file.write_text("chr1\t100\t200\n")
        clinvar_file.write_text("##fileformat=VCFv4.2\n")
        gtf_file.write_text("##gff-version 2\n")

        monkeypatch.setattr(
            bs, "CONFIG", {"report": {"pathogenic_clnsig_prefixes": ["Pathogenic"]}}
        )
        key1 = _cache_key(bed_file, clinvar_file, gtf_file)

        monkeypatch.setattr(
            bs,
            "CONFIG",
            {"report": {"pathogenic_clnsig_prefixes": ["Pathogenic", "Likely_pathogenic"]}},
        )
        key2 = _cache_key(bed_file, clinvar_file, gtf_file)

        # Keys should differ when prefixes change
        assert key1 != key2

        # Order of prefixes in list should not change key (sorted)
        monkeypatch.setattr(
            bs,
            "CONFIG",
            {"report": {"pathogenic_clnsig_prefixes": ["Likely_pathogenic", "Pathogenic"]}},
        )
        key3 = _cache_key(bed_file, clinvar_file, gtf_file)
        assert key2 == key3

