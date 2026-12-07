"""Transcript-aware BED normalization regressions for explicit padding."""

from pathlib import Path

import polars as pl
import pytest

from src.REPORT import mane_coverage
from src.REPORT.padded_bed import normalize_transcript_aware_bed, read_fai_lengths
from src.REPORT.provenance import PADDING_NORMALIZATION_VERSION, make_provenance


def _cds_row(
    chrom: str,
    start: int,
    end: int,
    gene_id: str,
    transcript_id: str,
    *tags: str,
) -> dict:
    return {
        "seqname": chrom,
        "start": start,
        "end": end,
        "gene_id": gene_id,
        "transcript_id": transcript_id,
        "tags": list(tags),
    }


def _bed_rows(bedtool) -> list[tuple[str, int, int]]:
    return sorted(
        (feature.chrom, int(feature.start), int(feature.end)) for feature in bedtool
    )


def test_transcript_aware_normalization_uses_raw_union_and_preserves_remainder(
    tmp_path: Path,
) -> None:
    fai = tmp_path / "reference.fai"
    fai.write_text("1\t1000\nMT\t100\n", encoding="utf-8")
    bed = tmp_path / "panel.bed"
    raw = (
        "chr1\t95\t105\n"
        "1\t105\t110\n"
        "chr1\t110\t120\n"
        "chr1\t200\t210\n"
        "chr1\t300\t305\n"
        "1\t500\t510\n"
        "chr1\t600\t605\n"
        "1\t605\t610\n"
        "chr1\t700\t710\n"
        "1\t0\t3\n"
        "chr1\t997\t1000\n"
        "MT\t20\t30\n"
    )
    bed.write_text(raw, encoding="utf-8")
    reference = pl.DataFrame([
        _cds_row("chr1", 101, 110, "G1", "MANE1", "MANE_Select"),
        _cds_row("chr1", 201, 210, "G1", "MPC1", "MANE_Plus_Clinical"),
        # Fully covered alternative CDS split across three BED rows.
        _cds_row("chr1", 111, 120, "G1", "ALT_FULL"),
        # Partial alternative CDS must not trigger exon padding.
        _cds_row("chr1", 301, 310, "G1", "ALT_PARTIAL"),
        # No MANE/MPC on G2: a fully covered alternative exon is still eligible.
        _cds_row("chr1", 601, 610, "G2", "ALT_NO_MANE"),
        # Same coordinates and gene name are irrelevant: gene_id differs from G1.
        _cds_row("chr1", 701, 720, "G1", "MANE2", "MANE_Select"),
        _cds_row("chr1", 701, 710, "G3", "ALT_OTHER_GENE"),
        _cds_row("chr1", 1, 3, "G4", "MANE_START", "MANE_Select"),
        _cds_row("chr1", 998, 1000, "G5", "MANE_END", "MANE_Select"),
        _cds_row("chrM", 21, 30, "GM", "MANE_MT", "MANE_Select"),
        # UTR/non-CDS-like BED sequence has no CDS reference and stays as-is.
    ])

    result = normalize_transcript_aware_bed(bed, reference, fai, 5)

    assert _bed_rows(result) == [
        ("chr1", 0, 8),
        ("chr1", 95, 125),
        ("chr1", 195, 215),
        ("chr1", 300, 305),
        ("chr1", 500, 510),
        ("chr1", 595, 615),
        ("chr1", 695, 715),
        ("chr1", 992, 1000),
        ("chrM", 15, 35),
    ]
    assert bed.read_text(encoding="utf-8") == raw


def test_padding_retains_unknown_contigs_and_rejects_invalid_reference_bounds(
    tmp_path: Path,
) -> None:
    fai = tmp_path / "reference.fai"
    fai.write_text("1\t100\n", encoding="utf-8")
    reference = pl.DataFrame([
        _cds_row("chr1", 1, 10, "G1", "T1", "MANE_Select"),
    ])

    bed = tmp_path / "unknown.bed"
    bed.write_text(
        "chr15_KI270850v1_alt\t5\t10\nchr15_KI270850v1_alt\t8\t20\nchr1\t2\t8\n",
        encoding="utf-8",
    )
    result = normalize_transcript_aware_bed(bed, reference, fai, 2)
    assert _bed_rows(result) == [("chr1", 0, 10), ("chr15_KI270850v1_alt", 5, 20)]

    reference_off_fai = pl.DataFrame([
        _cds_row("chrUn", 1, 10, "G1", "T1", "MANE_Select"),
    ])
    bed.write_text("1\t2\t8\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not present in the configured FASTA .fai"):
        normalize_transcript_aware_bed(bed, reference_off_fai, fai, 2)

    bed.write_text("1\t90\t101\n", encoding="utf-8")
    with pytest.raises(ValueError, match="beyond contig"):
        normalize_transcript_aware_bed(bed, reference, fai, 2)


def test_fully_covered_alternative_cds_extends_partial_mane_coverage(
    tmp_path: Path,
) -> None:
    fai = tmp_path / "reference.fai"
    fai.write_text("1\t1000\n", encoding="utf-8")
    bed = tmp_path / "panel.bed"
    bed.write_text("chr1\t100\t120\n", encoding="utf-8")
    reference = pl.DataFrame([
        _cds_row("chr1", 101, 110, "G1", "MANE", "MANE_Select"),
        # [105, 120) is fully covered by raw BED and contributes [110, 120)
        # beyond this gene's MANE union [100, 110).
        _cds_row("chr1", 106, 120, "G1", "ALT"),
    ])

    result = normalize_transcript_aware_bed(bed, reference, fai, 5)

    assert _bed_rows(result) == [("chr1", 95, 125)]
    assert bed.read_text(encoding="utf-8") == "chr1\t100\t120\n"


def test_fai_aliases_and_build_specific_configured_indices(tmp_path, monkeypatch) -> None:
    import copy
    config=copy.deepcopy(mane_coverage.CONFIG)
    for item in config['datasets']:
        if item['name'] in ['fastaV37', 'fastaV38']:
            fai=tmp_path/(item['name']+'.fa.fai')
            fai.write_text('chr1\t1000\t0\t60\t61\nchrM\t100\t0\t60\t61\n')
            item['index']=str(fai)
    monkeypatch.setattr(mane_coverage, 'CONFIG', config)
    for build in ("grch37", "grch38"):
        fai_path = mane_coverage._resolve_fai_path(build)
        lengths = read_fai_lengths(fai_path)
        assert lengths["1"][1] > 0
        assert lengths["mt"][1] > 0
        assert fai_path.name.endswith(".fa.fai")


def test_all_cds_loader_retains_non_mane_basic_transcripts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    gtf_path = tmp_path / "mini.gtf"
    gtf_path.write_text(
        'chr1\tHAVANA\tCDS\t10\t20\t.\t+\t0\tgene_id "ENSG1.1"; '
        'transcript_id "ENST1.1"; gene_name "GENE1"; tag "basic";\n'
        'chr1\tHAVANA\tCDS\t30\t40\t.\t+\t0\tgene_id "ENSG2.1"; '
        'transcript_id "ENST2.1"; gene_name "GENE2"; tag "MANE_Select";\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(mane_coverage, "_resolve_gtf_path", lambda _build: str(gtf_path))
    monkeypatch.setattr(mane_coverage, "find_root", lambda *_args, **_kwargs: tmp_path)
    monkeypatch.setattr(
        mane_coverage,
        "get_or_compute",
        lambda **kwargs: kwargs["compute_fn"](),
    )

    all_cds = mane_coverage.load_all_cds_gtf("grch38").df

    assert all_cds["transcript_id"].to_list() == ["ENST1.1", "ENST2.1"]
    assert all_cds["tags"].to_list() == [["basic"], ["MANE_Select"]]


def test_padding_provenance_records_normalization_rule_version(tmp_path: Path) -> None:
    bed = tmp_path / "panel.bed"
    bed.write_text("chr1\t10\t20\n", encoding="utf-8")

    raw = make_provenance(bed, "grch38", 0, "test")
    padded = make_provenance(bed, "grch38", 5, "test")

    assert "padding_normalization_version" not in raw
    assert padded["padding_normalization_version"] == PADDING_NORMALIZATION_VERSION
