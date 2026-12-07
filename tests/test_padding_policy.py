"""Regression tests for the raw-BED primary analysis policy."""

import inspect
import json
from pathlib import Path

import httpx
import polars as pl
import pytest

from src.CONFIG.loader import CONFIG
from src.REPORT.clinvar_pipeline import intersect_clinvar_variants
from src.REPORT.acmg_main import run_acmg_report
from src.REPORT.batch_main import run_batch_report
from src.REPORT.compare_main import run_compare_report
from src.REPORT.compare_stats import run_all_panels
from src.REPORT.batch_stats import _cache_key
from src.REPORT.integrated_main import run_integrated_report
from src.REPORT.main import run_report
from src.REPORT.mane_coverage import build_mane_result, compute_bed_coverage
from src.REPORT.mane_coverage import DEFAULT_PRIMARY_CDS_THRESHOLD
from src.REPORT.mane_main import run_mane_report
from src.REPORT.provenance import (
    POST_HOC_PADDING_LABEL,
    PADDING_NORMALIZATION_VERSION,
    RAW_ANALYSIS_LABEL,
    guard_output_directory,
    make_provenance,
    sha256_file,
)
from src.app.main import app


def test_all_primary_signatures_default_to_zero() -> None:
    assert inspect.signature(run_report).parameters["padding"].default == 0
    assert inspect.signature(run_acmg_report).parameters["padding"].default == 0
    assert inspect.signature(run_batch_report).parameters["padding"].default == 0
    assert inspect.signature(run_compare_report).parameters[
        "normalization_padding_bp"
    ].default == 0
    assert inspect.signature(intersect_clinvar_variants).parameters[
        "normalization_padding_bp"
    ].default == 0
    assert inspect.signature(compute_bed_coverage).parameters[
        "normalization_padding_bp"
    ].default == 0
    assert inspect.signature(build_mane_result).parameters[
        "normalization_padding_bp"
    ].default == 0
    assert inspect.signature(run_mane_report).parameters[
        "normalization_padding_bp"
    ].default == 0
    assert inspect.signature(run_integrated_report).parameters["padding"].default == 0
    assert inspect.signature(run_all_panels).parameters[
        "normalization_padding_bp"
    ].default == 0
    assert CONFIG["report"]["normalization_padding_bp"] == 0
    assert CONFIG["report"]["mane_cds_coverage_threshold"] == 0.5
    assert DEFAULT_PRIMARY_CDS_THRESHOLD == 0.5


def test_provenance_records_exact_source_and_effective_policy(tmp_path: Path) -> None:
    bed = tmp_path / "manufacturer.bed"
    bed.write_bytes(b"chr1\t10\t20\n")

    raw = make_provenance(bed, "grch38", 0, "test")
    assert raw["original_filename"] == "manufacturer.bed"
    assert raw["original_input_path"] == str(bed.resolve())
    assert raw["original_input_sha256"] == sha256_file(bed)
    assert raw["effective_padding_bp"] == 0
    assert raw["bed_as_supplied"] is True
    assert raw["analysis_label"] == RAW_ANALYSIS_LABEL

    padded = make_provenance(bed, "grch38", 20, "test", intervals_transformed=True)
    assert padded["effective_padding_bp"] == 20
    assert padded["bed_as_supplied"] is False
    assert padded["analysis_label"] == POST_HOC_PADDING_LABEL
    assert sha256_file(bed) == raw["original_input_sha256"]


def test_output_directory_cannot_mix_raw_and_post_hoc(tmp_path: Path) -> None:
    raw = {"analysis_label": RAW_ANALYSIS_LABEL, "effective_padding_bp": 0, "original_input_sha256": "a"}
    padded = {"analysis_label": POST_HOC_PADDING_LABEL, "effective_padding_bp": 20, "original_input_sha256": "a"}
    guard_output_directory(tmp_path, raw)
    with pytest.raises(FileExistsError, match="different padding analysis"):
        guard_output_directory(tmp_path, padded)


def test_padded_output_marker_records_normalization_version(tmp_path: Path) -> None:
    padded = {
        "analysis_label": POST_HOC_PADDING_LABEL,
        "effective_padding_bp": 20,
        "original_input_sha256": "a",
    }
    guard_output_directory(tmp_path, padded)
    marker = json.loads(
        (tmp_path / "analysis_provenance.json").read_text(encoding="utf-8")
    )
    assert marker["padding_normalization_version"] == PADDING_NORMALIZATION_VERSION


def test_batch_cache_key_separates_effective_padding(tmp_path: Path, monkeypatch) -> None:
    from src.REPORT import batch_stats
    fai=tmp_path/'ref.fa.fai'
    fai.write_text('chr1\t1000\t0\t60\t61\n')
    monkeypatch.setattr(batch_stats, '_resolve_fai_path', lambda _build: fai)
    bed = tmp_path / "panel.bed"
    clinvar = tmp_path / "clinvar.vcf.gz"
    gtf = tmp_path / "mane.gtf.gz"
    for path in (bed, clinvar, gtf):
        path.write_bytes(b"source")
    assert _cache_key(bed, clinvar, gtf, 0) != _cache_key(bed, clinvar, gtf, 20)


def test_batch_cache_key_separates_actual_gene_threshold(tmp_path: Path) -> None:
    sources=[tmp_path/name for name in ['panel.bed','clinvar.vcf','reference.gtf']]
    for source in sources:source.write_text('source')
    assert _cache_key(*sources,gene_threshold=.5)!=_cache_key(*sources,gene_threshold=.9)


def test_batch_padded_cache_key_includes_normalization_rule_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.REPORT import batch_stats
    fai=tmp_path/'ref.fa.fai'
    fai.write_text('chr1\t1000\t0\t60\t61\n')
    monkeypatch.setattr(batch_stats, '_resolve_fai_path', lambda _build: fai)

    bed = tmp_path / "panel.bed"
    clinvar = tmp_path / "clinvar.vcf.gz"
    gtf = tmp_path / "mane.gtf.gz"
    for path in (bed, clinvar, gtf):
        path.write_bytes(b"source")

    current = _cache_key(bed, clinvar, gtf, 20)
    monkeypatch.setattr(batch_stats, "PADDING_NORMALIZATION_VERSION", "next-rule")
    next_rule = _cache_key(bed, clinvar, gtf, 20)
    assert next_rule != current


def test_dashboard_and_openapi_expose_zero_default_not_twenty() -> None:
    async def request() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get("/")

    response = __import__("asyncio").run(request())
    assert response.status_code == 200
    assert 'name="normalization_padding_bp"' in response.text
    assert 'name="normalization_padding_bp" min="0" max="100" value="0"' in response.text
    assert 'name="normalization_padding_bp" min="0" max="100" value="20"' not in response.text
    assert response.text.count('name="exon_cover_pct"') == 4
    assert response.text.count('name="exon_cover_pct" value="0.50"') == 4
    assert 'value="0.90"' not in response.text

    openapi = app.openapi()
    for path in (
        "/api/report/mane", "/api/report/integrated",
        "/api/report/acmg", "/api/report/compare",
    ):
        request_body = openapi["paths"][path]["post"]["requestBody"]
        schema_ref = request_body["content"]["multipart/form-data"]["schema"]["$ref"]
        schema_name = schema_ref.rsplit("/", 1)[-1]
        schema = openapi["components"]["schemas"][schema_name]
        if path in ("/api/report/mane", "/api/report/compare"):
            padding_property = schema["properties"]["normalization_padding_bp"]
            assert padding_property["default"] == 0
        threshold_property = schema["properties"]["exon_cover_pct"]
        assert threshold_property["default"] == 0.5


def test_raw_and_post_hoc_endpoint_use_same_input_without_mutating_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bed = tmp_path / "panel.bed"
    original = b"1\t100\t101\n"
    bed.write_bytes(original)
    variants = pl.DataFrame({
        "CHROM": ["1"], "POS": [90], "REF": ["A"], "ALT": ["G"],
    })

    class FakeGtf:
        df = pl.DataFrame()
        gtf_path = ""

        @staticmethod
        def get_pandas_bed():
            import pandas as pd
            return pd.DataFrame({"chrom": ["1"], "start": [80], "end": [120]})

    monkeypatch.setattr("src.REPORT.mane_coverage.load_mane_gtf", lambda *_args: FakeGtf())
    fai = tmp_path / "reference.fai"
    fai.write_text("1\t1000\n", encoding="utf-8")
    all_cds = pl.DataFrame({
        "seqname": ["1"],
        "start": [90],
        "end": [120],
        "gene_id": ["G1"],
        "transcript_id": ["T1"],
        "tags": [["MANE_Select"]],
    })

    FakeGtf.df = all_cds

    class FakeAllCds:
        df = all_cds

    monkeypatch.setattr("src.REPORT.mane_coverage.load_all_cds_gtf", lambda *_args: FakeAllCds())
    monkeypatch.setattr("src.REPORT.mane_coverage._resolve_fai_path", lambda *_args: fai)
    raw = intersect_clinvar_variants(variants, bed, "grch38", "raw")
    padded = intersect_clinvar_variants(variants, bed, "grch38", "padded", 20)
    assert raw["covered"].to_list() == [False]
    assert padded["covered"].to_list() == [True]
    assert bed.read_bytes() == original


def test_padded_clinvar_endpoint_matches_chr_m_and_mt_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bed = tmp_path / "mitochondrial.bed"
    original = b"MT\t20\t21\n"
    bed.write_bytes(original)
    variants = pl.DataFrame({
        "CHROM": ["MT"], "POS": [16], "REF": ["A"], "ALT": ["G"],
    })

    class FakeGtf:
        df = pl.DataFrame()
        gtf_path = ""

    fai = tmp_path / "reference.fai"
    fai.write_text("MT\t100\n", encoding="utf-8")
    all_cds = pl.DataFrame({
        "seqname": ["chrM"],
        "start": [21],
        "end": [30],
        "gene_id": ["GM"],
        "transcript_id": ["TM"],
        "tags": [["MANE_Select"]],
    })

    FakeGtf.df = all_cds

    class FakeAllCds:
        df = all_cds

    monkeypatch.setattr("src.REPORT.mane_coverage.load_mane_gtf", lambda *_args: FakeGtf())
    monkeypatch.setattr("src.REPORT.mane_coverage.load_all_cds_gtf", lambda *_args: FakeAllCds())
    monkeypatch.setattr("src.REPORT.mane_coverage._resolve_fai_path", lambda *_args: fai)

    raw = intersect_clinvar_variants(variants, bed, "grch38", "raw")
    padded = intersect_clinvar_variants(variants, bed, "grch38", "padded", 5)

    assert raw["covered"].to_list() == [False]
    assert padded["covered"].to_list() == [True]
    assert bed.read_bytes() == original
