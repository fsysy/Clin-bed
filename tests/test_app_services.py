"""Regression tests for web upload and persistent job services."""

import asyncio
import gzip
from io import BytesIO
from datetime import datetime
from pathlib import Path

import pytest

from src.app import services


def test_same_upload_name_is_stored_without_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(services, "_UPLOAD_DIR", tmp_path)

    first = services.save_upload(b"panel-one", "same.bed", "job-1")
    second = services.save_upload(b"panel-two", "same.bed", "job-1")

    assert first != second
    assert first.read_bytes() == b"panel-one"
    assert second.read_bytes() == b"panel-two"


def test_job_store_persists_jobs_across_instances(tmp_path: Path) -> None:
    database = tmp_path / "jobs.sqlite3"
    first_store = services.JobStore(database)
    job_id = first_store.create_job("clinvar", "panel.bed", "grch38")
    first_store.update_job(
        job_id,
        status="completed",
        completed_at=datetime(2026, 8, 24, 12, 30),
        html_path="/tmp/report.html",
    )

    restored = services.JobStore(database).get_job(job_id)

    assert restored is not None
    assert restored["status"] == "completed"
    assert restored["completed_at"] == datetime(2026, 8, 24, 12, 30)
    assert restored["html_path"] == "/tmp/report.html"


def test_decompress_bed_gz_enforces_expanded_size_limit(tmp_path: Path) -> None:
    source = tmp_path / "large.bed.gz"
    with gzip.open(source, "wb") as handle:
        handle.write(b"chr1\t0\t10\n" * 20)

    with pytest.raises(ValueError, match="decompressed size"):
        services.decompress_bed_gz(source, max_decompressed_bytes=32)

    assert not (tmp_path / "large.bed").exists()


def test_save_upload_file_streams_and_rejects_oversize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class AsyncUpload:
        filename = "panel.bed"

        def __init__(self, content: bytes) -> None:
            self.file = BytesIO(content)

        async def read(self, size: int) -> bytes:
            return self.file.read(size)

        async def close(self) -> None:
            self.file.close()

    monkeypatch.setattr(services, "_UPLOAD_DIR", tmp_path)
    upload = AsyncUpload(b"x" * 33)

    with pytest.raises(ValueError, match="maximum upload size"):
        asyncio.run(
            services.save_upload_file(
                upload,
                "job-2",
                max_upload_bytes=32,
            )
        )

    assert list((tmp_path / "job-2").glob("*")) == []


def test_nonzero_padding_is_passed_to_pipeline_without_replacing_source_bed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "manufacturer.bed"
    source.write_bytes(b"chr1\t10\t20\n")
    store = services.JobStore(tmp_path / "jobs.sqlite3")
    monkeypatch.setattr(services, "job_store", store)
    monkeypatch.setattr(services, "_OUTPUT_DIR", tmp_path / "output")
    captured: dict[str, object] = {}

    def fake_run_report(**kwargs):
        captured.update(kwargs)
        report = tmp_path / "report.html"
        report.write_text("ok", encoding="utf-8")
        return report

    monkeypatch.setattr("src.REPORT.main.run_report", fake_run_report)
    job_id = store.create_job("clinvar", source.name, "grch38")
    services.run_clinvar_report(job_id, source, "grch38", padding=20)

    assert captured["bed_path"] == source
    assert captured["padding"] == 20
    assert source.read_bytes() == b"chr1\t10\t20\n"
