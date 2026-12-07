"""FastAPI integration tests for packaged pages and upload handling."""

import asyncio
from datetime import datetime
from pathlib import Path

import httpx

from src.app import services
from src.app.main import app
from src.app.routers import api


def test_dashboard_and_openapi_render() -> None:
    async def request_pages() -> tuple[httpx.Response, httpx.Response]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get("/"), await client.get("/openapi.json")

    dashboard, openapi = asyncio.run(request_pages())

    assert dashboard.status_code == 200
    assert "clin-bed" in dashboard.text.lower()
    assert openapi.status_code == 200
    assert "/api/report/compare" in openapi.json()["paths"]


def test_compare_api_preserves_duplicate_filenames(
    tmp_path: Path,
    monkeypatch,
) -> None:
    store = services.JobStore(tmp_path / "jobs.sqlite3")
    captured_paths: list[Path] = []

    def fake_compare(job_id: str, bed_paths: list[Path], *args, **kwargs) -> Path:
        captured_paths.extend(bed_paths)
        report = tmp_path / "compare.html"
        report.write_text("ok", encoding="utf-8")
        store.update_job(
            job_id,
            status="completed",
            completed_at=datetime.now(),
            html_path=report,
        )
        return report

    async def immediate_threadpool(func, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr(api, "job_store", store)
    monkeypatch.setattr(services, "_UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(api, "run_compare_report_job", fake_compare)
    monkeypatch.setattr(api, "run_in_threadpool", immediate_threadpool)

    async def upload_panels() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post(
                "/api/report/compare",
                files=[
                    ("bed_files", ("same.bed", b"chr1\t0\t10\n", "text/plain")),
                    ("bed_files", ("same.bed", b"chr2\t20\t30\n", "text/plain")),
                ],
                data={"genome_build": "grch38"},
            )

    response = asyncio.run(upload_panels())

    assert response.status_code == 200
    assert len(captured_paths) == 2
    assert captured_paths[0] != captured_paths[1]
    assert [path.read_bytes() for path in captured_paths] == [
        b"chr1\t0\t10\n",
        b"chr2\t20\t30\n",
    ]
