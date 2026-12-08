"""REST API endpoints for report generation.

All endpoints are documented via OpenAPI (Swagger UI at /docs, ReDoc at /redoc).
"""

from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from src.CONFIG.loader import CONFIG
from src.app.schemas import JobListResponse, JobStatus, ReportResponse
from src.app.services import (
    build_download_zip,
    integrated_export_path,
    job_store,
    run_acmg_report_job,
    run_clinvar_report,
    run_compare_report_job,
    run_igv_report,
    run_integrated_report_job,
    run_mane_report_job,
    save_upload_file,
)

router = APIRouter(prefix="/api", tags=["Report API"])


@router.post(
    "/report/clinvar",
    response_model=ReportResponse,
    summary="ClinVar Pathogenic Variant Coverage Report",
    description=(
        "Upload a BED file to generate a ClinVar pathogenic variant "
        "coordinate-inclusion report for selected genes, with raw BED and combined "
        "(raw BED plus primary and MANE Plus Clinical reference) results. "
        "Returns URLs to view and download the result."
    ),
)
async def create_clinvar_report(
    bed_file: UploadFile = File(..., description="Panel BED file (GRCh37/GRCh38)"),
    genome_build: str = Form("grch38", description="Reference genome: grch37 or grch38"),
    padding: int = Form(0, description="ClinVar reference flanks in bp (0-30; default 0; manuscript 20). Raw BED and exon/CDS completeness remain unpadded.", ge=0, le=30),
) -> ReportResponse:
    _validate_bed_file(bed_file)

    if genome_build not in ("grch37", "grch38"):
        raise HTTPException(status_code=422, detail="genome_build must be grch37 or grch38")

    job_id = job_store.create_job("clinvar", bed_file.filename or "unknown.bed", genome_build)
    bed_path = await _save_upload_or_error(bed_file, job_id)

    try:
        await run_in_threadpool(
            run_clinvar_report, job_id, bed_path, genome_build, padding=padding
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Report generation failed for job {job_id}",
        ) from exc

    return ReportResponse(
        job_id=job_id,
        status="completed",
        report_type="clinvar",
        bed_filename=bed_file.filename or "unknown.bed",
        html_url=f"/report/{job_id}",
        download_url=f"/api/report/{job_id}/download",
    )


@router.post(
    "/report/mane",
    response_model=ReportResponse,
    summary="MANE Transcript Coverage Report",
    description=(
        "Upload a BED file to generate a MANE transcript CDS coverage "
        "analysis report. Optionally specify genome build and feature type."
    ),
)
async def create_mane_report(
    bed_file: UploadFile = File(..., description="Panel BED file (GRCh37/GRCh38)"),
    genome_build: str = Form("grch38", description="Reference genome: grch37 or grch38"),
    feature: str = Form("CDS", description="GTF feature type: CDS or exon"),
    padding: int = Form(0, description="ClinVar reference flanks in bp (0-30; default 0; manuscript 20). Raw BED and exon/CDS completeness remain unpadded.", ge=0, le=30),
    include_clinical_plus: str = Form("false", description="Show a separate Plus Clinical completeness section. ClinVar reference regions include Plus Clinical regardless of this setting."),
    normalization_padding_bp: int = Form(0, description="Legacy alias for ClinVar reference padding (0-200 for compatibility). Prefer padding; nonzero values must agree. Does not pad the raw BED or exon/CDS features.", ge=0, le=200),
    exon_cover_pct: float = Form(0.5, description="Raw gene feature-bp selection threshold (>=; features require 100% for completeness)", ge=0.0, le=1.0),
) -> ReportResponse:
    _validate_bed_file(bed_file)

    if genome_build not in ("grch37", "grch38"):
        raise HTTPException(status_code=422, detail="genome_build must be grch37 or grch38")
    if feature not in ("CDS", "exon"):
        raise HTTPException(status_code=422, detail="feature must be CDS or exon")

    clinical_plus_flag = include_clinical_plus.lower() in ("true", "on", "1")
    norm_padding = normalization_padding_bp or None
    norm_threshold = exon_cover_pct

    job_id = job_store.create_job("mane", bed_file.filename or "unknown.bed", genome_build)
    bed_path = await _save_upload_or_error(bed_file, job_id)

    try:
        await run_in_threadpool(
            run_mane_report_job,
            job_id, bed_path, genome_build, feature=feature, padding=padding,
            include_clinical_plus=clinical_plus_flag,
            normalization_padding_bp=norm_padding,
            exon_cover_pct=norm_threshold,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Report generation failed for job {job_id}",
        ) from exc

    return ReportResponse(
        job_id=job_id,
        status="completed",
        report_type="mane",
        bed_filename=bed_file.filename or "unknown.bed",
        html_url=f"/report/{job_id}",
        download_url=f"/api/report/{job_id}/download",
    )


@router.post(
    "/report/integrated",
    response_model=ReportResponse,
    summary="Integrated Coverage Report (ClinVar + MANE)",
    description=(
        "Upload a BED file to generate an integrated report combining "
        "ClinVar pathogenic variant coverage and MANE CDS coverage "
        "into a single gene-level analysis."
    ),
)
async def create_integrated_report(
    bed_file: UploadFile = File(..., description="Panel BED file (GRCh37/GRCh38)"),
    genome_build: str = Form("grch38", description="Reference genome: grch37 or grch38"),
    feature: str = Form("CDS", description="GTF feature type: CDS or exon"),
    padding: int = Form(0, description="ClinVar reference flanks in bp (0-30; default 0; manuscript 20). Raw BED and exon/CDS completeness remain unpadded.", ge=0, le=30),
    exon_cover_pct: float = Form(0.5, description="Raw gene feature-bp selection threshold (>=; features require 100% for completeness)", ge=0.0, le=1.0),
) -> ReportResponse:
    _validate_bed_file(bed_file)

    if genome_build not in ("grch37", "grch38"):
        raise HTTPException(status_code=422, detail="genome_build must be grch37 or grch38")
    if feature not in ("CDS", "exon"):
        raise HTTPException(status_code=422, detail="feature must be CDS or exon")

    job_id = job_store.create_job("integrated", bed_file.filename or "unknown.bed", genome_build)
    bed_path = await _save_upload_or_error(bed_file, job_id)

    try:
        await run_in_threadpool(
            run_integrated_report_job,
            job_id,
            bed_path,
            genome_build,
            feature=feature,
            padding=padding,
            exon_cover_pct=exon_cover_pct,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Report generation failed for job {job_id}",
        ) from exc

    return ReportResponse(
        job_id=job_id,
        status="completed",
        report_type="integrated",
        bed_filename=bed_file.filename or "unknown.bed",
        html_url=f"/report/{job_id}",
        download_url=f"/api/report/{job_id}/download",
    )


@router.post(
    "/report/acmg",
    response_model=ReportResponse,
    summary="ACMG Secondary Findings Coverage Report",
    description=(
        "Upload a BED file to generate ACMG Secondary Findings (SF) "
        "gene-focused coverage report."
    ),
)
async def create_acmg_report(
    bed_file: UploadFile = File(..., description="Panel BED file (GRCh37/GRCh38)"),
    sf_version: str = Form("v3.3", description="ACMG SF version: v3.2 (2023, 81 genes) or v3.3 (2025, 84 genes)"),
    genome_build: str = Form("grch38", description="Reference genome: grch37 or grch38"),
    padding: int = Form(0, description="ClinVar reference flanks in bp (0-30; default 0; manuscript 20). Raw BED and exon/CDS completeness remain unpadded.", ge=0, le=30),
    include_clinical_plus: str = Form("false", description="Show a separate Plus Clinical completeness section. ClinVar reference regions include Plus Clinical regardless of this setting."),
    exon_cover_pct: float = Form(0.5, description="Raw gene feature-bp selection threshold (>=; features require 100% for completeness)", ge=0.0, le=1.0),
) -> ReportResponse:
    _validate_bed_file(bed_file)

    if genome_build not in ("grch37", "grch38"):
        raise HTTPException(status_code=422, detail="genome_build must be grch37 or grch38")
    if sf_version not in ("v3.2", "v3.3"):
        raise HTTPException(status_code=422, detail="sf_version must be v3.2 or v3.3")

    clinical_plus_flag = include_clinical_plus.lower() in ("true", "on", "1")

    job_id = job_store.create_job("acmg", bed_file.filename or "unknown.bed", genome_build)
    bed_path = await _save_upload_or_error(bed_file, job_id)

    try:
        await run_in_threadpool(
            run_acmg_report_job,
            job_id, bed_path, sf_version=sf_version, genome_build=genome_build,
            padding=padding, include_clinical_plus=clinical_plus_flag,
            exon_cover_pct=exon_cover_pct,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Report generation failed for job {job_id}",
        ) from exc

    return ReportResponse(
        job_id=job_id,
        status="completed",
        report_type="acmg",
        bed_filename=bed_file.filename or "unknown.bed",
        html_url=f"/report/{job_id}",
        download_url=f"/api/report/{job_id}/download",
    )


@router.post(
    "/report/compare",
    response_model=ReportResponse,
    summary="Multi-Panel Benchmarking Report",
    description=(
        "Upload 2-3 BED files to compare panel coverage. "
        "Generates overlap analysis, ranking, and gene-level comparison."
    ),
)
async def create_compare_report(
    bed_files: list[UploadFile] = File(
        ..., description="2-3 Panel BED files for comparison"
    ),
    genome_build: str = Form("grch38", description="Reference genome: grch37 or grch38"),
    padding: int = Form(0, description="ClinVar reference flanks in bp (0-30; default 0; manuscript 20). Raw BED and exon/CDS completeness remain unpadded.", ge=0, le=30),
    normalization_padding_bp: int = Form(0, description="Legacy alias for ClinVar reference padding (0-200 for compatibility). Prefer padding; nonzero values must agree. Does not pad the raw BED or exon/CDS features.", ge=0, le=200),
    exon_cover_pct: float = Form(0.5, description="Raw gene feature-bp selection threshold (>=; features require 100% for completeness)", ge=0.0, le=1.0),
) -> ReportResponse:
    if len(bed_files) < 2 or len(bed_files) > 3:
        raise HTTPException(
            status_code=422,
            detail="Must upload 2-3 BED files.",
        )

    for bf in bed_files:
        _validate_bed_file(bf)

    if genome_build not in ("grch37", "grch38"):
        raise HTTPException(status_code=422, detail="genome_build must be grch37 or grch38")

    norm_padding = normalization_padding_bp or None
    norm_threshold = exon_cover_pct

    filenames = [bf.filename or "unknown.bed" for bf in bed_files]
    job_id = job_store.create_job("compare", " vs ".join(filenames), genome_build)

    bed_paths = []
    for bf in bed_files:
        path = await _save_upload_or_error(bf, job_id)
        bed_paths.append(path)

    try:
        await run_in_threadpool(
            run_compare_report_job,
            job_id,
            bed_paths,
            genome_build,
            padding=padding,
            normalization_padding_bp=norm_padding,
            exon_cover_pct=norm_threshold,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Report generation failed for job {job_id}",
        ) from exc

    return ReportResponse(
        job_id=job_id,
        status="completed",
        report_type="compare",
        bed_filename=" vs ".join(filenames),
        html_url=f"/report/{job_id}",
        download_url=f"/api/report/{job_id}/download",
    )


@router.get(
    "/report/{job_id}",
    response_model=JobStatus,
    summary="Get Report Job Status",
    description="Retrieve the current status of a report generation job.",
)
async def get_report_status(job_id: str) -> JobStatus:
    job = job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return JobStatus(**{k: v for k, v in job.items() if k in JobStatus.model_fields})


@router.get(
    "/report/{job_id}/download",
    summary="Download Report HTML",
    description="Download the generated HTML report file.",
    response_class=FileResponse,
)
async def download_report(job_id: str, inline: bool = False) -> FileResponse:
    job = job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    if job["status"] != "completed":
        raise HTTPException(status_code=400, detail=f"Job {job_id} is not completed (status: {job['status']})")

    html_path = Path(job["html_path"])
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Report file not found on disk")

    if inline:
        return FileResponse(path=str(html_path), media_type="text/html")
    return FileResponse(
        path=str(html_path),
        filename=html_path.name,
        media_type="text/html",
    )


@router.get(
    "/report/{job_id}/download-all",
    summary="Download All Report Files (ZIP)",
    description=(
        "Bundle all output files (HTML report, IGV reports, VCF, TSV, BED) "
        "into a ZIP archive. Generates IGV report on-demand if not already present."
    ),
    response_class=FileResponse,
)
async def download_all(job_id: str) -> FileResponse:
    job = job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    if job["status"] != "completed":
        raise HTTPException(status_code=400, detail=f"Job {job_id} is not completed")

    genome_build = job.get("genome_build", "grch38")

    try:
        zip_path = await run_in_threadpool(
            build_download_zip, job_id, genome_build
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"ZIP creation failed: {exc}") from exc

    return FileResponse(
        path=str(zip_path),
        filename=zip_path.name,
        media_type="application/zip",
    )


def _integrated_export_response(job_id: str, kind: str, media_type: str) -> FileResponse:
    try:
        path = integrated_export_path(job_id, kind)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return FileResponse(path=str(path), filename=f"{job_id}_{path.name}", media_type=media_type)


@router.get(
    "/report/{job_id}/summary-excel",
    summary="Download Integrated Summary Excel",
    description="Summary workbook of an integrated report (completeness, missing regions, ClinVar inclusion, conditions).",
    response_class=FileResponse,
)
async def download_summary_excel(job_id: str) -> FileResponse:
    return _integrated_export_response(
        job_id, "excel", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@router.get(
    "/report/{job_id}/bed-files",
    summary="Download Integrated BED Files (ZIP)",
    description="reference, combined, missing primary, missing flank and missing Plus-specific BED files.",
    response_class=FileResponse,
)
async def download_bed_files(job_id: str) -> FileResponse:
    return _integrated_export_response(job_id, "bed", "application/zip")


@router.get(
    "/jobs",
    response_model=JobListResponse,
    summary="List All Report Jobs",
    description="List all report generation jobs with their statuses.",
)
async def list_jobs() -> JobListResponse:
    jobs = job_store.list_jobs()
    statuses = [
        JobStatus(**{k: v for k, v in j.items() if k in JobStatus.model_fields})
        for j in jobs
    ]
    return JobListResponse(jobs=statuses, total=len(statuses))


@router.post(
    "/report/{job_id}/igv",
    summary="Generate IGV Report (On-Demand)",
    description=(
        "Generate interactive IGV genome view reports for uncovered regions "
        "of a completed report. Returns list of generated HTML file URLs."
    ),
)
async def create_igv_report(job_id: str) -> dict:
    job = job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    if job["status"] != "completed":
        raise HTTPException(status_code=400, detail=f"Job {job_id} is not completed")
    if job.get("report_type") not in ("clinvar", "mane"):
        raise HTTPException(
            status_code=400,
            detail="IGV reports are only available for ClinVar and MANE reports",
        )

    genome_build = job.get("genome_build", "grch38")

    try:
        html_files = await run_in_threadpool(
            run_igv_report, job_id, genome_build
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"IGV report generation failed: {exc}") from exc

    download_urls = [
        f"/api/report/{job_id}/igv/{f.name}" for f in html_files
    ]
    return {
        "job_id": job_id,
        "igv_files": download_urls,
        "total_pages": len(html_files),
    }


@router.get(
    "/report/{job_id}/igv/{filename}",
    summary="Download IGV Report Page",
    description="Download a specific IGV report HTML page.",
    response_class=FileResponse,
)
async def download_igv_report(job_id: str, filename: str) -> FileResponse:
    job = job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    safe_name = Path(filename).name
    if not safe_name or safe_name != filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    from src.CONFIG.loader import find_root, CONFIG as app_config
    root = find_root(__file__, "config.toml")
    app_cfg = app_config.get("app", {})
    output_base = root / app_cfg.get("output_dir", "output/web")
    igv_dir = (output_base / job_id / "igv").resolve()
    igv_path = (igv_dir / safe_name).resolve()

    if not igv_path.is_relative_to(igv_dir):
        raise HTTPException(status_code=400, detail="Invalid filename")
    if not igv_path.exists():
        raise HTTPException(status_code=404, detail=f"IGV report file not found: {safe_name}")

    return FileResponse(
        path=str(igv_path),
        media_type="text/html",
    )


_MAX_UPLOAD_BYTES = int(CONFIG.get("app", {}).get("max_upload_bytes", 100 * 1024 * 1024))


async def _save_upload_or_error(bed_file: UploadFile, job_id: str) -> Path:
    """Stream an upload to its job directory and map limit errors to HTTP."""
    try:
        return await save_upload_file(
            bed_file,
            job_id,
            max_upload_bytes=_MAX_UPLOAD_BYTES,
        )
    except ValueError as exc:
        job_store.update_job(job_id, status="failed", error=str(exc))
        status_code = 413 if "maximum upload size" in str(exc) else 400
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc


def _validate_bed_file(bed_file: UploadFile) -> None:
    if not bed_file.filename:
        raise HTTPException(status_code=422, detail="Filename is required")
    if not bed_file.filename.lower().endswith((".bed", ".bed.gz", ".tsv", ".txt")):
        raise HTTPException(
            status_code=422,
            detail="File must be a BED file (.bed, .bed.gz, .tsv, .txt)",
        )
