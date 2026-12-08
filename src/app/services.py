"""Job management service for report generation."""

import json
import logging
import sqlite3
import shutil
import uuid
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

from fastapi import UploadFile

from src.CONFIG.loader import CONFIG, find_root
from src.REPORT.provenance import validate_padding

logger = logging.getLogger(__name__)

_PROJECT_ROOT = find_root(__file__, "config.toml")
_APP_CFG = CONFIG.get("app", {})
_UPLOAD_DIR = _PROJECT_ROOT / _APP_CFG.get("upload_dir", "uploads")
_OUTPUT_DIR = _PROJECT_ROOT / _APP_CFG.get("output_dir", "output/web")
_MAX_DECOMPRESSED_BYTES = int(
    _APP_CFG.get("max_decompressed_bytes", 1024 * 1024 * 1024)
)
_UPLOAD_CHUNK_BYTES = 1024 * 1024


def _effective_padding(padding: int, normalization_padding_bp: int | None = None) -> int:
    """Resolve legacy and current padding fields to one explicit value."""
    bed_padding = validate_padding(padding)
    if normalization_padding_bp is None:
        return bed_padding
    reference_padding = validate_padding(normalization_padding_bp)
    if bed_padding and reference_padding and bed_padding != reference_padding:
        raise ValueError("padding and normalization_padding_bp must match")
    return reference_padding or bed_padding


def decompress_bed_gz(
    bed_path: Path,
    max_decompressed_bytes: int = _MAX_DECOMPRESSED_BYTES,
) -> Path:
    """Decompress a .bed.gz file to .bed in the same directory.

    bedtools does not reliably handle standard gzip-compressed BED files
    (treats them as BAM, causing 'missing SAM header' errors).
    This function ensures pybedtools always receives an uncompressed file.

    Args:
        bed_path: BED file path (may or may not be .gz).

    Returns:
        Path to uncompressed BED file (original if not .gz).
    """
    if not str(bed_path).endswith(".gz"):
        return bed_path

    import gzip

    stem = bed_path.name
    if stem.endswith(".bed.gz"):
        out_name = stem[:-3]  # remove .gz → .bed
    else:
        out_name = stem + ".decompressed.bed"

    decompressed = bed_path.parent / out_name
    if decompressed.exists():
        if decompressed.stat().st_size > max_decompressed_bytes:
            raise ValueError(
                f"BED decompressed size exceeds {max_decompressed_bytes} bytes"
            )
        return decompressed

    temporary = decompressed.with_suffix(decompressed.suffix + ".tmp")
    expanded_bytes = 0
    try:
        with gzip.open(bed_path, "rb") as fin, open(temporary, "wb") as fout:
            while chunk := fin.read(_UPLOAD_CHUNK_BYTES):
                expanded_bytes += len(chunk)
                if expanded_bytes > max_decompressed_bytes:
                    raise ValueError(
                        f"BED decompressed size exceeds {max_decompressed_bytes} bytes"
                    )
                fout.write(chunk)
        temporary.replace(decompressed)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    return decompressed


def pad_bed_file(bed_path: Path, padding: int) -> Path:
    """Expand BED regions by padding bp on each side.

    If the input is .gz, it is decompressed first.

    Args:
        bed_path: Original BED file path.
        padding: Number of bases to extend on each side.

    Returns:
        Path to padded BED file (or decompressed original if padding is 0).
    """
    bed_path = decompress_bed_gz(bed_path)
    if padding <= 0:
        return bed_path

    padded_path = bed_path.parent / f"{bed_path.stem}_pad{padding}.bed"
    with open(bed_path, "r") as fin, open(padded_path, "w") as fout:
        for line in fin:
            stripped = line.rstrip("\n")
            if not stripped or stripped.startswith("#") or stripped.startswith("track") or stripped.startswith("browser"):
                fout.write(line)
                continue
            parts = stripped.split("\t")
            if len(parts) >= 3:
                parts[1] = str(max(0, int(parts[1]) - padding))
                parts[2] = str(int(parts[2]) + padding)
                fout.write("\t".join(parts) + "\n")
    return padded_path


class JobStore:
    """SQLite-backed report job store that survives restarts and workers."""

    _FIELDS = {
        "status",
        "report_type",
        "bed_filename",
        "genome_build",
        "created_at",
        "completed_at",
        "output_dir",
        "html_path",
        "error",
    }

    def __init__(self, database: Path | None = None) -> None:
        self.database = database or (_OUTPUT_DIR / "jobs.sqlite3")
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    report_type TEXT NOT NULL,
                    bed_filename TEXT NOT NULL,
                    genome_build TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    completed_at TEXT,
                    output_dir TEXT NOT NULL,
                    html_path TEXT,
                    error TEXT
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    @staticmethod
    def _deserialize(row: sqlite3.Row) -> dict[str, Any]:
        job = dict(row)
        job["created_at"] = datetime.fromisoformat(job["created_at"])
        if job["completed_at"]:
            job["completed_at"] = datetime.fromisoformat(job["completed_at"])
        return job

    def create_job(self, report_type: str, bed_filename: str, genome_build: str = "grch38") -> str:
        job_id = uuid.uuid4().hex[:8]
        job = {
            "job_id": job_id,
            "status": "pending",
            "report_type": report_type,
            "bed_filename": bed_filename,
            "genome_build": genome_build,
            "created_at": datetime.now(),
            "completed_at": None,
            "output_dir": str(_OUTPUT_DIR / job_id),
            "html_path": None,
            "error": None,
        }
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO jobs (
                    job_id, status, report_type, bed_filename, genome_build,
                    created_at, completed_at, output_dir, html_path, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job["job_id"],
                    job["status"],
                    job["report_type"],
                    job["bed_filename"],
                    job["genome_build"],
                    job["created_at"].isoformat(),
                    None,
                    job["output_dir"],
                    None,
                    None,
                ),
            )
        return job_id

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        return self._deserialize(row) if row else None

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC"
            ).fetchall()
        return [self._deserialize(row) for row in rows]

    def update_job(self, job_id: str, **kwargs: Any) -> None:
        invalid = set(kwargs) - self._FIELDS
        if invalid:
            raise ValueError(f"Unsupported job fields: {sorted(invalid)}")
        if not kwargs:
            return

        values: list[Any] = []
        assignments: list[str] = []
        for key, value in kwargs.items():
            assignments.append(f"{key} = ?")
            if isinstance(value, datetime):
                value = value.isoformat()
            elif isinstance(value, Path):
                value = str(value)
            values.append(value)
        values.append(job_id)

        with self._connect() as connection:
            connection.execute(
                f"UPDATE jobs SET {', '.join(assignments)} WHERE job_id = ?",
                values,
            )

    def delete_before(self, cutoff: datetime) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM jobs WHERE created_at < ?", (cutoff.isoformat(),)
            )
        return max(cursor.rowcount, 0)


job_store = JobStore()


def _next_upload_path(filename: str, job_id: str) -> Path:
    """Allocate a sanitized, non-conflicting path inside a job upload folder."""
    safe_name = Path(filename).name or "upload.bed"
    dest_dir = (_UPLOAD_DIR / job_id).resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)

    candidate = (dest_dir / safe_name).resolve()
    if not candidate.is_relative_to(dest_dir):
        raise ValueError(f"Invalid filename: {filename}")

    suffix = ".bed.gz" if safe_name.lower().endswith(".bed.gz") else Path(safe_name).suffix
    stem = safe_name[: -len(suffix)] if suffix else safe_name
    index = 2
    while candidate.exists():
        candidate = (dest_dir / f"{stem}_{index}{suffix}").resolve()
        index += 1
    return candidate


def save_upload(content: bytes, filename: str, job_id: str) -> Path:
    """Save uploaded BED file to disk.

    Args:
        content: Raw file bytes.
        filename: Original filename (sanitized to basename only).
        job_id: Associated job ID.

    Returns:
        Saved file path.
    """
    dest_path = _next_upload_path(filename, job_id)
    dest_path.write_bytes(content)
    return dest_path


async def save_upload_file(
    upload: UploadFile,
    job_id: str,
    *,
    max_upload_bytes: int,
) -> Path:
    """Stream an uploaded BED to disk while enforcing a hard size limit."""
    dest_path = _next_upload_path(upload.filename or "upload.bed", job_id)
    total = 0
    try:
        with open(dest_path, "xb") as output:
            while chunk := await upload.read(_UPLOAD_CHUNK_BYTES):
                total += len(chunk)
                if total > max_upload_bytes:
                    raise ValueError(
                        f"File exceeds maximum upload size of {max_upload_bytes} bytes"
                    )
                output.write(chunk)
    except Exception:
        dest_path.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()
    return dest_path


def run_clinvar_report(job_id: str, bed_path: Path, genome_build: str = "grch38", padding: int = 0) -> Path:
    """Execute ClinVar coverage report pipeline.

    Args:
        job_id: Job identifier.
        bed_path: Path to uploaded BED file.
        genome_build: Reference genome build.
        padding: ClinVar reference flanks in bp; raw BED and feature completeness are unchanged.

    Returns:
        Path to generated HTML report.
    """
    from src.REPORT.main import run_report

    job_store.update_job(job_id, status="running")
    output_dir = _OUTPUT_DIR / job_id
    try:
        html_path = run_report(
            bed_path=bed_path,
            output_dir=output_dir,
            project_root=_PROJECT_ROOT,
            genome_build=genome_build,
            padding=padding,
        )
        job_store.update_job(
            job_id,
            status="completed",
            completed_at=datetime.now(),
            html_path=str(html_path),
        )
        return html_path
    except Exception as e:
        logger.exception("ClinVar report failed for job %s", job_id)
        job_store.update_job(
            job_id,
            status="failed",
            completed_at=datetime.now(),
            error=str(e),
        )
        raise


def run_mane_report_job(
    job_id: str,
    bed_path: Path,
    genome_build: str = "grch38",
    feature: str = "CDS",
    padding: int = 0,
    include_clinical_plus: bool = True,
    normalization_padding_bp: int | None = None,
    exon_cover_pct: float | None = None,
) -> Path:
    """Execute MANE transcript coverage report pipeline.

    Args:
        job_id: Job identifier.
        bed_path: Path to uploaded BED file.
        genome_build: Reference genome build.
        feature: GTF feature type.
        padding: ClinVar reference flanks in bp; raw BED and feature completeness are unchanged.
        include_clinical_plus: Include MANE Plus Clinical analysis.
        normalization_padding_bp: Legacy alias for the same ClinVar reference padding.
        exon_cover_pct: Raw gene feature-bp selection threshold (None = use config).

    Returns:
        Path to generated HTML report.
    """
    from src.REPORT.mane_main import run_mane_report

    job_store.update_job(job_id, status="running")
    output_dir = _OUTPUT_DIR / job_id
    try:
        html_path = run_mane_report(
            bed_path=bed_path,
            genome_build=genome_build,
            feature=feature,
            output_dir=output_dir,
            project_root=_PROJECT_ROOT,
            include_clinical_plus=include_clinical_plus,
            normalization_padding_bp=_effective_padding(padding, normalization_padding_bp),
            exon_cover_pct=exon_cover_pct,
        )
        job_store.update_job(
            job_id,
            status="completed",
            completed_at=datetime.now(),
            html_path=str(html_path),
        )
        return html_path
    except Exception as e:
        logger.exception("MANE report failed for job %s", job_id)
        job_store.update_job(
            job_id,
            status="failed",
            completed_at=datetime.now(),
            error=str(e),
        )
        raise


def run_integrated_report_job(
    job_id: str,
    bed_path: Path,
    genome_build: str = "grch38",
    feature: str = "CDS",
    padding: int = 0,
    exon_cover_pct: float | None = None,
) -> Path:
    """Execute Integrated (ClinVar + MANE) coverage report pipeline.

    Args:
        job_id: Job identifier.
        bed_path: Path to uploaded BED file.
        genome_build: Reference genome build.
        feature: GTF feature type.
        padding: ClinVar reference flanks in bp; raw BED and feature completeness are unchanged.

    Returns:
        Path to generated HTML report.
    """
    from src.REPORT.integrated_main import run_integrated_report

    job_store.update_job(job_id, status="running")
    output_dir = _OUTPUT_DIR / job_id
    try:
        html_path = run_integrated_report(
            bed_path=bed_path,
            genome_build=genome_build,
            feature=feature,
            output_dir=output_dir,
        project_root=_PROJECT_ROOT,
        padding=padding,
        exon_cover_pct=exon_cover_pct,
        )
        job_store.update_job(
            job_id,
            status="completed",
            completed_at=datetime.now(),
            html_path=str(html_path),
        )
        return html_path
    except Exception as e:
        logger.exception("Integrated report failed for job %s", job_id)
        job_store.update_job(
            job_id,
            status="failed",
            completed_at=datetime.now(),
            error=str(e),
        )
        raise


def run_compare_report_job(
    job_id: str,
    bed_paths: list[Path],
    genome_build: str = "grch38",
    padding: int = 0,
    normalization_padding_bp: int | None = None,
    exon_cover_pct: float | None = None,
) -> Path:
    """Execute multi-panel comparison report pipeline.

    Args:
        job_id: Job identifier.
        bed_paths: List of BED file paths (2-3 panels).
        genome_build: Reference genome build.
        padding: ClinVar reference flanks in bp; raw BED and feature completeness are unchanged.
        normalization_padding_bp: Legacy alias for the same ClinVar reference padding.
        exon_cover_pct: Raw gene feature-bp selection threshold (None = use config).

    Returns:
        Path to generated HTML report.
    """
    from src.REPORT.compare_main import run_compare_report

    job_store.update_job(job_id, status="running")
    output_dir = _OUTPUT_DIR / job_id
    try:
        html_path = run_compare_report(
            bed_paths=bed_paths,
            genome_build=genome_build,
            output_dir=output_dir,
            project_root=_PROJECT_ROOT,
            normalization_padding_bp=_effective_padding(padding, normalization_padding_bp),
            exon_cover_pct=exon_cover_pct,
        )
        job_store.update_job(
            job_id,
            status="completed",
            completed_at=datetime.now(),
            html_path=str(html_path),
        )
        return html_path
    except Exception as e:
        logger.exception("Compare report failed for job %s", job_id)
        job_store.update_job(
            job_id,
            status="failed",
            completed_at=datetime.now(),
            error=str(e),
        )
        raise


def run_acmg_report_job(
    job_id: str,
    bed_path: Path,
    sf_version: str = "v3.3",
    genome_build: str = "grch38",
    padding: int = 0,
    include_clinical_plus: bool = True,
    exon_cover_pct: float | None = None,
) -> Path:
    """Execute ACMG Secondary Findings coverage report pipeline.

    Args:
        job_id: Job identifier.
        bed_path: Path to uploaded BED file.
        sf_version: ACMG SF gene list version from config.toml.
        genome_build: Reference genome build.
        padding: ClinVar reference flanks in bp; raw BED and feature completeness are unchanged.
        include_clinical_plus: Include MANE Plus Clinical analysis.

    Returns:
        Path to generated HTML report.
    """
    from src.REPORT.acmg_main import run_acmg_report

    job_store.update_job(job_id, status="running")
    output_dir = _OUTPUT_DIR / job_id

    try:
        html_path = run_acmg_report(
            bed_path=bed_path,
            sf_version=sf_version,
            genome_build=genome_build,
            output_dir=output_dir,
            project_root=_PROJECT_ROOT,
            include_clinical_plus=include_clinical_plus,
            padding=padding,
            exon_cover_pct=exon_cover_pct,
        )
        job_store.update_job(
            job_id,
            status="completed",
            completed_at=datetime.now(),
            html_path=str(html_path),
        )
        return html_path
    except Exception as e:
        logger.exception("ACMG report failed for job %s", job_id)
        job_store.update_job(
            job_id,
            status="failed",
            completed_at=datetime.now(),
            error=str(e),
        )
        raise


def run_igv_report(job_id: str, genome_build: str = "grch38") -> list[Path]:
    """Generate IGV-reports for a completed report job (on-demand).

    Args:
        job_id: Completed report job ID.
        genome_build: Reference genome build.

    Returns:
        List of generated IGV HTML file paths.
    """
    from src.REPORT.igv_generator import run_igv_report_for_job

    job = job_store.get_job(job_id)
    if not job:
        raise ValueError(f"Job {job_id} not found")
    if job["status"] != "completed":
        raise ValueError(f"Job {job_id} is not completed")

    report_type = job["report_type"]
    if report_type not in ("clinvar", "mane"):
        raise ValueError(f"IGV reports are only available for ClinVar and MANE reports (got '{report_type}')")
    return run_igv_report_for_job(job_id, report_type, genome_build)


def build_download_zip(job_id: str, genome_build: str = "grch38") -> Path:
    """Bundle all output files for a completed job into a ZIP archive.

    Generates IGV report if not already present (for clinvar/mane jobs).

    Args:
        job_id: Completed report job ID.
        genome_build: Reference genome build.

    Returns:
        Path to the generated ZIP file.
    """
    job = job_store.get_job(job_id)
    if not job:
        raise ValueError(f"Job {job_id} not found")
    if job["status"] != "completed":
        raise ValueError(f"Job {job_id} is not completed")

    output_dir = _OUTPUT_DIR / job_id
    if not output_dir.exists():
        raise FileNotFoundError(f"Job output directory not found: {output_dir}")

    if job.get("report_type") in ("clinvar", "mane"):
        igv_dir = output_dir / "igv"
        igv_pages = list(igv_dir.glob("igv_report_page*.html")) if igv_dir.exists() else []
        if not igv_pages:
            try:
                run_igv_report(job_id, genome_build)
            except Exception as exc:
                logger.warning("IGV report generation skipped for ZIP: %s", exc)

    from src.REPORT.integrated_exports import BED_BUNDLE

    zip_path = output_dir / f"clin_bed_report_{job_id}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(output_dir.rglob("*")):
            if not file_path.is_file():
                continue
            # The BED bundle duplicates bed_files/, which is added file by file.
            if file_path == zip_path or file_path == output_dir / BED_BUNDLE:
                continue
            arcname = file_path.relative_to(output_dir)
            zf.write(file_path, arcname)

    return zip_path


def integrated_export_path(job_id: str, kind: str) -> Path:
    """Return the Summary Excel ("excel") or BED bundle ("bed") of an integrated job."""
    from src.REPORT.integrated_exports import BED_BUNDLE, SUMMARY_XLSX

    names = {"excel": SUMMARY_XLSX, "bed": BED_BUNDLE}
    if kind not in names:
        raise ValueError(f"Unknown export kind: {kind}")
    job = job_store.get_job(job_id)
    if not job:
        raise LookupError(f"Job {job_id} not found")
    if job.get("report_type") != "integrated":
        raise ValueError("Summary Excel and BED files are available for integrated reports only")
    if job["status"] != "completed":
        raise ValueError(f"Job {job_id} is not completed")
    path = _OUTPUT_DIR / job_id / names[kind]
    if not path.is_file():
        raise FileNotFoundError(f"{names[kind]} not found for job {job_id}")
    return path


def integrated_export_summary(job_id: str) -> dict[str, Any] | None:
    """Short download summary for the report page, if the job produced one."""
    from src.REPORT.integrated_exports import EXPORT_SUMMARY

    path = _OUTPUT_DIR / job_id / EXPORT_SUMMARY
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


_REPORT_MAX_AGE = timedelta(weeks=2)


def cleanup_expired_reports() -> int:
    """Delete web report directories older than 2 weeks.

    Scans output_dir and uploads_dir, removes job folders whose
    modification time exceeds the retention period.

    Returns:
        Number of deleted directories.
    """
    deleted_job_ids: set[str] = set()
    cutoff = datetime.now() - _REPORT_MAX_AGE

    for base_dir in (_OUTPUT_DIR, _UPLOAD_DIR):
        if not base_dir.exists():
            continue
        for job_dir in base_dir.iterdir():
            if not job_dir.is_dir():
                continue
            mtime = datetime.fromtimestamp(job_dir.stat().st_mtime)
            if mtime < cutoff:
                shutil.rmtree(job_dir, ignore_errors=True)
                logger.info("Cleaned up expired directory: %s", job_dir)
                deleted_job_ids.add(job_dir.name)

    job_store.delete_before(cutoff)

    if deleted_job_ids:
        logger.info(
            "Cleanup complete: removed %d expired jobs", len(deleted_job_ids)
        )
    return len(deleted_job_ids)
