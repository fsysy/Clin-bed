"""UI page routes serving Jinja2 HTML templates."""

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from src.app.services import integrated_export_summary, job_store

_TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATE_DIR))

router = APIRouter(tags=["Pages"])


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
async def dashboard(request: Request) -> HTMLResponse:
    """Main dashboard with BED upload form."""
    return templates.TemplateResponse(
        request,
        "dashboard.html",
    )


@router.get("/help", response_class=HTMLResponse, include_in_schema=False)
async def metrics_guide(request: Request) -> HTMLResponse:
    """Essential input settings, coordinate metrics, and download guidance."""
    return templates.TemplateResponse(request, "help.html")


@router.get("/report/{job_id}", response_class=HTMLResponse, include_in_schema=False)
async def report_view(request: Request, job_id: str) -> HTMLResponse:
    """Report viewer page — embeds the generated HTML report."""
    job = job_store.get_job(job_id)
    if not job:
        return templates.TemplateResponse(
            request,
            "error.html",
            {"message": f"Job '{job_id}' not found.", "status_code": 404},
            status_code=404,
        )
    exports = None
    if job.get("report_type") == "integrated" and job.get("status") == "completed":
        exports = integrated_export_summary(job_id)
    return templates.TemplateResponse(
        request,
        "report_view.html",
        {"job": job, "exports": exports},
    )
