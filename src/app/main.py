"""clin-bed FastAPI application.

Provides:
- REST API for ClinVar/MANE report generation (/api/...)
- Web UI dashboard with BED file upload (/)
- Auto-generated API documentation (Swagger at /docs, ReDoc at /redoc)
"""

import asyncio
import logging
import os
from contextlib import asynccontextmanager, suppress
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from src.CONFIG.loader import CONFIG
from src._version import __version__
from src.app.routers.api import router as api_router
from src.app.routers.pages import router as pages_router
from src.app.services import cleanup_expired_reports

logger = logging.getLogger(__name__)
_APP_CFG = CONFIG.get("app", {})

_CLEANUP_INTERVAL_HOURS = 6


async def _periodic_cleanup() -> None:
    """Background task: clean up expired reports every N hours."""
    while True:
        await asyncio.sleep(_CLEANUP_INTERVAL_HOURS * 3600)
        try:
            deleted = await asyncio.to_thread(cleanup_expired_reports)
            if deleted:
                logger.info("Periodic cleanup removed %d expired items", deleted)
        except Exception:
            logger.exception("Periodic cleanup failed")


@asynccontextmanager
async def lifespan(app: FastAPI):
    await asyncio.to_thread(cleanup_expired_reports)
    task = asyncio.create_task(_periodic_cleanup())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


app = FastAPI(
    title="clin-bed Report API",
    description=(
        "ClinVar pathogenic variant coverage and MANE transcript CDS coverage "
        "analysis service. Upload a panel BED file to generate comprehensive "
        "HTML reports with interactive statistics and visualizations."
    ),
    version=__version__,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.include_router(api_router)
app.include_router(pages_router)
_STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


def main() -> None:
    """CLI entry point for starting the web server."""
    host = os.environ.get("CLIN_BED_HOST", _APP_CFG.get("host", "127.0.0.1"))
    port = int(os.environ.get("CLIN_BED_PORT", _APP_CFG.get("port", 8889)))
    uvicorn.run(
        "src.app.main:app",
        host=host,
        port=port,
        reload=False,
    )


if __name__ == "__main__":
    main()
