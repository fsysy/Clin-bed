"""Pydantic models for API request/response schemas."""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class JobStatus(BaseModel):
    """Report generation job status."""

    job_id: str = Field(..., description="Unique job identifier")
    status: str = Field(..., description="Job status: pending, running, completed, failed")
    report_type: str = Field(..., description="Report type: clinvar, mane, integrated, acmg, or compare")
    bed_filename: str = Field(..., description="Original BED filename")
    genome_build: str = Field("grch38", description="Reference genome build")
    created_at: datetime = Field(..., description="Job creation timestamp")
    completed_at: Optional[datetime] = Field(None, description="Job completion timestamp")
    error: Optional[str] = Field(None, description="Error message if failed")


class ReportResponse(BaseModel):
    """Response after successful report generation."""

    job_id: str = Field(..., description="Unique job identifier")
    status: str = Field(..., description="Job status")
    report_type: str = Field(..., description="Report type: clinvar, mane, integrated, acmg, or compare")
    bed_filename: str = Field(..., description="Original BED filename")
    html_url: str = Field(..., description="URL to view the HTML report")
    download_url: str = Field(..., description="URL to download report files")


class ReportSummary(BaseModel):
    """Summary statistics returned with the report."""

    job_id: str
    report_type: str
    bed_filename: str
    genome_build: str
    created_at: datetime
    html_url: str
    download_url: str


class JobListResponse(BaseModel):
    """List of all jobs."""

    jobs: list[JobStatus] = Field(..., description="List of job statuses")
    total: int = Field(..., description="Total number of jobs")
