"""ClinVar pathogenic variant coverage and MANE transcript coverage report module."""

from src.REPORT.clinvar_filter import parse_clinvar_vcf, filter_clear_pathogenic
from src.REPORT.bed_intersect import intersect_variants_with_bed
from src.REPORT.stats import (
    compute_coverage_summary,
    compute_gene_coverage,
    compute_chromosome_coverage,
)
from src.REPORT.renderer import render_html_report, export_tsv
from src.REPORT.mane_coverage import build_mane_result
from src.REPORT.mane_main import run_mane_report
from src.REPORT.gap_gc import compute_gap_gc_content, extract_gap_cds
from src.REPORT.gap_repeat import compute_gap_repeat_overlap

__all__ = [
    "parse_clinvar_vcf",
    "filter_clear_pathogenic",
    "intersect_variants_with_bed",
    "compute_coverage_summary",
    "compute_gene_coverage",
    "compute_chromosome_coverage",
    "render_html_report",
    "export_tsv",
    "build_mane_result",
    "run_mane_report",
    "compute_gap_gc_content",
    "extract_gap_cds",
    "compute_gap_repeat_overlap",
]
