"""
Multi-panel benchmarking report pipeline — up to 3 BED panels.

1) Parse ClinVar VCF once → per-panel BED intersection
2) Load MANE GTF once → per-panel CDS coverage
3) Cross-panel comparison: overlap, ranking, unique missing
4) HTML report + TSV export
"""

import argparse
import json
from pathlib import Path

from src.CONFIG.loader import CONFIG, find_root
from src.REPORT.compare_stats import run_all_panels
from src.REPORT.compare_renderer import (
    render_compare_html_report,
    export_compare_tsv,
)
from src.REPORT.mane_coverage import DEFAULT_PRIMARY_CDS_THRESHOLD, validate_cds_threshold
from src.REPORT.provenance import DEFAULT_PADDING_BP, guard_output_directory, make_provenance, validate_padding


_DEFAULT_OUTPUT_DIR = "output/compare_report"


def run_compare_report(
    bed_paths: list[Path],
    genome_build: str = "grch38",
    output_dir: str | Path | None = None,
    project_root: Path | None = None,
    normalization_padding_bp: int = DEFAULT_PADDING_BP,
    exon_cover_pct: float | None = None,
) -> Path:
    """
    Run multi-panel comparison pipeline and generate report.

    Args:
        bed_paths: List of BED file paths (2-3 panels).
        genome_build: "grch37" or "grch38".
        output_dir: Output directory (default: output/compare_report/).
        project_root: Project root (auto-detected if None).
        normalization_padding_bp: Explicit post hoc boundary padding in bp (default 0).
        exon_cover_pct: Raw gene feature-bp selection threshold (None = use config).

    Returns:
        Path to generated HTML report.
    """
    root = project_root or find_root(__file__, "config.toml")
    out_dir = Path(output_dir) if output_dir else (root / _DEFAULT_OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    padding = validate_padding(normalization_padding_bp)
    threshold = validate_cds_threshold(
        exon_cover_pct if exon_cover_pct is not None else float(
            CONFIG.get("report", {}).get(
                "mane_cds_coverage_threshold", DEFAULT_PRIMARY_CDS_THRESHOLD
            )
        )
    )
    panel_metadata = [make_provenance(
        path, genome_build, padding, "multi_panel_compare",
        intervals_transformed=padding > 0,
        intervals_merged=padding > 0,
        extra={"cds_coverage_threshold": threshold},
    ) for path in bed_paths]
    marker_metadata = {
        "analysis_label": panel_metadata[0]["analysis_label"],
        "effective_padding_bp": padding,
        "original_input_sha256": ",".join(m["original_input_sha256"] for m in panel_metadata),
    }
    guard_output_directory(out_dir, marker_metadata)

    result = run_all_panels(
        bed_paths=bed_paths,
        genome_build=genome_build,
        project_root=root,
        normalization_padding_bp=padding,
        exon_cover_pct=threshold,
    )
    for panel_meta, panel_summary in zip(panel_metadata, result["panel_summaries"]):
        panel_meta["summary"] = panel_summary

    html_path = out_dir / "compare_report.html"
    tsv_path = out_dir / "compare_detail.tsv"

    print(f"[Report generation] {html_path}")
    render_compare_html_report(
        panel_names=result["panel_names"],
        bed_paths=result["bed_paths"],
        panel_summaries=result["panel_summaries"],
        ranking_df=result["ranking_df"],
        cv_overlap=result["cv_overlap"],
        gene_overlap=result["gene_overlap"],
        unique_missing=result["unique_missing"],
        gene_comparison_df=result["gene_comparison_df"],
        genome_build=genome_build,
        output_path=html_path,
        metadata={
            "effective_padding_bp": padding,
            "analysis_label": panel_metadata[0]["analysis_label"],
            "cds_coverage_threshold": threshold,
        },
    )

    export_compare_tsv(
        result["gene_comparison_df"], tsv_path,
        metadata={
            "effective_padding_bp": padding,
            "analysis_label": panel_metadata[0]["analysis_label"],
            "cds_coverage_threshold": threshold,
        },
    )
    (out_dir / "compare_coverage_metadata.json").write_text(
        json.dumps({
            "analysis_label": panel_metadata[0]["analysis_label"],
            "effective_padding_bp": padding,
            "cds_coverage_threshold": threshold,
            "genome_build": genome_build.upper(),
            "panels": panel_metadata,
            "composite_score_policy": "same effective padding as ClinVar and MANE components",
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[TSV saved]   {tsv_path}")

    return html_path


def main() -> None:
    """CLI entry point for multi-panel benchmarking."""
    parser = argparse.ArgumentParser(
        description="Multi-panel benchmarking report generation (up to 3 BED comparison)",
    )
    parser.add_argument(
        "--bed",
        type=Path,
        action="append",
        required=True,
        help="BED file path (specify 2-3 times)",
    )
    parser.add_argument(
        "--genome-build",
        type=str,
        choices=["grch37", "grch38"],
        default="grch38",
        help="Genome build (default: grch38)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: output/compare_report/)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Project root (default: auto-detect from config.toml)",
    )
    parser.add_argument(
        "--padding", type=int, default=0, metavar="BP",
        help="ClinVar reference-boundary padding only; raw exon/CDS coverage is unpadded (default: 0)",
    )
    parser.add_argument(
        "--exon-cover-pct", type=float, default=None, metavar="FRACTION",
        help=f"Raw gene feature-union selection threshold (>=; default: {DEFAULT_PRIMARY_CDS_THRESHOLD:.1f})",
    )
    args = parser.parse_args()

    if len(args.bed) < 2 or len(args.bed) > 3:
        parser.error("--bed option must be specified 2-3 times.")

    run_compare_report(
        bed_paths=args.bed,
        genome_build=args.genome_build,
        output_dir=args.output_dir,
        project_root=args.work_dir,
        normalization_padding_bp=args.padding,
        exon_cover_pct=args.exon_cover_pct,
    )


if __name__ == "__main__":
    main()
