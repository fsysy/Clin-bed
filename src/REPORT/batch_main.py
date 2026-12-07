"""
Batch benchmarking report — all [[benchmark_panels]] for one genome build.

Generates a ranked HTML report comparing ClinVar + MANE coverage across
all configured exome panel BED files, with vendor trend and scatter charts.
"""

import argparse
import json
import logging
from pathlib import Path

from src.CONFIG.loader import find_root
from src.REPORT.batch_stats import run_batch
from src.REPORT.batch_renderer import render_batch_html_report
from src.REPORT.provenance import (
    guard_output_directory,
    POST_HOC_PADDING_LABEL,
    RAW_ANALYSIS_LABEL,
    validate_padding,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

_DEFAULT_OUTPUT_BASE = "output/batch_report"


def run_batch_report(
    genome_build: str,
    output_dir: Path | None = None,
    force: bool = False,
    project_root: Path | None = None,
    padding: int = 0,
    exon_cover_pct: float | None = None,
) -> Path:
    """
    Run batch pipeline and generate HTML report.

    Args:
        genome_build: "grch38" or "grch37".
        output_dir: Output directory (default: output/batch_report/{build}/).
        force: Ignore existing cache and recompute all panels.
        project_root: Project root (auto-detected if None).

    Returns:
        Path to generated HTML report.
    """
    root = project_root or find_root(__file__, "config.toml")
    out_dir = output_dir or (root / _DEFAULT_OUTPUT_BASE / genome_build)
    out_dir.mkdir(parents=True, exist_ok=True)
    padding = validate_padding(padding)
    guard_output_directory(out_dir, {
        "analysis_label": RAW_ANALYSIS_LABEL if padding == 0 else POST_HOC_PADDING_LABEL,
        "effective_padding_bp": padding,
        "original_input_sha256": f"batch:{genome_build}",
    })

    print(f"=== Batch Report: {genome_build} ===")
    results = run_batch(
        genome_build, force=force, project_root=root, padding=padding,
        exon_cover_pct=exon_cover_pct,
    )

    if not results:
        print("[WARN] No panels processed — check config.toml [[benchmark_panels]].")
        raise SystemExit(1)

    html_path = out_dir / "index.html"
    print(f"[Rendering] {html_path} ({len(results)} panels)")
    render_batch_html_report(results, genome_build, html_path)
    (out_dir / "batch_coverage_metadata.json").write_text(
        json.dumps({
            "genome_build": genome_build.upper(),
            "effective_padding_bp": padding,
            "cds_coverage_threshold": results[0]["provenance"].get(
                "cds_coverage_threshold", 0.5
            ),
            "analysis_label": RAW_ANALYSIS_LABEL if padding == 0 else POST_HOC_PADDING_LABEL,
            "panels": [r["provenance"] for r in results],
            "composite_score_policy": "same effective padding as ClinVar and MANE components",
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[Done] {html_path}")
    return html_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch benchmarking report for all configured exome panels",
    )
    parser.add_argument(
        "--genome-build",
        required=True,
        choices=["grch38", "grch37"],
        help="Genome build to process",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: output/batch_report/{build}/)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore cache and recompute all panels",
    )
    parser.add_argument(
        "--padding", type=int, default=0, metavar="BP",
        help="ClinVar reference-boundary padding only; raw exon/CDS coverage is unpadded (default: 0)",
    )
    parser.add_argument(
        "--exon-cover-pct", type=float, default=None, metavar="FRACTION",
        help="Raw gene feature-union selection threshold (>=; default: 0.5)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Project root (default: auto-detected from config.toml)",
    )
    args = parser.parse_args()

    run_batch_report(
        genome_build=args.genome_build,
        output_dir=args.output_dir,
        force=args.force,
        project_root=args.work_dir,
        padding=args.padding,
        exon_cover_pct=args.exon_cover_pct,
    )


if __name__ == "__main__":
    main()
