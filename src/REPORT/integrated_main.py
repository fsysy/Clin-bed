"""
Integrated coverage report pipeline — ClinVar + MANE combined.

1) ClinVar VCF → pathogenic filter → BED intersection
2) MANE GTF → CDS coverage → representative transcript selection
3) Gene-level merge + risk classification
4) HTML report + TSV export
"""

import argparse
import json
from pathlib import Path

import polars as pl

from src.CONFIG.loader import CONFIG, find_root
from src.REPORT.clinvar_pipeline import load_pathogenic_clinvar, intersect_clinvar_variants
from src.REPORT.mane_coverage import build_mane_result
from src.REPORT.integrated_stats import (
    compute_clinvar_gene_stats,
    merge_gene_stats_mane_only,
    build_merged_mane_cds,
    compute_integrated_summary,
    compute_cv_all_stats,
    get_risk_genes,
    compute_composite_score,
)
from src.REPORT.integrated_renderer import (
    render_integrated_html_report,
    export_integrated_tsv,
    make_chromosome_chart_from_raw,
)
from src.REPORT.padding_estimator import (
    compute_padding_estimates,
    summarize_padding,
    interpret_padding,
    make_padding_histogram,
)
from src.REPORT.uncov_reason import (
    assign_uncov_reasons,
    summarize_uncov_reasons,
    make_reason_pie_chart,
)
from src.REPORT.mane_coverage import (
    DEFAULT_PRIMARY_CDS_THRESHOLD,
    load_mane_gtf,
    validate_cds_threshold,
)
from src.REPORT.mane_stats import compute_mane_completeness_metrics
from src.REPORT.panel_analysis import ANALYSIS_FLOW_VERSION, REFERENCE_POLICY
from src.REPORT.provenance import (
    DEFAULT_PADDING_BP,
    guard_output_directory,
    make_provenance,
    validate_padding,
)


_DEFAULT_OUTPUT_DIR = "output/integrated_report"


def run_integrated_report(
    bed_path: str | Path,
    genome_build: str = "grch38",
    output_dir: str | Path | None = None,
    project_root: Path | None = None,
    feature: str = "CDS",
    padding: int = DEFAULT_PADDING_BP,
    exon_cover_pct: float | None = None,
) -> Path:
    """Run the ClinVar + MANE integrated report pipeline.

    Args:
        bed_path: User BED file path.
        genome_build: "grch37" or "grch38".
        output_dir: Output directory (uses default if None).
        project_root: Project root (auto-detected if None).

    Returns:
        Path to the generated HTML report.
    """
    root = project_root or find_root(__file__, "config.toml")
    out_dir = Path(output_dir) if output_dir else (root / _DEFAULT_OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    bed_path = Path(bed_path)
    padding = validate_padding(padding)
    threshold = validate_cds_threshold(
        exon_cover_pct if exon_cover_pct is not None else float(
            CONFIG.get("report", {}).get(
                "mane_cds_coverage_threshold", DEFAULT_PRIMARY_CDS_THRESHOLD
            )
        )
    )
    metadata = make_provenance(
        bed_path, genome_build, padding, "integrated",
        intervals_transformed=padding > 0,
        intervals_merged=padding > 0,
        extra={"feature": feature, "cds_coverage_threshold": threshold,
               "gene_selection_threshold": threshold,
               "analysis_flow_version": ANALYSIS_FLOW_VERSION, **REFERENCE_POLICY,
               "bed_coverage_padding_bp": 0, "bed_as_supplied": True},
    )
    guard_output_directory(out_dir, metadata)

    print(f"[1/7] Running ClinVar pipeline ({genome_build})...")
    mane_result = build_mane_result(genome_build, bed_path, feature, padding, threshold)
    clinvar_result_df = _run_clinvar_pipeline(root, bed_path, genome_build, padding=padding,
        feature=feature, gene_threshold=threshold, reference_result=mane_result)
    print(f"       ClinVar pathogenic variants: {clinvar_result_df.height:,}")

    print(f"[2/7] Running MANE pipeline ({genome_build})...")
    representative_cds_df = mane_result["select_cds_df"]
    metadata.update({
        "clinvar_primary_bed_mode": "selected_gene_union",
        "bed_coverage_padding_bp": 0,
        "gene_selection_threshold": threshold,
        "clinvar_coverage_policy": "coordinate_overlap",
    })
    print(f"       MANE Select CDS: {representative_cds_df.height:,}")

    print("[3/7] Classifying uncovered variant reasons...")
    mane_gene_gtf = load_mane_gtf(genome_build, feature="transcript")
    mane_gene_set = set(mane_gene_gtf.df["gene_name"].unique().to_list())
    clinvar_result_df = assign_uncov_reasons(clinvar_result_df, mane_gene_set)
    reason_summary_df = summarize_uncov_reasons(clinvar_result_df)
    reason_chart = make_reason_pie_chart(reason_summary_df)

    print("[4/7] Building merged MANE Select CDS...")
    full_df = mane_result["full_df"]
    merged_mane_stats = build_merged_mane_cds(
        full_df, bed_path, normalization_padding_bp=padding,
        coverage_threshold=threshold,
        genome_build=genome_build,
    )

    print("[5/7] Computing per-gene statistics + risk classification...")
    cv_gene_stats = compute_clinvar_gene_stats(clinvar_result_df)
    merged_df, excluded_count = merge_gene_stats_mane_only(cv_gene_stats, merged_mane_stats)
    clinvar_stats = compute_cv_all_stats(clinvar_result_df)
    metadata.update({
        "clinvar_broad_total": clinvar_stats["cv_broad_total"],
        "clinvar_broad_covered": clinvar_stats["cv_broad_covered"],
        "clinvar_broad_pct": clinvar_stats["cv_broad_pct"],
        "clinvar_strict_total": clinvar_stats.get("cv_strict_total", 0),
        "clinvar_strict_covered": clinvar_stats.get("cv_strict_covered", 0),
        "clinvar_strict_pct": clinvar_stats.get("cv_strict_pct", 0.0),
        "reference_intervals_merged_for_integrated_metrics": True,
        "composite_score_policy": "same effective padding as ClinVar and MANE components",
    })
    summary = compute_integrated_summary(merged_df, clinvar_stats=clinvar_stats)
    mane_completeness = compute_mane_completeness_metrics(
        mane_result["select_cds_df"], mane_result["noncovered_genes_df"]
    )
    summary.update({
        "mane_total_genes": mane_completeness["total_genes"],
        "mane_total_transcripts": mane_completeness["total_transcripts"],
        "mane_genes_any_cds_covered": mane_completeness["genes_with_any_cds_covered"],
        "mane_genes_all_cds_complete": mane_completeness["genes_with_all_cds_complete"],
        "mane_transcripts_all_cds_complete": mane_completeness["transcripts_with_all_cds_complete"],
        "mane_partially_covered_genes": mane_completeness["partially_covered_genes"],
        "mane_completely_uncovered_genes": mane_completeness["completely_uncovered_genes"],
        "mane_continuous_cds_bp_pct": mane_completeness["continuous_cds_bp_coverage_pct"],
    })
    metadata.update({
        "integrated_summary": summary,
        "mane_completeness": mane_completeness,
        "cds_coverage_threshold": threshold,
        "composite_score": compute_composite_score(summary),
        "composite_components": {
            "cv_all_pct": summary.get("cv_all_pct", 0.0),
            "mane_cds_pct": summary.get("mane_cds_pct", 0.0),
            "mane_avg_bp_pct": summary.get("mane_avg_bp_pct", 0.0),
            "weights": CONFIG.get("report", {}).get("composite_score_weights", {}),
        },
    })
    risk_df = get_risk_genes(merged_df)

    print(
        f"       Total genes: {summary['total_genes']:,} | "
        f"OK: {summary['ok_count']:,} | "
        f"High Risk: {summary['high_risk']} | "
        f"Variant Gap: {summary['variant_gap']} | "
        f"CDS Gap: {summary['cds_gap']}"
    )

    if excluded_count > 0:
        print(f"       Genes without MANE transcript excluded: {excluded_count:,}")

    print("[6/8] Estimating BED padding...")
    padding_values = compute_padding_estimates(representative_cds_df, bed_path)
    padding_summary = summarize_padding(padding_values)
    padding_interp = interpret_padding(padding_summary)
    padding_chart = make_padding_histogram(padding_values)

    print("[7/8] Generating chromosome comparison chart...")
    no_data_genes = set(
        merged_df.filter(pl.col("risk_class") == "No Data")["gene"].to_list()
    )
    clinvar_for_chart = clinvar_result_df
    if not clinvar_result_df.is_empty() and "GENE" in clinvar_result_df.columns:
        clinvar_for_chart = clinvar_result_df.filter(~pl.col("GENE").is_in(list(no_data_genes)))
    repr_cds_for_chart = representative_cds_df
    if not representative_cds_df.is_empty() and "gene_name" in representative_cds_df.columns:
        repr_cds_for_chart = representative_cds_df.filter(~pl.col("gene_name").is_in(list(no_data_genes)))
    chrom_chart = make_chromosome_chart_from_raw(clinvar_for_chart, repr_cds_for_chart)

    html_path = out_dir / "integrated_coverage_report.html"
    tsv_path = out_dir / "integrated_coverage_detail.tsv"

    print(f"[8/8] Generating report: {html_path}")
    render_integrated_html_report(
        summary=summary,
        merged_df=merged_df,
        risk_genes_df=risk_df,
        chrom_chart_base64=chrom_chart,
        bed_filename=bed_path.name,
        genome_build=genome_build,
        output_path=html_path,
        padding_summary=padding_summary,
        padding_interp=padding_interp,
        padding_chart_base64=padding_chart,
        reason_summary_df=reason_summary_df,
        reason_chart_base64=reason_chart,
        excluded_gene_count=excluded_count,
        metadata=metadata,
    )

    export_integrated_tsv(merged_df, tsv_path, metadata=metadata)
    print(f"       TSV saved: {tsv_path}")
    (out_dir / "integrated_coverage_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    from src.REPORT.panel_analysis import export_panel_evidence
    export_panel_evidence(mane_result, out_dir, clinvar_result_df)

    print("       Writing Summary Excel and BED files...")
    from src.REPORT.clinvar_filter import STRICT_REVIEW_STATUSES
    from src.REPORT.integrated_exports import build_integrated_exports
    from src.REPORT.mane_coverage import _resolve_fai_path
    build_integrated_exports(
        mane_result=mane_result,
        clinvar_df=clinvar_result_df,
        metadata=metadata,
        bed_path=bed_path,
        out_dir=out_dir,
        feature=feature,
        padding=padding,
        fai_path=_resolve_fai_path(genome_build) if padding else None,
        strict_statuses=STRICT_REVIEW_STATUSES,
        clinvar_source=_clinvar_source_name(genome_build),
    )

    return html_path


def _clinvar_source_name(genome_build: str) -> str | None:
    """Configured ClinVar VCF filename (the same lookup as load_pathogenic_clinvar)."""
    from src.CONFIG.loader import get_from_name

    report_cfg = CONFIG.get("report", {})
    name = report_cfg.get(f"clinvar_vcf_{genome_build}",
                          f"clinvarV{'37' if genome_build == 'grch37' else '38'}")
    try:
        return Path(get_from_name(CONFIG, "datasets", name)["path"]).name
    except Exception:
        return None


def _run_clinvar_pipeline(
    root: Path,
    bed_path: Path,
    genome_build: str = "grch38",
    bed_mode: str | None = None,
    normalization_padding_bp: int = DEFAULT_PADDING_BP,
    padding: int | None = None,
    feature: str = "CDS",
    gene_threshold: float | None = None,
    reference_result: dict | None = None,
) -> pl.DataFrame:
    """
    ClinVar VCF parsing → pathogenic filter → BED intersection.

    Args:
        root: Project root path.
        bed_path: User BED file path.
        genome_build: "grch37" or "grch38".
        bed_mode: "raw" for primary analysis or "padded" for sensitivity.
        normalization_padding_bp: Padding used only by the padded endpoint.

    Returns:
        DataFrame with 'covered' column.
    """
    filtered_df = load_pathogenic_clinvar(root, genome_build)
    effective_padding = validate_padding(
        padding if padding is not None else normalization_padding_bp
    )
    effective_mode = bed_mode or "selected_gene_union"
    return intersect_clinvar_variants(
        filtered_df,
        bed_path,
        genome_build,
        bed_mode=effective_mode,
        normalization_padding_bp=effective_padding,
        feature=feature, gene_threshold=gene_threshold, reference_result=reference_result,
    )


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Generate ClinVar + MANE integrated coverage report",
    )
    parser.add_argument(
        "--bed",
        type=Path,
        required=True,
        help="User BED file path",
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
        help="Output directory (default: output/integrated_report/)",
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
        help="Raw gene feature-union selection threshold (>=; default: 0.5)",
    )
    parser.add_argument("--feature", choices=["CDS", "exon"], default="CDS")
    args = parser.parse_args()

    run_integrated_report(
        bed_path=args.bed,
        genome_build=args.genome_build,
        output_dir=args.output_dir,
        project_root=args.work_dir,
        feature=args.feature,
        padding=args.padding,
        exon_cover_pct=args.exon_cover_pct,
    )


if __name__ == "__main__":
    main()
