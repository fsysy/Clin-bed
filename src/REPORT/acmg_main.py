"""
ACMG Secondary Findings (SF) coverage report pipeline.

1) ClinVar VCF → pathogenic filter → BED intersection (SF genes only)
2) MANE GTF → CDS coverage (SF genes only)
3) Per-gene dual metrics + overall SF score
4) HTML report + TSV export
"""

import argparse
import json
from pathlib import Path

import polars as pl

from src.CONFIG.loader import CONFIG, find_root
from src.REPORT.clinvar_pipeline import intersect_clinvar_variants
from src.REPORT.clinvar_pipeline import load_pathogenic_clinvar
from src.REPORT.mane_coverage import (
    DEFAULT_PRIMARY_CDS_THRESHOLD,
    build_mane_result,
    validate_cds_threshold,
)
from src.REPORT.acmg_sf import (
    load_acmg_sf_genes,
    filter_clinvar_for_sf,
    filter_mane_for_sf,
    compute_sf_clinvar_gene_stats,
    compute_sf_mane_gene_stats,
    merge_sf_gene_stats,
    compute_sf_summary,
)
from src.REPORT.acmg_renderer import render_acmg_html_report, export_acmg_tsv
from src.REPORT.uncov_reason import (
    assign_uncov_reasons,
    summarize_uncov_reasons,
    make_reason_pie_chart,
)
from src.REPORT.mane_coverage import load_mane_gtf
from src.REPORT.provenance import DEFAULT_PADDING_BP, guard_output_directory, make_provenance, validate_padding
from src.REPORT.mane_stats import (
    compute_clinical_plus_summary,
    compute_clinical_plus_gene_table,
    compute_select_vs_clinical_plus,
    compute_mane_completeness_metrics,
)


_DEFAULT_OUTPUT_DIR = "output/acmg_report"


def run_acmg_report(
    bed_path: str | Path,
    sf_version: str = "v3.3",
    genome_build: str = "grch38",
    output_dir: str | Path | None = None,
    project_root: Path | None = None,
    include_clinical_plus: bool = True,
    padding: int = DEFAULT_PADDING_BP,
    exon_cover_pct: float | None = None,
) -> Path:
    """
    ACMG SF coverage report pipeline.

    Args:
        bed_path: User BED file path.
        sf_version: ACMG SF version (e.g. "v3.2", "v3.3").
        genome_build: "grch37" or "grch38".
        output_dir: Output directory (None uses default).
        project_root: Project root (None auto-detects).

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
        bed_path, genome_build, padding, "acmg_secondary_findings",
        intervals_transformed=padding > 0,
        intervals_merged=padding > 0,
        extra={"sf_version": sf_version, "cds_coverage_threshold": threshold},
    )
    guard_output_directory(out_dir, metadata)

    sf_genes = load_acmg_sf_genes(sf_version)
    print(f"[1/5] ACMG SF {sf_version} gene list loaded ({len(sf_genes)} genes)")

    clinvar_result_df = _run_clinvar_pipeline(root, bed_path, genome_build, padding, threshold)
    print(f"[2/6] ClinVar pipeline done (total variants: {clinvar_result_df.height:,})")

    mane_gene_gtf = load_mane_gtf(genome_build, feature="transcript")
    mane_gene_set = set(mane_gene_gtf.df["gene_name"].unique().to_list())
    clinvar_result_df = assign_uncov_reasons(clinvar_result_df, mane_gene_set)

    sf_clinvar_df = filter_clinvar_for_sf(clinvar_result_df, sf_genes)
    clinvar_gene_stats = compute_sf_clinvar_gene_stats(sf_clinvar_df)
    print(f"       SF ClinVar variants: {sf_clinvar_df.height:,}")

    mane_result = build_mane_result(
        genome_build, bed_path, normalization_padding_bp=padding,
        exon_cover_pct=threshold,
    )
    representative_cds_df = mane_result["representative_cds_df"]
    print(f"[3/5] MANE pipeline done (total CDS: {representative_cds_df.height:,})")

    sf_mane_cds_df = filter_mane_for_sf(representative_cds_df, sf_genes)
    mane_gene_stats = compute_sf_mane_gene_stats(sf_mane_cds_df)
    print(f"       SF MANE CDS entries: {sf_mane_cds_df.height:,}")

    clinical_plus_cds_df = mane_result.get("clinical_plus_cds_df", pl.DataFrame())
    sf_clinical_plus_cds_df = filter_mane_for_sf(clinical_plus_cds_df, sf_genes)

    clinical_plus_summary = None
    clinical_plus_gene_df = pl.DataFrame()
    clinical_plus_comparison_df = pl.DataFrame()
    if include_clinical_plus and not sf_clinical_plus_cds_df.is_empty():
        clinical_plus_summary = compute_clinical_plus_summary(sf_clinical_plus_cds_df)
        clinical_plus_gene_df = compute_clinical_plus_gene_table(sf_clinical_plus_cds_df)
        clinical_plus_comparison_df = compute_select_vs_clinical_plus(
            sf_mane_cds_df, sf_clinical_plus_cds_df
        )

    print("[4/6] Merging dual metrics...")
    merged_df = merge_sf_gene_stats(sf_genes, clinvar_gene_stats, mane_gene_stats)
    summary = compute_sf_summary(merged_df)
    metadata["acmg_summary"] = summary
    metadata["mane_completeness"] = compute_mane_completeness_metrics(
        representative_cds_df
    )

    print(
        f"       SF Score: {summary['sf_score']:.1f}% "
        f"({summary['fully_covered']}/{summary['total_sf_genes']} fully covered)"
    )

    print("[5/6] Classifying uncovered variant reasons (SF genes)...")
    sf_reason_summary_df = summarize_uncov_reasons(sf_clinvar_df)
    sf_reason_chart = make_reason_pie_chart(sf_reason_summary_df)
    metadata["acmg_gap_categories"] = sf_reason_summary_df.to_dicts()

    html_path = out_dir / "acmg_sf_report.html"
    tsv_path = out_dir / "acmg_sf_detail.tsv"

    print(f"[6/6] Report generation: {html_path}")
    render_acmg_html_report(
        summary=summary,
        merged_df=merged_df,
        sf_version=sf_version,
        bed_filename=bed_path.name,
        output_path=html_path,
        reason_summary_df=sf_reason_summary_df,
        reason_chart_base64=sf_reason_chart,
        clinical_plus_summary=clinical_plus_summary,
        clinical_plus_gene_df=clinical_plus_gene_df,
        clinical_plus_comparison_df=clinical_plus_comparison_df,
        metadata=metadata,
    )
    export_acmg_tsv(merged_df, tsv_path, metadata=metadata)
    (out_dir / "acmg_sf_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"       TSV: {tsv_path}")

    return html_path


def _run_clinvar_pipeline(
    root: Path, bed_path: Path, genome_build: str = "grch38",
    padding: int = DEFAULT_PADDING_BP,
    gene_threshold: float | None = None,
) -> pl.DataFrame:
    """
    ClinVar VCF parsing → pathogenic filter (cached) → BED intersection.

    Args:
        root: Project root path.
        bed_path: User BED file path.
        genome_build: "grch37" or "grch38".

    Returns:
        DataFrame with 'covered' column.
    """
    filtered_df = load_pathogenic_clinvar(root, genome_build)
    padding = validate_padding(padding)
    return intersect_clinvar_variants(
        filtered_df, bed_path, genome_build,
        bed_mode="selected_gene_union",
        normalization_padding_bp=padding, gene_threshold=gene_threshold,
    )


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="ACMG Secondary Findings (SF) coverage report",
    )
    parser.add_argument(
        "--bed",
        type=Path,
        required=True,
        help="User BED file path (GRCh38)",
    )
    parser.add_argument(
        "--sf-version",
        type=str,
        default="v3.3",
        help="ACMG SF version (default: v3.3)",
    )
    parser.add_argument(
        "--genome-build",
        type=str,
        choices=["grch37", "grch38"],
        default="grch38",
        help="Genome build (default: grch38)",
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
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: output/acmg_report/)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Project root (default: auto-detect via config.toml)",
    )
    args = parser.parse_args()

    run_acmg_report(
        bed_path=args.bed,
        sf_version=args.sf_version,
        genome_build=args.genome_build,
        output_dir=args.output_dir,
        project_root=args.work_dir,
        padding=args.padding,
        exon_cover_pct=args.exon_cover_pct,
    )


if __name__ == "__main__":
    main()
