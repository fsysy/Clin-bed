"""
MANE Transcript coverage report pipeline.

1) Load GENCODE GTF and filter clinical transcripts by MANE tag
2) Intersect user BED file with CDS regions
3) Select representative transcript per gene and compute coverage stats
4) Output HTML report + TSV detail data
"""

import argparse
import json
from pathlib import Path

import polars as pl

from src.CONFIG.loader import CONFIG, find_root
from src.REPORT.mane_coverage import (
    DEFAULT_PRIMARY_CDS_THRESHOLD,
    build_mane_result,
    build_mane_metadata,
    validate_cds_threshold,
)
from src.REPORT.provenance import DEFAULT_PADDING_BP
from src.REPORT.mane_stats import (
    compute_mane_summary,
    compute_gene_coverage,
    compute_tag_distribution,
    compute_chromosome_coverage,
    compute_uncovered_gene_list,
    compute_clinical_plus_summary,
    compute_clinical_plus_gene_table,
    compute_select_vs_clinical_plus,
    compute_selection_class_summary,
)
from src.REPORT.mane_renderer import render_mane_html_report, export_mane_tsv
from src.REPORT.gap_gc import compute_gap_gc_content, extract_gap_cds
from src.REPORT.gap_repeat import compute_gap_repeat_overlap
from src.REPORT.bed_export import enrich_with_user_regions, write_mane_bed
from src.REPORT.padding_estimator import (
    compute_padding_estimates,
    summarize_padding,
    interpret_padding,
    make_padding_histogram,
)
from src.REPORT.provenance import guard_output_directory, validate_padding


_DEFAULT_OUTPUT_DIR = "output/mane_report"


def run_mane_report(
    bed_path: str | Path,
    genome_build: str = "grch38",
    feature: str = "CDS",
    output_dir: str | Path | None = None,
    project_root: Path | None = None,
    include_clinical_plus: bool = True,
    normalization_padding_bp: int = DEFAULT_PADDING_BP,
    exon_cover_pct: float | None = None,
) -> Path:
    """
    Run MANE Transcript coverage report pipeline.

    Args:
        bed_path: User BED file path.
        genome_build: "grch37" or "grch38".
        feature: GTF feature type (default "CDS").
        output_dir: Output directory (use default if None).
        project_root: Project root (auto-detect if None).

    Returns:
        Path to generated HTML report.
    """
    root = project_root or find_root(__file__, "config.toml")
    out_dir = Path(output_dir) if output_dir else (root / _DEFAULT_OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    bed_path = Path(bed_path)

    result = build_mane_result(genome_build, bed_path, feature, normalization_padding_bp, exon_cover_pct)

    probe_detection = result.get("probe_detection", {"level": "none", "gap_pct": 0.0, "is_probe": False})
    representative_cds_df = result["select_cds_df"]
    representative_df = result["representative_df"]
    noncovered_genes_df = result["noncovered_genes_df"]
    clinical_plus_cds_df = result.get("plus_clinical_cds_df", pl.DataFrame())
    canonical_fallback_cds_df = result.get("canonical_fallback_cds_df", pl.DataFrame())
    unresolved_fallback_df = result.get("unresolved_fallback_df", pl.DataFrame())
    selection_candidates_df = result.get("selection_candidates_df", pl.DataFrame())

    summary = compute_mane_summary(representative_cds_df, noncovered_genes_df)
    gene_df = compute_gene_coverage(representative_cds_df)
    tag_df = compute_tag_distribution(representative_df)
    chrom_df = compute_chromosome_coverage(representative_cds_df)
    uncovered_genes = compute_uncovered_gene_list(noncovered_genes_df)

    clinical_plus_summary = None
    clinical_plus_gene_df = pl.DataFrame()
    clinical_plus_comparison_df = pl.DataFrame()
    if include_clinical_plus and not clinical_plus_cds_df.is_empty():
        print(f"[Clinical Plus] Analyzing {clinical_plus_cds_df.select('gene_name').unique().height} genes...")
        clinical_plus_summary = compute_clinical_plus_summary(clinical_plus_cds_df)
        clinical_plus_gene_df = compute_clinical_plus_gene_table(clinical_plus_cds_df)
        clinical_plus_comparison_df = compute_select_vs_clinical_plus(
            representative_cds_df, clinical_plus_cds_df
        )

    print(
        f"       Gene Coverage: {summary['covered_genes']:,}/{summary['total_genes']:,} "
        f"({summary['gene_coverage_pct']:.2f}%)"
    )
    print(
        f"       CDS Coverage:  {summary['covered_cds']:,}/{summary['total_cds']:,} "
        f"({summary['cds_coverage_pct']:.2f}%)"
    )

    gap_df = extract_gap_cds(representative_cds_df)
    gap_analysis_df = _run_gap_analysis(gap_df, genome_build)

    print("[Padding] Estimating BED padding relative to CDS boundaries...")
    padding_values = compute_padding_estimates(representative_cds_df, bed_path)
    padding_summary = summarize_padding(padding_values)
    padding_interp = interpret_padding(padding_summary)
    padding_chart = make_padding_histogram(padding_values)

    report_cfg = CONFIG.get("report", {})
    resolved_padding = validate_padding(normalization_padding_bp)
    resolved_threshold = validate_cds_threshold(
        exon_cover_pct if exon_cover_pct is not None else float(
            report_cfg.get("mane_cds_coverage_threshold", DEFAULT_PRIMARY_CDS_THRESHOLD)
        )
    )
    metadata = result.get(
        "metadata",
        build_mane_metadata(genome_build, feature, resolved_padding, resolved_threshold),
    )
    metadata["mane_summary"] = summary
    guard_output_directory(out_dir, metadata)

    html_path = out_dir / "mane_coverage_report.html"
    tsv_path = out_dir / "mane_coverage_detail.tsv"
    gap_tsv_path = out_dir / "gap_analysis_detail.tsv"

    print(f"[Report generation] {html_path}")
    render_mane_html_report(
        summary=summary,
        gene_df=gene_df,
        tag_df=tag_df,
        chrom_df=chrom_df,
        uncovered_genes_df=uncovered_genes,
        gap_analysis_df=gap_analysis_df,
        bed_filename=bed_path.name,
        genome_build=genome_build,
        output_path=html_path,
        padding_summary=padding_summary,
        padding_interp=padding_interp,
        padding_chart_base64=padding_chart,
        clinical_plus_summary=clinical_plus_summary,
        clinical_plus_gene_df=clinical_plus_gene_df,
        clinical_plus_comparison_df=clinical_plus_comparison_df,
        representative_cds_df=representative_cds_df,
        user_bed_path=bed_path,
        probe_detection=probe_detection,
        metadata=metadata,
        selection_candidates_df=selection_candidates_df,
        fallback_summary={
            "canonical_fallback": compute_selection_class_summary(canonical_fallback_cds_df),
            "unresolved_fallback": compute_selection_class_summary(unresolved_fallback_df),
        },
    )

    export_mane_tsv(representative_cds_df, tsv_path, metadata=metadata)
    print(f"[TSV saved]    {tsv_path}")

    for filename, frame in [
        ("plus_clinical_coverage.tsv", clinical_plus_cds_df),
        ("canonical_fallback_coverage.tsv", canonical_fallback_cds_df),
        ("unresolved_fallback_candidates.tsv", unresolved_fallback_df),
        ("selection_candidates.tsv", selection_candidates_df),
    ]:
        export_mane_tsv(frame, out_dir / filename, metadata=metadata)
    (out_dir / "mane_coverage_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    bed_export_path = out_dir / "mane_coverage_detail.bed"
    enriched_cds = enrich_with_user_regions(representative_cds_df, bed_path)
    write_mane_bed(enriched_cds, bed_export_path)
    print(f"[BED saved]    {bed_export_path}")

    if not gap_analysis_df.is_empty():
        _export_gap_tsv(gap_analysis_df, gap_tsv_path)
        print(f"[Gap analysis TSV] {gap_tsv_path}")

    from src.REPORT.panel_analysis import export_panel_evidence
    export_panel_evidence(result, out_dir)

    return html_path


def _run_gap_analysis(gap_df: pl.DataFrame, genome_build: str) -> pl.DataFrame:
    """
    Run GC content and repeat overlap analysis on gap CDS sequentially.

    Args:
        gap_df: CDS DataFrame with fraction < 1.0 (seqname, start, end columns required).
        genome_build: "grch37" or "grch38".

    Returns:
        DataFrame with gc_pct, gc_label, repeat_overlap_bp, repeat_fraction, repeat_types columns.
        Missing analysis files result in null/default values for those columns.
    """
    if gap_df.is_empty():
        return gap_df

    print(f"[Gap analysis] Computing GC content (total {len(gap_df):,} gap CDS)...")
    gap_df = compute_gap_gc_content(gap_df, genome_build)

    print("[Gap analysis] Computing repeat overlap...")
    gap_df = compute_gap_repeat_overlap(gap_df, genome_build)

    return gap_df


def _export_gap_tsv(gap_df: pl.DataFrame, output_path: Path) -> None:
    """
    Export gap analysis results to TSV.

    Args:
        gap_df: Gap CDS DataFrame with gc_pct, gc_label, repeat_overlap_bp,
                repeat_fraction, repeat_types columns.
        output_path: TSV output path.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    preferred_cols = [
        "seqname", "start", "end", "gene_name", "gene_id",
        "transcript_id", "ncbi_tr", "top_tag", "fraction",
        "gc_pct", "gc_label",
        "repeat_overlap_bp", "repeat_fraction", "repeat_types",
    ]
    export_cols = [c for c in preferred_cols if c in gap_df.columns]
    export_df = gap_df.select(export_cols)

    if "ncbi_tr" in export_df.columns:
        try:
            export_df = export_df.with_columns(
                pl.col("ncbi_tr").list.join(",").alias("ncbi_tr")
            )
        except (pl.exceptions.SchemaError, pl.exceptions.ComputeError, AttributeError):
            pass

    export_df.write_csv(output_path, separator="\t")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Generate MANE Transcript coverage report",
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
        "--feature",
        type=str,
        choices=["CDS", "exon"],
        default="CDS",
        help="GTF feature to analyze (default: CDS)",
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
        help="Output directory (default: output/mane_report/)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Project root (default: auto-detect from config.toml)",
    )
    args = parser.parse_args()

    run_mane_report(
        bed_path=args.bed,
        genome_build=args.genome_build,
        feature=args.feature,
        output_dir=args.output_dir,
        project_root=args.work_dir,
        normalization_padding_bp=args.padding,
        exon_cover_pct=args.exon_cover_pct,
    )


if __name__ == "__main__":
    main()
