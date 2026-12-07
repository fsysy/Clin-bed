"""ClinVar pathogenic variant coverage report pipeline.

1) Parse raw ClinVar VCF and filter clear pathogenic variants
2) Intersect with user BED file
3) Compute coverage statistics
4) Output HTML report + TSV detail data
"""

import argparse
import json
import logging
from pathlib import Path

import polars as pl
from src.CONFIG.loader import CONFIG, find_root, get_from_name
from src.REPORT.clinvar_pipeline import intersect_clinvar_variants
from src.REPORT.clinvar_pipeline import load_pathogenic_clinvar
from src.REPORT.stats import (
    compute_coverage_summary,
    compute_gene_coverage,
    compute_chromosome_coverage,
    compute_variant_type_coverage,
    compute_clnrevstat_coverage,
)
from src.REPORT.renderer import render_html_report, export_tsv
from src.REPORT.vcf_export import (
    enrich_with_exon_info,
    compute_nearest_exon_dist,
    write_clinvar_vcf,
)
from src.REPORT.mane_coverage import DEFAULT_PRIMARY_CDS_THRESHOLD, load_mane_gtf
from src.REPORT.panel_analysis import ANALYSIS_FLOW_VERSION, REFERENCE_POLICY
from src.REPORT.uncov_reason import (
    assign_uncov_reasons,
    summarize_uncov_reasons,
    gene_uncov_reason_summary,
    make_reason_pie_chart,
)
from src.PROCESS.io.GTF_Loader import GTFLoader
from src.REPORT.provenance import DEFAULT_PADDING_BP, guard_output_directory, make_provenance, validate_padding

logger = logging.getLogger(__name__)


def _build_mane_gene_map(genome_build: str = "grch38") -> pl.DataFrame:
    """Build per-gene representative MANE transcript mapping from GENCODE GTF.

    Uses cached GTF loading when available.

    Args:
        genome_build: "grch37" or "grch38".

    Returns:
        DataFrame with columns: gene_name, Transcript, MANE_Status.
    """
    gtf = load_mane_gtf(genome_build, feature="transcript")

    select_df = gtf.df.filter(
        (pl.col("selection_class") == "MANE_Select") &
        pl.col("selection_resolved").fill_null(True)
    ) if "selection_class" in gtf.df.columns else gtf.df.filter(pl.col("top_tag") == "MANE_Select")
    gene_map = (
        select_df
        .select(["gene_id", "gene_name", "transcript_id", "top_tag", "top_rank"])
        .sort(by=["gene_id", "transcript_id"])
        .unique(subset=["gene_id"], keep="first")
        .select([
            pl.col("gene_name"),
            pl.col("transcript_id").alias("Transcript"),
            pl.col("top_tag").alias("MANE_Status"),
        ])
    )
    return gene_map


def _enrich_gene_df_with_mane(
    gene_df: pl.DataFrame,
    gene_map: pl.DataFrame,
    gene_col: str = "GENE",
) -> pl.DataFrame:
    """Add Transcript ID and MANE status columns to gene-level stats DataFrame.

    Args:
        gene_df: Result of compute_gene_coverage().
        gene_map: Result of _build_mane_gene_map().
        gene_col: Gene name column in gene_df.

    Returns:
        DataFrame with Transcript, MANE_Status columns added.
    """
    enriched = gene_df.join(
        gene_map,
        left_on=gene_col,
        right_on="gene_name",
        how="left",
    )

    ordered_cols = [gene_col, "Transcript", "MANE_Status"] + [
        c for c in gene_df.columns if c != gene_col
    ]
    return enriched.select(ordered_cols)


def run_report(
    bed_path: str | Path,
    output_dir: str | Path | None = None,
    project_root: Path | None = None,
    genome_build: str = "grch38",
    padding: int = DEFAULT_PADDING_BP,
) -> Path:
    """Run the report pipeline.

    Args:
        bed_path: User BED file path.
        output_dir: Output directory (uses config default if None).
        project_root: Project root (auto-detected if None).
        genome_build: Reference genome build ("grch37" or "grch38").

    Returns:
        Path to the generated HTML report.
    """
    root = project_root or find_root(__file__, "config.toml")
    report_cfg = CONFIG.get("report", {})

    out_dir = Path(output_dir) if output_dir else (root / report_cfg.get("output_dir", "output/report"))
    out_dir.mkdir(parents=True, exist_ok=True)

    bed_path = Path(bed_path)
    padding = validate_padding(padding)
    metadata = make_provenance(
        bed_path, genome_build, padding, "standalone_clinvar",
        intervals_transformed=padding > 0,
        intervals_merged=padding > 0,
        extra={"analysis_flow_version": ANALYSIS_FLOW_VERSION, **REFERENCE_POLICY,
               "feature": "CDS", "bed_coverage_padding_bp": 0,
               "gene_selection_threshold": float(report_cfg.get(
                   "mane_cds_coverage_threshold", DEFAULT_PRIMARY_CDS_THRESHOLD))},
    )
    guard_output_directory(out_dir, metadata)

    print(f"[1/4] Loading ClinVar pathogenic variants (cached): {genome_build}")
    filtered_df = load_pathogenic_clinvar(root, genome_build)
    print(f"       Pathogenic variants: {filtered_df.height:,}")

    mode = "selected_gene_union"
    print(f"[2/5] ClinVar BED intersection: {bed_path} (padding={padding}bp; {metadata['analysis_label']})")
    result_df = intersect_clinvar_variants(
        filtered_df, bed_path, genome_build,
        bed_mode=mode, normalization_padding_bp=padding,
    )

    summary = compute_coverage_summary(result_df)
    metadata.update({
        "bed_mode": mode,
        "primary_bed_mode": "selected_gene_union",
        "coverage_policy": "coordinate_overlap",
        "summary": summary,
    })
    (out_dir / "clinvar_coverage_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    gene_df = compute_gene_coverage(result_df)
    chrom_df = compute_chromosome_coverage(result_df)
    vt_df = compute_variant_type_coverage(result_df)
    revstat_df = compute_clnrevstat_coverage(result_df)
    print(f"       Covered: {summary['covered']:,} / {summary['total']:,} ({summary['coverage_pct']:.2f}%)")

    print("       Loading MANE transcript mapping...")
    gene_map = _build_mane_gene_map(genome_build)
    mane_gene_set = set(gene_map["gene_name"].to_list())
    gene_df = _enrich_gene_df_with_mane(gene_df, gene_map)

    print("[3/5] Enriching with exon info + uncovered reason classification...")
    result_df = _enrich_with_exon_data(result_df, gene_map, genome_build, root)
    result_df = assign_uncov_reasons(result_df, mane_gene_set)
    reason_summary_df = summarize_uncov_reasons(result_df)
    reason_chart = make_reason_pie_chart(reason_summary_df)
    gene_reason_df = gene_uncov_reason_summary(result_df)

    if not gene_reason_df.is_empty():
        gene_df = gene_df.join(gene_reason_df, left_on="GENE", right_on="GENE", how="left")
        gene_df = gene_df.with_columns(pl.col("uncov_reasons").fill_null(""))

    html_path = out_dir / "clinvar_coverage_report.html"
    tsv_path = out_dir / "clinvar_coverage_detail.tsv"

    print(f"[4/5] Generating report: {html_path}")
    render_html_report(
        summary=summary,
        gene_df=gene_df,
        chrom_df=chrom_df,
        variant_type_df=vt_df,
        clnrevstat_df=revstat_df,
        bed_filename=bed_path.name,
        output_path=html_path,
        reason_summary_df=reason_summary_df,
        reason_chart_base64=reason_chart,
        metadata=metadata,
    )
    export_tsv(result_df, tsv_path, metadata=metadata)
    print(f"       TSV saved: {tsv_path}")

    print("[5/5] Generating ClinVar VCF export...")
    vcf_result = _export_vcf(result_df, gene_map, genome_build, out_dir)
    print(f"       VCF saved: {vcf_result}")

    return html_path


def _enrich_with_exon_data(
    result_df: pl.DataFrame,
    gene_map: pl.DataFrame,
    genome_build: str,
    root: Path,
) -> pl.DataFrame:
    """Enrich variant DataFrame with exon info and nearest-CDS distance.

    Args:
        result_df: ClinVar result DataFrame with covered column.
        gene_map: MANE gene mapping.
        genome_build: "grch37" or "grch38".
        root: Project root path.

    Returns:
        DataFrame with exon_number, dist_nearest_exon, Transcript, MANE_Status columns.
    """
    enriched = result_df
    if "Transcript" not in enriched.columns:
        enriched = enriched.join(
            gene_map, left_on="GENE", right_on="gene_name", how="left",
        )

    try:
        gtf_name = "gencode_v48" if genome_build == "grch38" else "genecode_v48lift37"
        gtf_path = get_from_name(CONFIG, "datasets", gtf_name)["path"]
        gtf = GTFLoader(str(root / gtf_path))
        gtf.load()
        gtf.filter_by_feature("CDS")
        cds_df = gtf.df
        enriched = enrich_with_exon_info(enriched, cds_df)
        enriched = compute_nearest_exon_dist(enriched, cds_df)
    except (FileNotFoundError, KeyError, ValueError, OSError) as exc:
        logger.warning("Exon enrichment skipped: %s", exc)
        if "exon_number" not in enriched.columns:
            enriched = enriched.with_columns(
                pl.lit(None).cast(pl.Utf8).alias("exon_number"),
            )
        if "dist_nearest_exon" not in enriched.columns:
            enriched = enriched.with_columns(
                pl.lit(-1).alias("dist_nearest_exon"),
            )

    return enriched


def _export_vcf(
    result_df: pl.DataFrame,
    gene_map: pl.DataFrame,
    genome_build: str,
    out_dir: Path,
) -> Path:
    """Export enriched variant data as VCF.

    Args:
        result_df: Already-enriched ClinVar result DataFrame.
        gene_map: MANE gene mapping.
        genome_build: "grch37" or "grch38".
        out_dir: Output directory.

    Returns:
        Path to the generated VCF file.
    """
    vcf_path = out_dir / "clinvar_coverage.vcf"
    return write_clinvar_vcf(result_df, vcf_path, genome_build, compress=True)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Generate ClinVar pathogenic variant coverage report",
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
        default="grch38",
        choices=["grch37", "grch38"],
        help="Reference genome build (default: grch38)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: config output/report/)",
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
    args = parser.parse_args()

    run_report(
        bed_path=args.bed,
        output_dir=args.output_dir,
        project_root=args.work_dir,
        genome_build=args.genome_build,
        padding=args.padding,
    )


if __name__ == "__main__":
    main()
