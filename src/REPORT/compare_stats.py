"""
Multi-panel benchmarking statistics.

Runs ClinVar + MANE pipelines for up to 3 BED panels and computes
cross-panel comparison metrics: overlap, unique missing, ranking.
"""

from pathlib import Path
from typing import Any

import polars as pl

from src.CONFIG.loader import CONFIG, find_root
from src.REPORT.clinvar_pipeline import load_pathogenic_clinvar
from src.REPORT.clinvar_pipeline import intersect_clinvar_variants
from src.REPORT.mane_coverage import (
    load_mane_gtf,
    compute_bed_coverage,
    split_selection_classes,
    build_mane_metadata,
    DEFAULT_PRIMARY_CDS_THRESHOLD,
    apply_cds_coverage_threshold,
    validate_cds_threshold,
)
from src.PROCESS.io.TRConverter import TRConverter
from src.REPORT.integrated_stats import (
    compute_cv_all_stats,
    compute_clinvar_gene_stats,
    compute_composite_score,
    merge_gene_stats_mane_only,
    build_merged_mane_cds,
    compute_integrated_summary,
)
from src.REPORT.provenance import DEFAULT_PADDING_BP, validate_padding


def _variant_key(row: dict[str, Any]) -> str:
    """Build unique variant identifier from CHROM:POS:REF>ALT."""
    return f"{row['CHROM']}:{row['POS']}:{row['REF']}>{row['ALT']}"


def parse_and_filter_clinvar(project_root: Path, genome_build: str = "grch38") -> pl.DataFrame:
    """
    Parse ClinVar VCF and apply pathogenic filter (shared across all panels).

    Args:
        project_root: Project root directory.
        genome_build: "grch37" or "grch38".

    Returns:
        Filtered pathogenic variant DataFrame (before BED intersection).
    """
    return load_pathogenic_clinvar(project_root, genome_build)


def run_mane_for_bed(
    genome_build: str,
    bed_path: Path,
    gtf: Any,
    trconv: Any,
    normalization_padding_bp: int = DEFAULT_PADDING_BP,
    exon_cover_pct: float | None = None,
) -> dict[str, pl.DataFrame]:
    """
    Run MANE CDS coverage for a single BED using pre-loaded GTF and TRConverter.

    Args:
        genome_build: "grch37" or "grch38".
        bed_path: User BED file path.
        gtf: Pre-loaded GTFLoader instance.
        trconv: Pre-loaded TRConverter instance.
        normalization_padding_bp: Explicit post hoc boundary padding in bp (default 0).
        exon_cover_pct: Minimum coverage fraction to count exon as covered (None = use config).

    Returns:
        Dict with representative_cds_df and other MANE result DataFrames.
    """
    _report_cfg = CONFIG.get("report", {})
    _padding = validate_padding(normalization_padding_bp)
    _threshold = validate_cds_threshold(
        exon_cover_pct if exon_cover_pct is not None
        else float(_report_cfg.get("mane_cds_coverage_threshold", DEFAULT_PRIMARY_CDS_THRESHOLD))
    )

    from src.REPORT.mane_coverage import analyze_mane_reference, _build_selection_result
    result = analyze_mane_reference(gtf, bed_path, _threshold)
    merged = trconv.convert_ncbi_tr(result["full_df"])
    frames = _build_selection_result(merged.filter(pl.col("gene_selected")))
    primary = merged.filter(pl.col("is_selected").fill_null(False) & (pl.col("selection_class") == "MANE_Select"))
    frames["covered_genes_df"] = primary.filter(pl.col("gene_selected"))
    frames["noncovered_genes_df"] = primary.filter(~pl.col("gene_selected"))
    frames["selection_candidates_df"] = _build_selection_result(merged)["selection_candidates_df"]
    frames["unresolved_fallback_df"] = merged.filter(pl.col("selection_class") == "unresolved_fallback")
    return {**result, **frames, "full_df": merged,
            "metadata": build_mane_metadata(genome_build, "CDS", _padding, _threshold, bed_path, "compare")}


def run_all_panels(
    bed_paths: list[Path],
    genome_build: str = "grch38",
    project_root: Path | None = None,
    normalization_padding_bp: int = DEFAULT_PADDING_BP,
    exon_cover_pct: float | None = None,
) -> dict[str, Any]:
    """
    Execute ClinVar + MANE pipelines for all panels and compute comparison data.

    ClinVar VCF parsing and MANE GTF loading are performed once,
    then BED intersection / coverage is computed per panel.

    Args:
        bed_paths: List of BED file paths (2-3 panels).
        genome_build: "grch37" or "grch38".
        project_root: Project root (auto-detected if None).

    Returns:
        Comprehensive comparison dict with per-panel and cross-panel data.
    """
    if len(bed_paths) < 2 or len(bed_paths) > 3:
        raise ValueError("BED files must be specified (2-3).")

    root = project_root or find_root(__file__, "config.toml")
    panel_names = [p.stem for p in bed_paths]

    print(f"[1/5] ClinVar VCF parsing + filtering ({genome_build})...")
    filtered_clinvar_df = parse_and_filter_clinvar(root, genome_build)
    print(f"       Pathogenic variants: {filtered_clinvar_df.height:,}")

    print(f"[2/5] Loading MANE GTF ({genome_build})...")
    gtf = load_mane_gtf(genome_build, "CDS")
    trconv = TRConverter(genome_build)
    trconv.load_TR()

    panel_clinvar: list[pl.DataFrame] = []
    panel_mane: list[dict[str, pl.DataFrame]] = []
    panel_cv_all: list[dict[str, Any]] = []

    for i, bed_path in enumerate(bed_paths):
        label = panel_names[i]
        print(f"[3/5] Panel {i + 1}/{len(bed_paths)} analysis: {label}")

        print("       ClinVar BED intersection...")
        effective_padding = validate_padding(normalization_padding_bp)
        cv_result = intersect_clinvar_variants(
            filtered_clinvar_df, bed_path, genome_build,
            bed_mode="selected_gene_union",
            normalization_padding_bp=effective_padding, gene_threshold=exon_cover_pct,
        )
        panel_clinvar.append(cv_result)
        panel_cv_all.append(compute_cv_all_stats(cv_result))

        print("       MANE CDS coverage...")
        mane_result = run_mane_for_bed(genome_build, bed_path, gtf, trconv, normalization_padding_bp, exon_cover_pct)
        panel_mane.append(mane_result)

    print("[4/5] Cross-panel statistics comparison (merged MANE CDS)...")
    panel_summaries = []
    panel_merged_dfs = []
    for i in range(len(bed_paths)):
        cv_gene = compute_clinvar_gene_stats(panel_clinvar[i])
        effective_padding = validate_padding(normalization_padding_bp)
        mn_gene = build_merged_mane_cds(
            panel_mane[i]["full_df"], bed_paths[i],
            normalization_padding_bp=effective_padding,
            coverage_threshold=exon_cover_pct,
            genome_build=genome_build,
        )
        merged, excluded = merge_gene_stats_mane_only(cv_gene, mn_gene)
        summary = compute_integrated_summary(merged)
        summary.update(panel_cv_all[i])
        panel_summaries.append(summary)
        panel_merged_dfs.append(merged)
        if excluded > 0:
            print(f"       Panel {panel_names[i]}: {excluded} non-MANE genes excluded")

    print("[5/5] Cross-analysis (Venn, unique missing, ranking)...")
    cv_overlap = compute_variant_overlap_sets(panel_names, panel_clinvar)
    gene_overlap = compute_gene_overlap_sets(
        panel_names,
        [m["representative_cds_df"] for m in panel_mane],
    )
    ranking = compute_panel_ranking(panel_names, panel_summaries)
    gene_comparison = compute_gene_comparison(panel_names, panel_merged_dfs)
    unique_missing = compute_unique_missing(panel_names, panel_clinvar, panel_mane)

    return {
        "panel_names": panel_names,
        "bed_paths": bed_paths,
        "panel_summaries": panel_summaries,
        "panel_merged_dfs": panel_merged_dfs,
        "panel_clinvar_dfs": panel_clinvar,
        "panel_mane_results": panel_mane,
        "cv_overlap": cv_overlap,
        "gene_overlap": gene_overlap,
        "ranking_df": ranking,
        "gene_comparison_df": gene_comparison,
        "unique_missing": unique_missing,
    }


def compute_variant_overlap_sets(
    panel_names: list[str],
    panel_clinvar_dfs: list[pl.DataFrame],
) -> dict[str, Any]:
    """
    Compute ClinVar covered-variant sets per panel for Venn analysis.

    Args:
        panel_names: Panel name labels.
        panel_clinvar_dfs: Per-panel ClinVar result DataFrames.

    Returns:
        Dict with per-panel sets, intersection sizes, and total variant count.
    """
    covered_sets: list[set[str]] = []
    all_keys: set[str] = set()

    for df in panel_clinvar_dfs:
        keys = set()
        for row in df.filter(pl.col("covered")).iter_rows(named=True):
            keys.add(_variant_key(row))
        covered_sets.append(keys)
        for row in df.iter_rows(named=True):
            all_keys.add(_variant_key(row))

    return _build_overlap_result(panel_names, covered_sets, len(all_keys))


def compute_gene_overlap_sets(
    panel_names: list[str],
    panel_mane_cds_dfs: list[pl.DataFrame],
) -> dict[str, Any]:
    """
    Compute fully-covered gene sets per panel for Venn analysis.

    A gene is "fully covered" if all its primary CDS rows are threshold-covered.

    Args:
        panel_names: Panel name labels.
        panel_mane_cds_dfs: Per-panel representative CDS DataFrames.

    Returns:
        Dict with per-panel sets, intersection sizes, and total gene count.
    """
    covered_sets: list[set[str]] = []
    all_genes: set[str] = set()

    for df in panel_mane_cds_dfs:
        gene_col = "gene_id" if "gene_id" in df.columns else "gene_name"
        if df.is_empty() or gene_col not in df.columns:
            covered_sets.append(set())
            continue

        all_genes.update(df[gene_col].unique().to_list())

        gene_stats = (
            df.group_by(gene_col)
            .agg(
                pl.len().alias("total"),
                pl.col("covered").sum().alias("covered_n"),
            )
            .filter(pl.col("covered_n") >= pl.col("total"))
        )
        covered_sets.append(set(gene_stats[gene_col].to_list()))

    return _build_overlap_result(panel_names, covered_sets, len(all_genes))


def _build_overlap_result(
    panel_names: list[str],
    sets: list[set[str]],
    total: int,
) -> dict[str, Any]:
    """
    Build overlap analysis result from sets.

    Args:
        panel_names: Panel labels.
        sets: Per-panel item sets.
        total: Total number of unique items.

    Returns:
        Dict with sets, sizes, intersections for 2 or 3 panels.
    """
    n = len(sets)
    result: dict[str, Any] = {
        "panel_names": panel_names,
        "sets": sets,
        "sizes": [len(s) for s in sets],
        "total": total,
    }

    if n >= 2:
        result["ab"] = len(sets[0] & sets[1])
        result["a_only"] = len(sets[0] - sets[1] - (sets[2] if n == 3 else set()))
        result["b_only"] = len(sets[1] - sets[0] - (sets[2] if n == 3 else set()))

    if n == 3:
        result["ac"] = len(sets[0] & sets[2])
        result["bc"] = len(sets[1] & sets[2])
        result["abc"] = len(sets[0] & sets[1] & sets[2])
        result["c_only"] = len(sets[2] - sets[0] - sets[1])
        result["ab_only"] = len((sets[0] & sets[1]) - sets[2])
        result["ac_only"] = len((sets[0] & sets[2]) - sets[1])
        result["bc_only"] = len((sets[1] & sets[2]) - sets[0])
    elif n == 2:
        result["a_only"] = len(sets[0] - sets[1])
        result["b_only"] = len(sets[1] - sets[0])
        result["ab_only"] = result["ab"]

    return result


def compute_panel_ranking(
    panel_names: list[str],
    panel_summaries: list[dict[str, Any]],
    weights: dict[str, float] | None = None,
) -> pl.DataFrame:
    """
    Rank panels by composite coverage score.

    Default score = 0.4 * cv_all_pct + 0.3 * mane_cds_pct
    + 0.3 * mane_avg_bp_pct. Weights are configurable in config.toml.

    cv_all_pct: ClinVar P/LP coverage over ALL variants (not restricted to MANE genes).

    Args:
        panel_names: Panel labels.
        panel_summaries: Per-panel compute_integrated_summary() + compute_cv_all_stats() results.

    Returns:
        Ranked DataFrame with panel name, metrics, and composite score.
    """
    rows = []
    for name, s in zip(panel_names, panel_summaries):
        cv_pct = s.get("cv_all_pct", 0.0)
        mane_cds = s.get("mane_cds_pct", 0.0)
        mane_bp = s.get("mane_avg_bp_pct", 0.0)
        composite = compute_composite_score(s, weights)

        rows.append({
            "panel": name,
            "cv_all_pct": cv_pct,
            "mane_cds_pct": mane_cds,
            "mane_avg_bp_pct": mane_bp,
            "total_genes": s.get("total_genes", 0),
            "high_risk": s.get("high_risk", 0),
            "ok_count": s.get("ok_count", 0),
            "composite_score": composite,
        })

    return (
        pl.DataFrame(rows)
        .sort("composite_score", descending=True)
        .with_row_index("rank", offset=1)
    )


def compute_gene_comparison(
    panel_names: list[str],
    panel_merged_dfs: list[pl.DataFrame],
) -> pl.DataFrame:
    """
    Build gene-level comparison matrix across panels.

    For each gene, shows per-panel ClinVar coverage %, MANE CDS coverage %,
    and risk classification.

    Args:
        panel_names: Panel labels.
        panel_merged_dfs: Per-panel merge_gene_stats() results.

    Returns:
        DataFrame with gene and per-panel metrics.
    """
    use_gene_id = any(
        not df.is_empty() and "gene_id" in df.columns
        for df in panel_merged_dfs
    )
    key_col = "gene_id" if use_gene_id else "gene"
    all_keys: set[str] = set()
    display_names: dict[str, str] = {}
    for df in panel_merged_dfs:
        if not df.is_empty() and key_col in df.columns:
            for row in df.select([key_col] + (["gene"] if use_gene_id and "gene" in df.columns else [])).iter_rows(named=True):
                key = row[key_col]
                if key is not None:
                    all_keys.add(key)
                    if use_gene_id:
                        display_names[key] = row.get("gene", key)

    if not all_keys:
        return pl.DataFrame(schema={"gene": pl.Utf8})

    if use_gene_id:
        base = pl.DataFrame({key_col: sorted(all_keys)}).with_columns(
            pl.col(key_col).replace(display_names).alias("gene")
        )
    else:
        base = pl.DataFrame({"gene": sorted(all_keys)})

    for name, df in zip(panel_names, panel_merged_dfs):
        if df.is_empty():
            base = base.with_columns(
                pl.lit(None).cast(pl.Float64).alias(f"{name}_cv_pct"),
                pl.lit(0.0).alias(f"{name}_mane_pct"),
                pl.lit("No Data").alias(f"{name}_risk"),
            )
            continue

        select_cols = [key_col]
        # base already has one display name per stable gene ID. Joining each
        # panel's display name again creates repeated gene_right columns.
        rename_map: dict[str, str] = {}

        has_cv_total = "cv_total" in df.columns
        if "cv_pct" in df.columns:
            select_cols.append("cv_pct")
            rename_map["cv_pct"] = f"{name}_cv_pct"
        if has_cv_total:
            select_cols.append("cv_total")
            rename_map["cv_total"] = f"{name}_cv_total"
        if "mane_cds_pct" in df.columns:
            select_cols.append("mane_cds_pct")
            rename_map["mane_cds_pct"] = f"{name}_mane_pct"
        if "risk_class" in df.columns:
            select_cols.append("risk_class")
            rename_map["risk_class"] = f"{name}_risk"

        panel_df = df.select(select_cols).rename(rename_map)
        if use_gene_id and "gene_right" in panel_df.columns:
            panel_df = panel_df.drop("gene_right")
        base = base.join(panel_df, on=key_col, how="left", suffix="_right")

        cv_pct_col = f"{name}_cv_pct"
        cv_total_col = f"{name}_cv_total"
        if cv_pct_col in base.columns and cv_total_col in base.columns:
            base = base.with_columns(
                pl.when(pl.col(cv_total_col).is_null() | (pl.col(cv_total_col) == 0))
                .then(None)
                .otherwise(pl.col(cv_pct_col).fill_null(0.0))
                .alias(cv_pct_col)
            )
            base = base.drop(cv_total_col)
        elif cv_pct_col in base.columns:
            base = base.with_columns(pl.col(cv_pct_col).fill_null(0.0))

        mane_col = f"{name}_mane_pct"
        if mane_col in base.columns:
            base = base.with_columns(pl.col(mane_col).fill_null(0.0))
        risk_col = f"{name}_risk"
        if risk_col in base.columns:
            base = base.with_columns(pl.col(risk_col).fill_null("No Data"))

    return base.sort("gene")


def compute_unique_missing(
    panel_names: list[str],
    panel_clinvar_dfs: list[pl.DataFrame],
    panel_mane_results: list[dict[str, pl.DataFrame]],
) -> dict[str, dict[str, Any]]:
    """
    Find variants and genes uniquely missing in each panel.

    "Uniquely missing" means the item is uncovered in this panel but
    covered in ALL other panels.

    Args:
        panel_names: Panel labels.
        panel_clinvar_dfs: Per-panel ClinVar result DataFrames.
        panel_mane_results: Per-panel MANE result dicts.

    Returns:
        Dict keyed by panel name, each containing unique_missing_variants
        and unique_missing_genes counts and gene lists.
    """
    n = len(panel_names)

    cv_covered: list[set[str]] = []
    for df in panel_clinvar_dfs:
        keys = set()
        for row in df.filter(pl.col("covered")).iter_rows(named=True):
            keys.add(_variant_key(row))
        cv_covered.append(keys)

    all_variant_keys: set[str] = set()
    for df in panel_clinvar_dfs:
        for row in df.iter_rows(named=True):
            all_variant_keys.add(_variant_key(row))

    gene_covered: list[set[str]] = []
    for result in panel_mane_results:
        cds_df = result.get("select_cds_df", result["representative_cds_df"])
        gene_col = "gene_id" if "gene_id" in cds_df.columns else "gene_name"
        if cds_df.is_empty() or gene_col not in cds_df.columns:
            gene_covered.append(set())
            continue
        gene_stats = (
            cds_df.group_by(gene_col)
            .agg(
                pl.len().alias("total"),
                pl.col("covered").sum().alias("covered_n"),
            )
            .filter(pl.col("covered_n") >= pl.col("total"))
        )
        gene_covered.append(set(gene_stats[gene_col].to_list()))

    result_dict: dict[str, dict[str, Any]] = {}

    for i, name in enumerate(panel_names):
        others_cv = set.intersection(*(cv_covered[j] for j in range(n) if j != i)) if n > 1 else set()
        my_missing_cv = all_variant_keys - cv_covered[i]
        unique_missing_cv = my_missing_cv & others_cv

        others_gene = set.intersection(*(gene_covered[j] for j in range(n) if j != i)) if n > 1 else set()
        all_genes: set[str] = set()
        for gc in gene_covered:
            all_genes.update(gc)
        my_missing_gene = all_genes - gene_covered[i]
        unique_missing_gene = my_missing_gene & others_gene

        result_dict[name] = {
            "unique_missing_variant_count": len(unique_missing_cv),
            "unique_missing_gene_count": len(unique_missing_gene),
            "unique_missing_genes": sorted(unique_missing_gene)[:50],
        }

    return result_dict
