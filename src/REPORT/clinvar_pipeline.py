"""ClinVar selected-gene eligibility and raw OR padded-reference inclusion.

Explicit raw/padded endpoints remain available for endpoint-specific audits.
"""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Literal

import polars as pl

from src.CONFIG.loader import CONFIG, get_from_name
from src.REPORT.bed_intersect import intersect_variants_with_bed
from src.REPORT.clinvar_filter import (
    DEFAULT_PATHOGENIC_CLNSIG_ALLOW_LIST,
    get_pathogenic_variants,
)
from src.REPORT.provenance import DEFAULT_PADDING_BP, validate_padding


ClinVarBedMode = Literal["raw", "padded", "selected_gene_union"]
PRIMARY_CLINVAR_BED_MODE: ClinVarBedMode = "selected_gene_union"


def intersect_clinvar_endpoints(
    eligible_variants: pl.DataFrame,
    raw_bed_path: str | Path,
    normalized_bed_path: str | Path,
) -> pl.DataFrame:
    """Assess the same eligible rows against both endpoints, counting each once.

    Eligibility/scope must be resolved by the caller before this operation.
    One input row is one parsed VCF ALT allele; gene expansion must happen
    after panel totals are calculated. Neither endpoint changes the denominator.
    """
    # The existing intersection function calls pybedtools.cleanup(), which
    # also removes registered normalized BedTool files. Snapshot both endpoints
    # before either call so callers may safely pass a generated BedTool.fn.
    with TemporaryDirectory(prefix="clinbed-endpoints-") as tmp:
        endpoints = []
        for label, source in [("raw", raw_bed_path), ("normalized", normalized_bed_path)]:
            source = Path(source)
            suffix = ".bed.gz" if str(source).endswith(".gz") else ".bed"
            target = Path(tmp) / (label + suffix)
            shutil.copyfile(source, target)
            endpoints.append(target)
        raw = intersect_variants_with_bed(eligible_variants, endpoints[0], normalize_mitochondrial_alias=True)
        normalized = intersect_variants_with_bed(eligible_variants, endpoints[1], normalize_mitochondrial_alias=True)
    return raw.rename({"covered": "raw_included"}).with_columns(
        normalized["covered"].alias("normalized_included"),
    ).with_columns(
        (pl.col("raw_included") | pl.col("normalized_included")).alias("covered"),
        pl.when(pl.col("raw_included") & pl.col("normalized_included"))
        .then(pl.lit("both"))
        .when(pl.col("raw_included")).then(pl.lit("raw_only"))
        .when(pl.col("normalized_included")).then(pl.lit("normalized_only"))
        .otherwise(pl.lit("neither")).alias("inclusion_state"),
    )


def assess_selected_gene_clinvar(
    filtered_variants: pl.DataFrame,
    selected_gene_symbols: set[str],
    raw_bed_path: str | Path,
    normalized_bed_path: str | Path,
    *,
    normalize_gene_aliases: bool = True,
) -> pl.DataFrame:
    """Restrict the eligible denominator to selected genes, then assess OR.

    Multi-gene annotation gates eligibility using any selected associated gene.
    Expansion is used only to find row IDs: each original parsed ALT row is
    retained once. A raw-only target in an unselected gene cannot bypass scope.
    """
    from src.REPORT.clinvar_filter import expand_variant_genes

    key = "__clinbed_scope_row"
    if key in filtered_variants.columns:
        raise ValueError(f"Reserved internal column present: {key}")
    if not normalize_gene_aliases:
        # The frozen paper used literal GENEINFO tokens. Preserve that policy
        # when comparing its endpoints; app alias normalization is separate.
        flags = []
        for row in filtered_variants.iter_rows(named=True):
            info = str(row.get("GENEINFO") or "").strip()
            genes = {entry.split(":", 1)[0].strip() for entry in info.split("|")}
            if not info or info == ".":
                genes = {str(row.get("GENE") or "").strip()}
            flags.append(bool(genes & selected_gene_symbols))
        scoped = filtered_variants.filter(pl.Series(flags, dtype=pl.Boolean))
        return intersect_clinvar_endpoints(scoped, raw_bed_path, normalized_bed_path)
    indexed = filtered_variants.with_row_index(key)
    from src.REPORT.gene_symbols import canonicalize_gene_symbols
    selected_gene_symbols = set(canonicalize_gene_symbols(
        pl.DataFrame({"GENE": sorted(selected_gene_symbols)}, schema={"GENE": pl.String}), "GENE",
    )["GENE"].to_list())
    expanded = expand_variant_genes(indexed)
    selected_ids = expanded.filter(pl.col("GENE").is_in(sorted(selected_gene_symbols))).select(key).unique()
    scoped = indexed.join(selected_ids, on=key, how="semi").drop(key)
    return intersect_clinvar_endpoints(scoped, raw_bed_path, normalized_bed_path)


def load_pathogenic_clinvar(root: Path, genome_build: str) -> pl.DataFrame:
    """Load the configured genome-build VCF with one shared filter policy."""
    report_cfg = CONFIG.get("report", {})
    vcf_key = f"clinvar_vcf_{genome_build}"
    vcf_name = report_cfg.get(vcf_key, f"clinvarV{'37' if genome_build == 'grch37' else '38'}")
    vcf_info = get_from_name(CONFIG, "datasets", vcf_name)
    return get_pathogenic_variants(
        root / vcf_info["path"],
        pathogenic_clnsig_prefixes=report_cfg.get(
            "pathogenic_clnsig_prefixes", ["Pathogenic", "Likely_pathogenic"]
        ),
        allowed_clnrevstat=report_cfg.get("allowed_clnrevstat"),
        max_variant_length=int(report_cfg.get("max_variant_length", 20)),
        pathogenic_clnsig_allow_list=report_cfg.get(
            "pathogenic_clnsig_allow_list",
            list(DEFAULT_PATHOGENIC_CLNSIG_ALLOW_LIST),
        ),
    )


def intersect_clinvar_variants(
    variants_df: pl.DataFrame,
    bed_path: str | Path,
    genome_build: str,
    bed_mode: ClinVarBedMode = PRIMARY_CLINVAR_BED_MODE,
    normalization_padding_bp: int = DEFAULT_PADDING_BP,
    *,
    feature: str = "CDS",
    gene_threshold: float | None = None,
    reference_result: dict | None = None,
) -> pl.DataFrame:
    """Intersect variants using the requested raw or padded endpoint."""
    bed_path = Path(bed_path)
    normalization_padding_bp = validate_padding(normalization_padding_bp)
    if bed_mode == "selected_gene_union":
        from src.REPORT.mane_coverage import (
            load_mane_gtf, analyze_mane_reference, validate_cds_threshold, _resolve_fai_path,
            DEFAULT_PRIMARY_CDS_THRESHOLD,
        )
        from src.REPORT.panel_analysis import (
            evaluation_reference, padded_reference_intervals, reference_bedtool,
        )

        threshold = validate_cds_threshold(gene_threshold if gene_threshold is not None else
            CONFIG.get("report", {}).get("mane_cds_coverage_threshold", DEFAULT_PRIMARY_CDS_THRESHOLD))
        result = reference_result if reference_result is not None else analyze_mane_reference(
            load_mane_gtf(genome_build, feature), bed_path, threshold,
        )
        intervals = padded_reference_intervals(
            evaluation_reference(result), normalization_padding_bp,
            _resolve_fai_path(genome_build) if normalization_padding_bp else None,
        )
        normalized = reference_bedtool(intervals)
        return assess_selected_gene_clinvar(
            variants_df, result["selected_gene_symbols"], bed_path, normalized.fn,
        )
    if bed_mode == "raw":
        endpoint = bed_path
    elif bed_mode == "padded":
        # Lazy import avoids coupling the direct BED intersection module to the
        # heavy GTF loader for the normal/raw path.
        from src.REPORT.mane_coverage import load_mane_gtf, normalize_panel_bed

        gtf = load_mane_gtf(genome_build, "CDS")
        endpoint = Path(normalize_panel_bed(gtf=gtf, user_bed_path=bed_path,
                                            normalization_padding_bp=normalization_padding_bp,
                                            genome_build=genome_build).fn)
    else:
        raise ValueError("bed_mode must be 'selected_gene_union', 'raw' or 'padded'")

    return intersect_variants_with_bed(
        variants_df,
        endpoint,
        normalize_mitochondrial_alias=(bed_mode == "padded"),
    )
