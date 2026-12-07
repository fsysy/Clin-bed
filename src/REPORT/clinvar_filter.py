"""Parse ClinVar VCF records and build the broad small-variant set.

The broad set deliberately includes single-submitter records.  The strict set
is derived later from ``CLNREVSTAT`` and is never silently substituted for the
broad denominator.
"""

import gzip
from pathlib import Path
from typing import Any

import polars as pl

from src.REPORT.vcf_utils import parse_info_value as _parse_info_value
from src.REPORT.gene_symbols import canonicalize_gene_symbols
from src.CACHE.cache_manager import get_or_compute


BROAD_REVIEW_STATUSES = frozenset({
    "criteria_provided,_multiple_submitters,_no_conflicts",
    "criteria_provided,_single_submitter",
    "practice_guideline",
    "reviewed_by_expert_panel",
})
STRICT_REVIEW_STATUSES = frozenset({
    "criteria_provided,_multiple_submitters,_no_conflicts",
    "practice_guideline",
    "reviewed_by_expert_panel",
})
DEFAULT_PATHOGENIC_CLNSIG_ALLOW_LIST = (
    "Pathogenic",
    "Likely_pathogenic",
    "Pathogenic/Likely_pathogenic",
    "Pathogenic,_low_penetrance",
    "Likely_pathogenic,_low_penetrance",
    "Likely_pathogenic/Likely_pathogenic,_low_penetrance",
    "Likely_pathogenic/Pathogenic,_low_penetrance",
    "Pathogenic/Pathogenic,_low_penetrance",
    "Pathogenic/Likely_pathogenic,_low_penetrance",
    "Pathogenic/Likely_pathogenic/Pathogenic,_low_penetrance",
)


def classify_variant_type(ref: str, alt: str) -> str:
    """Classify one literal VCF allele; symbolic ALT is not a small variant."""
    if alt.startswith("<") and alt.endswith(">"):
        return "symbolic"
    if ref == "." or alt == ".":
        return "unknown"
    if len(ref) == 1 and len(alt) == 1:
        return "SNV"
    if len(ref) == 1 and len(alt) > 1:
        return "insertion"
    if len(ref) > 1 and len(alt) == 1:
        return "deletion"
    if len(ref) == len(alt):
        return "MNV"
    return "complex_indel"


def _variant_length(ref: str, alt: str) -> int:
    """Return the max literal allele length used by the small-variant limit."""
    if alt.startswith("<") and alt.endswith(">"):
        return 0
    return max(len(ref), len(alt))


def _is_pathogenic_clnsig(
    value: str,
    allow_list: set[str],
    prefixes: list[str],
) -> bool:
    """Apply an explicit allow-list, with conservative prefix fallback.

    A compound value is accepted only when every pipe-separated classification
    is pathogenic/likely pathogenic.  Thus ``Pathogenic|Benign`` cannot pass
    merely because it starts with ``Pathogenic``.
    """
    raw = (value or "").strip()
    if not raw or raw == ".":
        return False
    if allow_list:
        if raw in allow_list:
            return True
        tokens = [token.strip() for token in raw.split("|")]
        return len(tokens) > 1 and all(token in allow_list for token in tokens)

    tokens = [token.strip() for token in raw.split("|")]
    return bool(tokens) and all(
        any(token.startswith(prefix) for prefix in prefixes)
        for token in tokens
    )


def _has_conflicting_classification(value: str | None) -> bool:
    return bool(value and value not in {"", "."})


def _with_variant_annotations(df: pl.DataFrame) -> pl.DataFrame:
    """Add explicit variant type and max-allele-length columns."""
    if df.is_empty():
        return df.with_columns(
            pl.Series("VARIANT_TYPE", [], dtype=pl.Utf8),
            pl.Series("VARIANT_LENGTH", [], dtype=pl.Int64),
        )
    types = [classify_variant_type(r["REF"], r["ALT"]) for r in df.iter_rows(named=True)]
    lengths = [_variant_length(r["REF"], r["ALT"]) for r in df.iter_rows(named=True)]
    return df.with_columns(
        pl.Series("VARIANT_TYPE", types, dtype=pl.Utf8),
        pl.Series("VARIANT_LENGTH", lengths, dtype=pl.Int64),
    )


def _extract_gene_symbol(geneinfo: str | None) -> str:
    """
    Extract gene symbol from GENEINFO field.

    Args:
        geneinfo: e.g. "BRCA1:672" or "BRCA1:672|BRCA1-AS1:100133089"

    Returns:
        First gene symbol (empty string if none).
    """
    if not geneinfo:
        return ""
    first_entry = geneinfo.split("|")[0]
    return first_entry.split(":")[0]


def expand_variant_genes(
    df: pl.DataFrame,
    gene_col: str = "GENE",
) -> pl.DataFrame:
    """Expand multi-gene ClinVar records into one row per unique gene.

    Variant-level totals should use the original DataFrame. Gene-level
    aggregations should call this helper so records such as
    ``GENE1:1|GENE2:2`` contribute to both genes.
    """
    if df.is_empty() or gene_col not in df.columns or "__variant_gene_expanded" in df.columns:
        return df

    if "GENEINFO" not in df.columns:
        return canonicalize_gene_symbols(df, gene_col)

    expanded = (
        df.with_row_index("__variant_row")
        .with_columns(
            pl.col("GENEINFO").fill_null("").str.split("|").alias("__gene_entry")
        )
        .explode("__gene_entry", empty_as_null=True)
        .with_columns(
            pl.when(pl.col("__gene_entry").str.contains(":"))
            .then(pl.col("__gene_entry").str.extract(r"^([^:]+)", 1))
            .otherwise(pl.col("__gene_entry"))
            .alias("__expanded_gene")
        )
        .with_columns(
            pl.when(
                pl.col("__expanded_gene").is_null()
                | (pl.col("__expanded_gene") == "")
            )
            .then(pl.col(gene_col))
            .otherwise(pl.col("__expanded_gene"))
            .alias(gene_col),
            pl.lit(True).alias("__variant_gene_expanded"),
        )
        .unique(subset=["__variant_row", gene_col], maintain_order=True)
        .drop("__variant_row", "__gene_entry", "__expanded_gene")
    )
    return canonicalize_gene_symbols(expanded, gene_col)


def parse_clinvar_vcf(vcf_path: str | Path) -> pl.DataFrame:
    """
    Parse raw ClinVar VCF and return a DataFrame.

    Extracted fields: CHROM, POS, REF, ALT, CLNSIG, CLNREVSTAT, GENEINFO, GENE, CLNVC, MC

    Args:
        vcf_path: ClinVar VCF path (.vcf.gz or .vcf).

    Returns:
        Parsed full variant DataFrame.
    """
    vcf_path = Path(vcf_path)
    if not vcf_path.exists():
        raise FileNotFoundError(f"ClinVar VCF not found: {vcf_path}")

    rows: list[dict[str, Any]] = []
    open_fn = gzip.open if vcf_path.name.endswith(".gz") else open

    with open_fn(vcf_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                continue

            parts = line.rstrip("\n").split("\t")
            if len(parts) < 8:
                continue

            chrom, pos, vcf_id, ref, alt, _, _, info = parts[:8]
            clnsig = _parse_info_value(info, "CLNSIG") or ""
            clnsigconf = _parse_info_value(info, "CLNSIGCONF") or ""
            clnrevstat = _parse_info_value(info, "CLNREVSTAT") or ""
            allele_id = _parse_info_value(info, "ALLELEID") or ""
            variation_id = vcf_id if vcf_id != "." else ""
            geneinfo = _parse_info_value(info, "GENEINFO") or ""
            clnvc = _parse_info_value(info, "CLNVC") or ""
            mc = _parse_info_value(info, "MC") or ""

            # Treat each ALT allele as one variant.  ClinVar's current VCF is
            # usually biallelic, but this keeps synthetic/legacy inputs safe.
            for alt_allele in alt.split(","):
                rows.append({
                    "CHROM": chrom,
                    "POS": int(pos),
                    "VCF_ID": variation_id,
                    "VARIATION_ID": variation_id,
                    "ALLELE_ID": allele_id,
                    "REF": ref,
                    "ALT": alt_allele,
                    "CLNSIG": clnsig,
                    "CLNSIGCONF": clnsigconf,
                    "CLNREVSTAT": clnrevstat,
                    "GENEINFO": geneinfo,
                    "GENE": _extract_gene_symbol(geneinfo),
                    "CLNVC": clnvc,
                    "MC": mc,
                })

    if not rows:
        return pl.DataFrame(
            schema={
                "CHROM": pl.Utf8, "POS": pl.Int64, "VCF_ID": pl.Utf8,
                "VARIATION_ID": pl.Utf8, "ALLELE_ID": pl.Utf8,
                "REF": pl.Utf8, "ALT": pl.Utf8,
                "CLNSIG": pl.Utf8, "CLNSIGCONF": pl.Utf8,
                "CLNREVSTAT": pl.Utf8, "GENEINFO": pl.Utf8,
                "GENE": pl.Utf8, "CLNVC": pl.Utf8, "MC": pl.Utf8,
            }
        )
    return _with_variant_annotations(pl.DataFrame(rows))


def filter_clear_pathogenic(
    df: pl.DataFrame,
    pathogenic_clnsig_prefixes: list[str] | None = None,
    allowed_clnrevstat: list[str] | None = None,
    max_variant_length: int = 20,
    pathogenic_clnsig_allow_list: list[str] | None = None,
) -> pl.DataFrame:
    """
    Filter for pathogenic variants only.

    Args:
        df: DataFrame from parse_clinvar_vcf().
        pathogenic_clnsig_prefixes: Prefix fallback when no allow-list is set.
        allowed_clnrevstat: Allowed CLNREVSTAT values (exact match).
        max_variant_length: Maximum of literal REF/ALT allele lengths (bp).
        pathogenic_clnsig_allow_list: Explicit accepted CLNSIG values.

    Returns:
        Filtered DataFrame.
    """
    if pathogenic_clnsig_prefixes is None and pathogenic_clnsig_allow_list is None:
        pathogenic_clnsig_allow_list = list(DEFAULT_PATHOGENIC_CLNSIG_ALLOW_LIST)
    if pathogenic_clnsig_prefixes is None:
        pathogenic_clnsig_prefixes = ["Pathogenic", "Likely_pathogenic"]
    if allowed_clnrevstat is None:
        allowed_clnrevstat = sorted(BROAD_REVIEW_STATUSES)

    annotated = _with_variant_annotations(df)
    allow_set = set(pathogenic_clnsig_allow_list or [])
    sig_flags = [
        _is_pathogenic_clnsig(row["CLNSIG"], allow_set, pathogenic_clnsig_prefixes)
        and not _has_conflicting_classification(row.get("CLNSIGCONF"))
        for row in annotated.iter_rows(named=True)
    ]
    filtered = annotated.with_columns(pl.Series("_sig_allowed", sig_flags)).filter(pl.col("_sig_allowed"))

    filtered = filtered.filter(pl.col("CLNREVSTAT").is_in(allowed_clnrevstat))
    filtered = filtered.filter(
        (pl.col("VARIANT_TYPE") != "symbolic")
        & (pl.col("VARIANT_TYPE") != "unknown")
        & (pl.col("VARIANT_LENGTH") <= max_variant_length)
    )
    return filtered.drop("_sig_allowed")


def get_pathogenic_variants(
    vcf_path: str | Path,
    pathogenic_clnsig_prefixes: list[str] | None = None,
    allowed_clnrevstat: list[str] | None = None,
    max_variant_length: int = 20,
    pathogenic_clnsig_allow_list: list[str] | None = None,
) -> pl.DataFrame:
    """
    Cached version of parse + filter pipeline.

    On cache hit, skips VCF parsing entirely and returns a Parquet-stored DataFrame.

    Args:
        vcf_path: ClinVar VCF path.
        pathogenic_clnsig_prefixes: CLNSIG prefixes to include.
        allowed_clnrevstat: Allowed CLNREVSTAT values.
        max_variant_length: Maximum REF/ALT length.

    Returns:
        Filtered pathogenic variant DataFrame.
    """
    vcf_path = Path(vcf_path)

    if pathogenic_clnsig_prefixes is None:
        pathogenic_clnsig_prefixes = ["Pathogenic", "Likely_pathogenic"]
    if pathogenic_clnsig_allow_list is None:
        pathogenic_clnsig_allow_list = list(DEFAULT_PATHOGENIC_CLNSIG_ALLOW_LIST)
    if allowed_clnrevstat is None:
        allowed_clnrevstat = [
            "criteria_provided,_multiple_submitters,_no_conflicts",
            "criteria_provided,_single_submitter",
            "practice_guideline",
            "reviewed_by_expert_panel",
        ]

    params = {
        "prefixes": sorted(pathogenic_clnsig_prefixes),
        "revstat": sorted(allowed_clnrevstat),
        "max_len": max_variant_length,
        "clnsig_allow_list": sorted(pathogenic_clnsig_allow_list or DEFAULT_PATHOGENIC_CLNSIG_ALLOW_LIST),
        "_schema": 4,
    }

    def _compute() -> pl.DataFrame:
        raw = parse_clinvar_vcf(vcf_path)
        return filter_clear_pathogenic(
            raw,
            pathogenic_clnsig_prefixes=pathogenic_clnsig_prefixes,
            allowed_clnrevstat=allowed_clnrevstat,
            max_variant_length=max_variant_length,
            pathogenic_clnsig_allow_list=pathogenic_clnsig_allow_list,
        )

    return get_or_compute(
        category="clinvar",
        label="pathogenic",
        sources=[vcf_path],
        params=params,
        compute_fn=_compute,
    )
