"""Canonical splice-site boundary adjustment for ClinVar BED endpoints.

This module deliberately keeps the submitted BED immutable.  It derives an
in-memory set of canonical intronic +/-1/2 positions only at MANE Select CDS
junctions where the submitted BED contains the adjacent terminal CDS base.
The adjusted endpoint is a target-definition sensitivity analysis, not an
assay-detectability claim.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl
from pybedtools import BedTool

from src.REPORT.bed_intersect import (
    _detect_chr_prefix,
    _ensure_uncompressed,
    _normalize_chrom,
)
from src.REPORT.vcf_utils import parse_mc_types
from src.REPORT.clinvar_filter import expand_variant_genes


def _variant_span(row: dict[str, Any]) -> tuple[str, int, int]:
    """Return the existing VCF-to-BED span convention."""
    chrom = str(row["CHROM"])
    start = int(row["POS"]) - 1
    end = start + max(1, len(str(row["REF"])))
    return chrom, start, end


def _variant_bedtool(df: pl.DataFrame, add_chr_prefix: bool) -> BedTool:
    rows = []
    for row in df.iter_rows(named=True):
        chrom, start, end = _variant_span(row)
        rows.append((_normalize_chrom(chrom, add_chr_prefix), start, end, str(row["__record_id"])))
    return BedTool.from_dataframe(pd.DataFrame(rows, columns=["chrom", "start", "end", "name"]))


def _site_bedtool(site_df: pl.DataFrame, add_chr_prefix: bool) -> BedTool:
    rows = [
        (
            _normalize_chrom(str(row["chrom"]), add_chr_prefix),
            int(row["position_0based"]),
            int(row["position_0based"]) + 1,
            str(row["site_id"]),
        )
        for row in site_df.iter_rows(named=True)
    ]
    return BedTool.from_dataframe(pd.DataFrame(rows, columns=["chrom", "start", "end", "name"]))


def _terminal_coverage(terminal_df: pl.DataFrame, bed_path: Path) -> dict[str, bool]:
    """Check one-base terminal CDS intervals against the submitted BED."""
    if terminal_df.is_empty():
        return {}
    add_prefix = _detect_chr_prefix(bed_path)
    rows = [
        (
            _normalize_chrom(str(row["chrom"]), add_prefix),
            int(row["terminal_0based"]),
            int(row["terminal_0based"]) + 1,
            str(row["terminal_id"]),
        )
        for row in terminal_df.iter_rows(named=True)
    ]
    query = BedTool.from_dataframe(pd.DataFrame(rows, columns=["chrom", "start", "end", "name"]))
    result = query.intersect(BedTool(_ensure_uncompressed(bed_path)), c=True)
    result_df = pl.from_pandas(result.to_dataframe(names=["chrom", "start", "end", "terminal_id", "count"]))
    return {str(row["terminal_id"]): int(row["count"]) > 0 for row in result_df.iter_rows(named=True)}


def derive_canonical_splice_sites(
    representative_cds_df: pl.DataFrame,
    bed_path: str | Path,
) -> pl.DataFrame:
    """Derive transcript-aware canonical splice positions and eligibility.

    GTF CDS coordinates are 1-based inclusive.  For every genomic gap between
    adjacent CDS rows of one MANE Select transcript, the low-side and high-side
    terminal CDS bases are tested independently.  Only an included terminal
    base licenses its adjacent two intronic positions.
    """
    bed_path = Path(bed_path)
    if representative_cds_df.is_empty():
        return pl.DataFrame()

    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in representative_cds_df.iter_rows(named=True):
        key = (
            str(row["transcript_id"]),
            str(row.get("gene_id") or ""),
            str(row["gene_name"]),
            str(row["strand"]),
        )
        groups[key].append(row)

    terminal_rows: list[dict[str, Any]] = []
    junctions: list[dict[str, Any]] = []
    terminal_counter = 0
    for (transcript_id, gene_id, gene_name, strand), rows in groups.items():
        ordered = sorted(rows, key=lambda item: (int(item["start"]), int(item["end"])))
        for left, right in zip(ordered, ordered[1:]):
            left_end = int(left["end"])
            right_start = int(right["start"])
            # The intron must contain the two canonical positions.  A one-base
            # genomic gap cannot supply a complete +/-1/2 definition.
            if right_start - left_end - 1 < 2:
                continue
            low_terminal = {
                "terminal_id": f"t{terminal_counter}",
                "chrom": str(left["seqname"]),
                "terminal_0based": left_end - 1,
                "gene_id": gene_id,
                "gene_name": gene_name,
                "transcript_id": transcript_id,
                "strand": strand,
                "side": "low",
                "junction_id": f"{transcript_id}:{left_end}-{right_start}",
            }
            terminal_counter += 1
            high_terminal = {
                "terminal_id": f"t{terminal_counter}",
                "chrom": str(right["seqname"]),
                "terminal_0based": right_start - 1,
                "gene_id": gene_id,
                "gene_name": gene_name,
                "transcript_id": transcript_id,
                "strand": strand,
                "side": "high",
                "junction_id": f"{transcript_id}:{left_end}-{right_start}",
            }
            terminal_counter += 1
            terminal_rows.extend([low_terminal, high_terminal])
            junctions.extend([low_terminal, high_terminal])

    if not junctions:
        return pl.DataFrame()
    terminal_df = pl.DataFrame(terminal_rows)
    coverage = _terminal_coverage(terminal_df, bed_path)

    site_rows: list[dict[str, Any]] = []
    site_counter = 0
    for terminal in junctions:
        terminal_included = coverage.get(terminal["terminal_id"], False)
        low = terminal["side"] == "low"
        strand = terminal["strand"]
        terminal_position = int(terminal["terminal_0based"])
        if strand == "+":
            site_type = "donor" if low else "acceptor"
            # Emit positions in junction-proximal transcript order.  For a
            # plus-strand acceptor, genomic order is -2 then -1, but the
            # transcript-relative labels are -1 then -2.
            positions = (
                [terminal_position + 1, terminal_position + 2]
                if low else [terminal_position - 1, terminal_position - 2]
            )
            offsets = [1, 2] if low else [-1, -2]
        elif strand == "-":
            site_type = "acceptor" if low else "donor"
            # On the minus strand, donor positions are likewise emitted
            # proximal-to-distal in transcript order rather than genomic order.
            positions = (
                [terminal_position + 1, terminal_position + 2]
                if low else [terminal_position - 1, terminal_position - 2]
            )
            offsets = [-1, -2] if low else [1, 2]
        else:
            raise ValueError(f"Unsupported transcript strand: {strand!r}")

        for transcript_offset, position in zip(offsets, positions):
            site_rows.append({
                "site_id": f"s{site_counter}",
                "chrom": terminal["chrom"],
                "position_0based": position,
                "position_1based": position + 1,
                "gene_id": terminal["gene_id"],
                "gene_name": terminal["gene_name"],
                "transcript_id": terminal["transcript_id"],
                "strand": strand,
                "site_type": site_type,
                "transcript_intronic_offset": f"{transcript_offset:+d}",
                "junction_id": terminal["junction_id"],
                "terminal_id": terminal["terminal_id"],
                "terminal_exonic_base_1based": int(terminal["terminal_0based"]) + 1,
                "terminal_exonic_base_raw_included": terminal_included,
                "adjustable": terminal_included,
            })
            site_counter += 1

    sites = pl.DataFrame(site_rows)
    site_terminal_df = sites.select(
        pl.col("site_id").alias("terminal_id"),
        "chrom",
        pl.col("position_0based").alias("terminal_0based"),
    )
    site_coverage = _terminal_coverage(site_terminal_df, bed_path)
    return sites.with_columns(
        pl.col("site_id").map_elements(
            lambda value: site_coverage.get(str(value), False), return_dtype=pl.Boolean,
        ).alias("raw_included"),
    )


def add_adjusted_coverage(
    clinvar_df: pl.DataFrame,
    canonical_sites_df: pl.DataFrame,
    bed_path: str | Path,
) -> pl.DataFrame:
    """Add adjusted coverage without changing the existing ``covered`` flag."""
    if clinvar_df.is_empty():
        return clinvar_df.with_columns(pl.lit(False).alias("covered_adjusted"))
    if "__record_id" not in clinvar_df.columns:
        raise ValueError("ClinVar dataframe must contain __record_id")
    extra = canonical_sites_df.filter(pl.col("adjustable")) if not canonical_sites_df.is_empty() else canonical_sites_df
    added: set[int] = set()
    if not extra.is_empty():
        query = _variant_bedtool(clinvar_df.filter(~pl.col("covered")), _detect_chr_prefix(Path(bed_path)))
        hits = query.intersect(_site_bedtool(extra, _detect_chr_prefix(Path(bed_path))), u=True)
        hit_df = pl.from_pandas(hits.to_dataframe(names=["chrom", "start", "end", "record_id"]))
        added = {int(value) for value in hit_df["record_id"].to_list()} if not hit_df.is_empty() else set()
    adjusted = [bool(row["covered"]) or int(row["__record_id"]) in added for row in clinvar_df.iter_rows(named=True)]
    return clinvar_df.with_columns(
        pl.Series("covered_adjusted", adjusted, dtype=pl.Boolean),
        pl.Series("newly_included_adjusted", [int(row["__record_id"]) in added for row in clinvar_df.iter_rows(named=True)], dtype=pl.Boolean),
    )


def add_adjusted_coverage_from_matches(
    clinvar_df: pl.DataFrame,
    eligible_matches: dict[int, list[dict[str, Any]]],
) -> pl.DataFrame:
    """Apply adjusted coverage from record-specific, gene-concordant matches.

    ``eligible_matches`` must already contain only canonical sites that are
    eligible for adjustment and whose MANE gene agrees with the existing
    ClinVar gene mapping for that record.  Using a record-specific mapping is
    important for multi-gene records: a site from another gene at the same
    coordinate cannot rescue the record unless that gene is annotated on the
    record.
    """
    if "__record_id" not in clinvar_df.columns:
        raise ValueError("ClinVar dataframe must contain __record_id")
    added = set(eligible_matches)
    return clinvar_df.with_columns(
        pl.Series(
            "covered_adjusted",
            [bool(row["covered"]) or int(row["__record_id"]) in added for row in clinvar_df.iter_rows(named=True)],
            dtype=pl.Boolean,
        ),
        pl.Series(
            "newly_included_adjusted",
            [not bool(row["covered"]) and int(row["__record_id"]) in added for row in clinvar_df.iter_rows(named=True)],
            dtype=pl.Boolean,
        ),
    )


def canonical_variant_matches(
    clinvar_df: pl.DataFrame,
    canonical_sites_df: pl.DataFrame,
    bed_path: str | Path,
) -> dict[int, list[dict[str, Any]]]:
    """Return all canonical-site annotations overlapped by each record."""
    if clinvar_df.is_empty() or canonical_sites_df.is_empty():
        return {}
    query = _variant_bedtool(clinvar_df, _detect_chr_prefix(Path(bed_path)))
    sites = _site_bedtool(canonical_sites_df, _detect_chr_prefix(Path(bed_path)))
    hits = query.intersect(sites, wa=True, wb=True)
    hit_df = pl.from_pandas(hits.to_dataframe(names=[
        "variant_chrom", "variant_start", "variant_end", "record_id",
        "site_chrom", "site_start", "site_end", "site_id",
    ]))
    site_by_id = {str(row["site_id"]): row for row in canonical_sites_df.iter_rows(named=True)}
    result: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in hit_df.iter_rows(named=True):
        result[int(row["record_id"])].append(site_by_id[str(row["site_id"])])
    return dict(result)


def restrict_canonical_matches_to_annotated_genes(
    clinvar_df: pl.DataFrame,
    matches: dict[int, list[dict[str, Any]]],
) -> dict[int, list[dict[str, Any]]]:
    """Keep coordinate matches whose site gene is in existing GENEINFO mapping.

    The helper deliberately delegates annotation expansion and symbol
    canonicalization to the existing ClinVar pipeline.  A multi-gene record is
    retained when any associated gene matches a canonical site's MANE gene.
    """
    if clinvar_df.is_empty() or not matches:
        return {}
    expanded = expand_variant_genes(clinvar_df, "GENE")
    gene_map: dict[int, set[str]] = defaultdict(set)
    for row in expanded.select(["__record_id", "GENE"]).iter_rows(named=True):
        gene = str(row["GENE"] or "").strip()
        if gene and gene != ".":
            gene_map[int(row["__record_id"])].add(gene)
    return {
        record_id: [site for site in sites if site["gene_name"] in gene_map.get(record_id, set())]
        for record_id, sites in matches.items()
        if any(site["gene_name"] in gene_map.get(record_id, set()) for site in sites)
    }


def classify_variant_context(
    row: dict[str, Any],
    canonical_matches: list[dict[str, Any]],
    clinvar_status: str,
) -> str:
    """Assign one mutually exclusive report category to a ClinVar record."""
    if canonical_matches:
        return "canonical splice-site ±1/2"
    if clinvar_status in {"no_gene_annotation", "non_mane_gene_annotation"}:
        return "non-MANE or mapping uncertain"
    types = set(parse_mc_types(str(row.get("MC", "") or "")))
    if any("UTR" in value for value in types):
        return "UTR"
    if any("splice_region" in value for value in types):
        return "other splice-region"
    if "intron_variant" in types:
        return "other intronic"
    coding_terms = {
        "coding_sequence_variant", "missense_variant", "synonymous_variant",
        "stop_gained", "stop_lost", "start_lost", "frameshift_variant",
        "inframe_insertion", "inframe_deletion", "protein_altering_variant",
    }
    if types & coding_terms:
        return "coding/CDS"
    if clinvar_status == "mane_mapped_out_of_scope":
        return "non-MANE or mapping uncertain"
    return "other"
