"""
Export ClinVar pathogenic variant coverage results as VCF format.

Generates a VCF file annotated with coverage status, gene information,
transcript mapping, exon number, and distance to the nearest CDS/exon.
Optionally compressed with bgzip and indexed with tabix.
"""

import logging
import subprocess
from datetime import datetime
from pathlib import Path

import pybedtools
import polars as pl
from pybedtools import BedTool

from src.REPORT.bed_intersect import _normalize_chrom

logger = logging.getLogger(__name__)

def enrich_with_exon_info(
    variants_df: pl.DataFrame,
    gtf_cds_df: pl.DataFrame,
) -> pl.DataFrame:
    """
    Map each variant to its overlapping CDS exon number via interval lookup.

    Args:
        variants_df: ClinVar result DataFrame with CHROM, POS, REF, ALT, covered columns.
        gtf_cds_df: GTF CDS DataFrame with seqname, start, end, exon_number columns.

    Returns:
        DataFrame with added 'exon_number' column (null if not in CDS).
    """
    if variants_df.is_empty() or gtf_cds_df.is_empty():
        return variants_df.with_columns(pl.lit(None).cast(pl.Utf8).alias("exon_number"))

    has_exon_col = "exon_number" in gtf_cds_df.columns
    if not has_exon_col:
        return variants_df.with_columns(pl.lit(None).cast(pl.Utf8).alias("exon_number"))

    cds_has_chr = str(gtf_cds_df["seqname"][0]).startswith("chr")
    add_chr = cds_has_chr

    var_bed_rows: list[str] = []
    for idx, row in enumerate(variants_df.iter_rows(named=True)):
        chrom = _normalize_chrom(row["CHROM"], add_chr)
        pos = row["POS"]
        start = pos - 1
        ref_len = len(row["REF"])
        alt_len = len(row["ALT"])
        end = start + max(ref_len, alt_len)
        var_bed_rows.append(f"{chrom}\t{start}\t{end}\t{idx}")

    var_bedtool = BedTool("\n".join(var_bed_rows), from_string=True)

    cds_bed_rows: list[str] = []
    for rec in gtf_cds_df.iter_rows(named=True):
        exon_num = rec.get("exon_number", ".")
        cds_bed_rows.append(f"{rec['seqname']}\t{rec['start']}\t{rec['end']}\t{exon_num}")

    cds_bedtool = BedTool("\n".join(cds_bed_rows), from_string=True)

    intersected = var_bedtool.intersect(cds_bedtool, loj=True)

    exon_map: dict[int, str] = {}
    for feat in intersected:
        fields = str(feat).strip().split("\t")
        var_idx = int(fields[3])
        exon_num = fields[7] if len(fields) > 7 and fields[7] != "." else None
        if exon_num and var_idx not in exon_map:
            exon_map[var_idx] = exon_num

    exon_numbers = [exon_map.get(i) for i in range(variants_df.height)]
    pybedtools.cleanup()

    return variants_df.with_columns(
        pl.Series("exon_number", exon_numbers, dtype=pl.Utf8),
    )


def compute_nearest_exon_dist(
    variants_df: pl.DataFrame,
    gtf_cds_df: pl.DataFrame,
) -> pl.DataFrame:
    """
    Compute distance from each variant to the nearest CDS/exon boundary.

    Args:
        variants_df: ClinVar result DataFrame with CHROM, POS columns.
        gtf_cds_df: GTF CDS DataFrame with seqname, start, end columns.

    Returns:
        DataFrame with added 'dist_nearest_exon' column (0 if within CDS).
    """
    if variants_df.is_empty() or gtf_cds_df.is_empty():
        return variants_df.with_columns(pl.lit(0).alias("dist_nearest_exon"))

    cds_has_chr = str(gtf_cds_df["seqname"][0]).startswith("chr")
    add_chr = cds_has_chr

    var_bed_rows: list[str] = []
    for idx, row in enumerate(variants_df.iter_rows(named=True)):
        chrom = _normalize_chrom(row["CHROM"], add_chr)
        pos = row["POS"]
        start = pos - 1
        end = start + max(len(row["REF"]), len(row["ALT"]))
        var_bed_rows.append(f"{chrom}\t{start}\t{end}\t{idx}")

    var_bedtool = BedTool("\n".join(var_bed_rows), from_string=True)

    cds_bed_rows: list[str] = []
    for rec in gtf_cds_df.iter_rows(named=True):
        cds_bed_rows.append(f"{rec['seqname']}\t{rec['start']}\t{rec['end']}")

    cds_bedtool = BedTool("\n".join(cds_bed_rows), from_string=True)

    try:
        var_sorted = var_bedtool.sort()
        cds_sorted = cds_bedtool.sort()
        closest = var_sorted.closest(cds_sorted, d=True)

        dist_map: dict[int, int] = {}
        for feat in closest:
            fields = str(feat).strip().split("\t")
            var_idx = int(fields[3])
            dist = int(fields[-1])
            if var_idx not in dist_map or dist < dist_map[var_idx]:
                dist_map[var_idx] = max(0, dist)

        distances = [dist_map.get(i, -1) for i in range(variants_df.height)]
    except (pybedtools.BedToolsError, ValueError, OSError) as exc:
        logger.warning("Nearest exon distance computation failed, defaulting to 0: %s", exc)
        distances = [0] * variants_df.height

    pybedtools.cleanup()

    return variants_df.with_columns(
        pl.Series("dist_nearest_exon", distances, dtype=pl.Int64),
    )


def write_clinvar_vcf(
    variants_df: pl.DataFrame,
    output_path: str | Path,
    genome_build: str = "grch38",
    compress: bool = True,
) -> Path:
    """
    Write ClinVar coverage results as a VCF file.

    Args:
        variants_df: DataFrame with coverage status and enrichment columns.
        output_path: Output VCF path (without .gz extension).
        genome_build: "grch37" or "grch38".
        compress: If True, bgzip and tabix index the output.

    Returns:
        Path to the final VCF file (.vcf or .vcf.gz).
    """
    output_path = Path(output_path)
    if output_path.suffix == ".gz":
        output_path = output_path.with_suffix("")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    assembly = "GRCh37" if genome_build == "grch37" else "GRCh38"
    today = datetime.now().strftime("%Y%m%d")

    header_lines = [
        "##fileformat=VCFv4.3",
        f"##fileDate={today}",
        f"##reference={assembly}",
        '##source=clin_bed ClinVar coverage analysis',
        '##INFO=<ID=COVERED,Number=0,Type=Flag,Description="Included by the configured coordinate endpoint (raw OR reference for scoped analysis)">',
        '##INFO=<ID=RAW_INCLUDED,Number=0,Type=Flag,Description="Reference span overlaps raw BED">',
        '##INFO=<ID=NORMALIZED_INCLUDED,Number=0,Type=Flag,Description="Reference span overlaps the selected transcript reference endpoint">',
        '##INFO=<ID=GENE,Number=1,Type=String,Description="Gene symbol">',
        '##INFO=<ID=CLNSIG,Number=1,Type=String,Description="ClinVar clinical significance">',
        '##INFO=<ID=CLNREVSTAT,Number=1,Type=String,Description="ClinVar review status">',
        '##INFO=<ID=CLNVC,Number=1,Type=String,Description="Variant type">',
        '##INFO=<ID=MC,Number=1,Type=String,Description="Molecular consequence">',
        '##INFO=<ID=ALLELEID,Number=1,Type=Integer,Description="ClinVar Allele ID from source INFO/ALLELEID">',
        '##INFO=<ID=VARIATIONID,Number=1,Type=String,Description="Source VCF ID / ClinVar variation identifier">',
        '##INFO=<ID=TX,Number=1,Type=String,Description="MANE Select transcript ID">',
        '##INFO=<ID=EXON,Number=1,Type=String,Description="Exon number">',
        '##INFO=<ID=DIST_NEAREST_EXON,Number=1,Type=Integer,Description="Distance to nearest CDS in bp (0 if within CDS)">',
        '##INFO=<ID=UNCOV_REASON,Number=1,Type=String,Description="Reason for non-coverage">',
        '##FILTER=<ID=COVERED,Description="Included by the configured coordinate endpoint">',
        '##FILTER=<ID=NOT_COVERED,Description="Outside the configured coordinate endpoint">',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
    ]

    data_lines: list[str] = []
    for row in variants_df.iter_rows(named=True):
        chrom = str(row.get("CHROM", "."))
        pos = str(row.get("POS", "."))
        ref = str(row.get("REF", "."))
        alt = str(row.get("ALT", "."))
        covered = row.get("covered", False)

        filt = "COVERED" if covered else "NOT_COVERED"

        info_parts: list[str] = []
        if covered:
            info_parts.append("COVERED")
        if row.get("raw_included", False):
            info_parts.append("RAW_INCLUDED")
        if row.get("normalized_included", False):
            info_parts.append("NORMALIZED_INCLUDED")

        gene = row.get("GENE")
        if gene:
            info_parts.append(f"GENE={gene}")

        clnsig = row.get("CLNSIG")
        if clnsig:
            info_parts.append(f"CLNSIG={clnsig}")

        clnrevstat = row.get("CLNREVSTAT")
        if clnrevstat:
            info_parts.append(f"CLNREVSTAT={clnrevstat}")

        clnvc = row.get("CLNVC")
        if clnvc:
            info_parts.append(f"CLNVC={clnvc}")

        mc = row.get("MC")
        if mc:
            info_parts.append(f"MC={mc}")

        tx = row.get("Transcript")
        if tx:
            info_parts.append(f"TX={tx}")

        exon = row.get("exon_number")
        if exon:
            info_parts.append(f"EXON={exon}")

        dist = row.get("dist_nearest_exon")
        if dist is not None and dist >= 0:
            info_parts.append(f"DIST_NEAREST_EXON={dist}")

        if not covered:
            uncov_reason = row.get("uncov_reason", "")
            if uncov_reason:
                info_parts.append(f"UNCOV_REASON={uncov_reason}")
            else:
                info_parts.append("UNCOV_REASON=NOT_IN_BED")

        variation_id = row.get("VARIATION_ID") or row.get("VCF_ID") or "."
        allele_id = row.get("ALLELE_ID")
        if allele_id:
            info_parts.append(f"ALLELEID={allele_id}")
        if variation_id != ".":
            info_parts.append(f"VARIATIONID={variation_id}")
        info_str = ";".join(info_parts) if info_parts else "."
        data_lines.append(
            f"{chrom}\t{pos}\t{variation_id}\t{ref}\t{alt}\t.\t{filt}\t{info_str}"
        )

    vcf_content = "\n".join(header_lines) + "\n" + "\n".join(data_lines) + "\n"
    output_path.write_text(vcf_content, encoding="utf-8")

    if compress:
        return _bgzip_and_tabix(output_path)

    return output_path


def _bgzip_and_tabix(vcf_path: Path) -> Path:
    """
    Compress VCF with bgzip and create tabix index.

    Falls back to uncompressed VCF if tools are not available.

    Args:
        vcf_path: Path to uncompressed VCF file.

    Returns:
        Path to .vcf.gz file (or original .vcf if compression failed).
    """
    gz_path = Path(str(vcf_path) + ".gz")

    try:
        subprocess.run(
            ["bgzip", "-f", str(vcf_path)],
            check=True, capture_output=True, text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("[vcf_export] bgzip not available, keeping uncompressed VCF")
        return vcf_path

    try:
        subprocess.run(
            ["tabix", "-p", "vcf", str(gz_path)],
            check=True, capture_output=True, text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("[vcf_export] tabix not available, skipping index creation")

    return gz_path
