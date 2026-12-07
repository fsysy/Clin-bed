"""Intersection analysis between filtered ClinVar variants and user BED file.

Uses pybedtools to determine whether each variant is covered by user BED regions.
Supports both GRCh37 and GRCh38 ClinVar VCFs; user BED must match the VCF build.
"""

import warnings
from pathlib import Path

import pandas as pd
import pybedtools
import polars as pl
from pybedtools import BedTool


COVERAGE_POLICY = "coordinate_overlap"


def _ensure_uncompressed(bed_path: Path) -> str:
    """Return path string to an uncompressed BED file.

    bedtools misidentifies standard gzip BED as BAM ('missing SAM header').
    If the file is .gz, decompress to a temp file via pybedtools.

    Args:
        bed_path: BED file path (may be .gz).

    Returns:
        String path suitable for BedTool constructor.
    """
    path_str = str(bed_path)
    if not path_str.endswith(".gz"):
        return path_str
    import gzip
    import tempfile
    tmp = tempfile.NamedTemporaryFile(suffix=".bed", delete=False, mode="w")
    with gzip.open(bed_path, "rt") as fin:
        for line in fin:
            tmp.write(line)
    tmp.close()
    return tmp.name


def _detect_chr_prefix(bed_path: Path) -> bool:
    """Read the first data line of a BED file to detect 'chr' prefix usage."""
    import gzip
    opener = gzip.open if str(bed_path).endswith('.gz') else open
    with opener(bed_path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("track") or line.startswith("browser"):
                continue
            return line.split("\t")[0].startswith("chr")
    return False


def _normalize_chrom(
    chrom: str,
    add_prefix: bool,
    normalize_mitochondrial_alias: bool = False,
) -> str:
    """Normalize chromosome name to match user BED chr prefix convention.

    Args:
        chrom: Original chromosome name (e.g., "1" or "chr1").
        add_prefix: If True, add chr prefix; if False, remove it.

    Returns:
        Normalized chromosome name.
    """
    bare_chrom = chrom[3:] if chrom.lower().startswith("chr") else chrom
    if normalize_mitochondrial_alias and bare_chrom.casefold() in {"m", "mt"}:
        return "chrM" if add_prefix else "MT"

    has_prefix = chrom.startswith("chr")
    if add_prefix and not has_prefix:
        return f"chr{chrom}"
    if not add_prefix and has_prefix:
        return chrom[3:]
    return chrom


def _variants_to_bedtool(
    variants_df: pl.DataFrame,
    add_chr_prefix: bool,
    normalize_mitochondrial_alias: bool = False,
) -> BedTool:
    """Convert variant DataFrame to a BedTool object.

    VCF is 1-based, so BED conversion uses start = POS - 1.
    end spans the reference allele. Insertions therefore use only their
    1 bp VCF anchor, while deletions and MNVs use the full reference span.
    A variant is covered when any BED coordinate overlaps this interval.

    Args:
        variants_df: DataFrame with CHROM, POS, REF, ALT columns.
        add_chr_prefix: If True, add chr prefix to BED entries.

    Returns:
        BedTool object (chrom, start, end, variant_index).
    """
    bed_rows = []
    for idx, row in enumerate(variants_df.iter_rows(named=True)):
        chrom = _normalize_chrom(
            row["CHROM"], add_chr_prefix,
            normalize_mitochondrial_alias=normalize_mitochondrial_alias,
        )
        pos = row["POS"]
        ref_len = len(row["REF"])
        span = max(1, ref_len)
        start = pos - 1
        end = start + span
        bed_rows.append((chrom, start, end, str(idx)))

    bed_pd = pd.DataFrame(bed_rows, columns=["chrom", "start", "end", "name"])
    return BedTool.from_dataframe(bed_pd)


def intersect_variants_with_bed(
    variants_df: pl.DataFrame,
    bed_path: str | Path,
    *,
    normalize_mitochondrial_alias: bool = False,
) -> pl.DataFrame:
    """Add covered status to variant DataFrame based on user BED regions.

    Args:
        variants_df: DataFrame from filter_clear_pathogenic().
        bed_path: User BED file path.

    Returns:
        Original columns + 'covered' (bool) column.
    """
    bed_path = Path(bed_path)
    if not bed_path.exists():
        raise FileNotFoundError(f"BED file not found: {bed_path}")

    if variants_df.is_empty():
        return variants_df.with_columns(
            pl.lit(False).alias("covered"),
            pl.lit(COVERAGE_POLICY).alias("coverage_policy"),
        )

    user_has_chr = _detect_chr_prefix(bed_path)
    variant_bed = _variants_to_bedtool(
        variants_df,
        add_chr_prefix=user_has_chr,
        normalize_mitochondrial_alias=normalize_mitochondrial_alias,
    )
    user_bed = BedTool(_ensure_uncompressed(bed_path))
    if normalize_mitochondrial_alias:
        # Normalize BOTH sides: P15 uses chrMT while VCF and generated
        # reference endpoints may use MT/chrM. Never rewrite the input file.
        def normalize_interval(interval):
            interval.chrom = _normalize_chrom(
                interval.chrom, user_has_chr, normalize_mitochondrial_alias=True,
            )
            return interval
        user_bed = user_bed.each(normalize_interval).saveas()

    result = variant_bed.intersect(user_bed, c=True)

    covered_flags = []
    for interval in result:
        count = int(interval.fields[4])
        covered_flags.append(count > 0)

    if len(covered_flags) != variants_df.height:
        warnings.warn(
            f"Intersect result row count ({len(covered_flags)}) differs from "
            f"input variant count ({variants_df.height}).",
            stacklevel=2,
        )

    pybedtools.cleanup()

    return variants_df.with_columns(
        pl.Series("covered", covered_flags, dtype=pl.Boolean),
        pl.lit(COVERAGE_POLICY).alias("coverage_policy"),
    )
