"""
GC content analysis for gap CDS regions.

Computes GC content for CDS regions with coverage below 100% in the MANE Report,
providing reference information for potential sequencing GC bias.
"""

import gzip
import logging
import shutil
from pathlib import Path
from typing import Optional

import polars as pl
from pyfaidx import Fasta

from src.CONFIG.loader import CONFIG, find_root, get_from_name

logger = logging.getLogger(__name__)

GC_LABEL_RANGES: list[tuple[float, float, str]] = [
    (0.0, 25.0, "AT-rich"),
    (25.0, 35.0, "Low GC"),
    (35.0, 65.0, "Normal"),
    (65.0, 75.0, "High GC"),
    (75.0, 100.1, "GC-rich"),
]


def _resolve_fasta_path(genome_build: str) -> Optional[Path]:
    """
    Return the FASTA path corresponding to genome_build.

    Uses the path from config.toml (.fa.gz). If an uncompressed file (.fa) exists,
    it is preferred. If only .fa.gz exists, decompresses automatically and returns
    the decompressed path.

    Args:
        genome_build: "grch37" or "grch38".

    Returns:
        Absolute path to the FASTA file. None if file not found.
    """
    if genome_build not in ("grch37", "grch38"):
        raise ValueError("genome_build must be 'grch37' or 'grch38'.")

    fasta_name = "fastaV37" if genome_build == "grch37" else "fastaV38"

    try:
        fasta_info = get_from_name(CONFIG, "datasets", fasta_name)
    except ValueError:
        logger.warning("Dataset '%s' not found in config.toml.", fasta_name)
        return None

    project_root = find_root(__file__)
    config_path = project_root / fasta_info["path"]

    decompressed_path = _strip_gz_extension(config_path)
    if decompressed_path.exists():
        return decompressed_path

    if config_path.exists():
        if config_path.suffix == ".gz":
            return _decompress_gzip(config_path, decompressed_path)
        return config_path

    logger.warning(
        "Reference sequence file not found for %s: %s (or %s)",
        genome_build.upper(),
        config_path,
        decompressed_path,
    )
    return None


def _strip_gz_extension(path: Path) -> Path:
    """
    Return path with .gz extension removed.

    Args:
        path: Original file path.

    Returns:
        Path with .gz removed. Returns original if not .gz.
    """
    if path.suffix == ".gz":
        return path.with_suffix("")
    return path


def _decompress_gzip(gz_path: Path, out_path: Path) -> Path:
    """
    Decompress a .gz file.

    Args:
        gz_path: Path to compressed file.
        out_path: Output file path.

    Returns:
        Path to decompressed file.
    """
    logger.info("Decompressing FASTA: %s -> %s", gz_path, out_path)
    with gzip.open(gz_path, "rb") as f_in, open(out_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    logger.info("Decompression complete: %s", out_path)
    return out_path


def _detect_fasta_chr_prefix(fasta: Fasta) -> bool:
    """
    Detect whether the FASTA file uses chr prefix from the first contig name.

    Args:
        fasta: pyfaidx Fasta instance.

    Returns:
        True if chr prefix is used.
    """
    first_key = list(fasta.keys())[0]
    return first_key.startswith("chr")


def _normalize_chrom_for_fasta(
    chrom: str,
    fasta_has_chr: bool,
) -> str:
    """
    Convert GTF seqname to match FASTA chr convention.

    Args:
        chrom: Chromosome name from GTF (e.g., "1", "chr1").
        fasta_has_chr: Whether FASTA uses chr prefix.

    Returns:
        Chromosome name converted to FASTA convention.
    """
    has_chr = chrom.startswith("chr")
    if fasta_has_chr and not has_chr:
        return f"chr{chrom}"
    if not fasta_has_chr and has_chr:
        return chrom[3:]
    return chrom


def _compute_gc_for_sequence(seq: str) -> Optional[float]:
    """
    Compute GC content (%) for a sequence string.

    N bases are excluded from the denominator.
    Returns None if valid bases (A/T/G/C) are less than 50% of total.

    Args:
        seq: DNA sequence string (uppercase).

    Returns:
        GC% (0.0-100.0) or None if insufficient valid bases.
    """
    if not seq:
        return None

    upper_seq = seq.upper()
    total = len(upper_seq)
    n_count = upper_seq.count("N")
    effective = total - n_count

    if effective < total * 0.5:
        return None

    gc_count = upper_seq.count("G") + upper_seq.count("C")
    return round(gc_count / effective * 100, 2)


def assign_gc_label(gc_pct: Optional[float]) -> str:
    """
    Return the reference range label corresponding to GC%.

    Args:
        gc_pct: GC content (0.0-100.0) or None.

    Returns:
        Range label string. "N/A" if None.
    """
    if gc_pct is None:
        return "N/A"
    for low, high, label in GC_LABEL_RANGES:
        if low <= gc_pct < high:
            return label
    return "N/A"


def compute_gap_gc_content(
    gap_df: pl.DataFrame,
    genome_build: str,
    seqname_col: str = "seqname",
    start_col: str = "start",
    end_col: str = "end",
) -> pl.DataFrame:
    """
    Compute GC content for each region in the gap CDS DataFrame.

    Args:
        gap_df: Gap CDS DataFrame with seqname, start, end columns.
                Coordinates are GTF-based 1-based inclusive.
        genome_build: "grch37" or "grch38".
        seqname_col: Chromosome column name.
        start_col: Start coordinate column name.
        end_col: End coordinate column name.

    Returns:
        DataFrame with gc_pct (Float64) and gc_label (Utf8) columns added.
        Returns DataFrame with both columns filled with null if FASTA not found.
    """
    fasta_path = _resolve_fasta_path(genome_build)

    if fasta_path is None:
        logger.warning(
            "Skipping GC content analysis: no reference sequence for %s.", genome_build.upper()
        )
        return gap_df.with_columns([
            pl.lit(None, dtype=pl.Float64).alias("gc_pct"),
            pl.lit("N/A", dtype=pl.Utf8).alias("gc_label"),
        ])

    ref = Fasta(str(fasta_path))
    fasta_has_chr = _detect_fasta_chr_prefix(ref)
    available_chroms = set(ref.keys())

    gc_values: list[Optional[float]] = []

    for row in gap_df.iter_rows(named=True):
        chrom = _normalize_chrom_for_fasta(str(row[seqname_col]), fasta_has_chr)
        start = int(row[start_col])
        end = int(row[end_col])

        if chrom not in available_chroms:
            gc_values.append(None)
            continue

        try:
            seq = ref.get_seq(chrom, start, end).seq
            gc_values.append(_compute_gc_for_sequence(seq))
        except (KeyError, ValueError, IndexError, OSError) as exc:
            logger.debug(
                "Sequence extraction failed: %s:%d-%d — %s", chrom, start, end, exc
            )
            gc_values.append(None)

    gc_labels = [assign_gc_label(v) for v in gc_values]

    return gap_df.with_columns([
        pl.Series("gc_pct", gc_values, dtype=pl.Float64),
        pl.Series("gc_label", gc_labels, dtype=pl.Utf8),
    ])


def extract_gap_cds(
    full_df: pl.DataFrame,
    fraction_col: str = "fraction",
    threshold: float = 1.0,
    gene_col: str = "gene_name",
) -> pl.DataFrame:
    """
    Extract gap CDS (fraction < threshold) from the full CDS DataFrame of MANE Report.

    Genes where ALL features are uncovered (fraction == 0 for every CDS/exon)
    are excluded because they provide no useful gap-cause information — the
    entire gene is simply outside the panel target.

    Args:
        full_df: "full_df" or "representative_cds_df" from build_mane_result().
        fraction_col: Coverage fraction column name.
        threshold: CDS with value below this are considered gaps. Default 1.0.
        gene_col: Gene name column used for per-gene aggregation.

    Returns:
        DataFrame containing only gap CDS from partially-covered genes.
    """
    if gene_col not in full_df.columns or fraction_col not in full_df.columns:
        return full_df.filter(pl.col(fraction_col) < threshold)

    gene_has_any_coverage = (
        full_df
        .group_by(gene_col)
        .agg(pl.col(fraction_col).max().alias("_max_frac"))
        .filter(pl.col("_max_frac") > 0)
        .select(gene_col)
    )

    return (
        full_df
        .filter(pl.col(fraction_col) < threshold)
        .join(gene_has_any_coverage, on=gene_col, how="inner")
    )
