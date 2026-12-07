"""
Export MANE CDS/exon coverage results as BED-detail format.

Provides per-CDS coverage information including gene name, transcript ID,
coverage fraction, and overlapping user BED regions.
"""

from pathlib import Path

import pybedtools
import polars as pl
from pybedtools import BedTool


def enrich_with_user_regions(
    cds_df: pl.DataFrame,
    user_bed_path: str | Path,
) -> pl.DataFrame:
    """
    Find which user BED regions overlap each CDS and annotate them.

    Uses bedtools intersect -loj to find all overlapping user BED intervals
    per CDS region and aggregates them into a comma-separated string.

    Args:
        cds_df: Representative CDS DataFrame with seqname, start, end columns.
        user_bed_path: Path to user BED file.

    Returns:
        DataFrame with added 'user_bed_regions' column.
    """
    user_bed_path = Path(user_bed_path)

    required = {"seqname", "start", "end"}
    if not required.issubset(set(cds_df.columns)) or cds_df.is_empty():
        return cds_df.with_columns(pl.lit("").alias("user_bed_regions"))

    cds_records = cds_df.select(["seqname", "start", "end"]).to_dicts()
    cds_bed_str = "\n".join(
        f"{r['seqname']}\t{r['start'] - 1}\t{r['end']}" for r in cds_records
    )
    cds_bedtool = BedTool(cds_bed_str, from_string=True)

    user_has_chr = _detect_chr(user_bed_path)
    cds_has_chr = str(cds_records[0]["seqname"]).startswith("chr")
    user_bedtool = _normalize_bed(user_bed_path, cds_has_chr, user_has_chr)

    intersected = cds_bedtool.intersect(user_bedtool, loj=True)

    region_map: dict[str, list[str]] = {}
    for feat in intersected:
        fields = str(feat).strip().split("\t")
        cds_key = f"{fields[0]}:{fields[1]}-{fields[2]}"
        if fields[3] != ".":
            user_region = f"{fields[3]}:{fields[4]}-{fields[5]}"
            region_map.setdefault(cds_key, []).append(user_region)

    keys: list[str] = []
    for r in cds_records:
        keys.append(f"{r['seqname']}:{r['start'] - 1}-{r['end']}")

    user_regions_col = [
        ",".join(sorted(set(region_map.get(k, [])))) for k in keys
    ]

    pybedtools.cleanup()

    return cds_df.with_columns(
        pl.Series("user_bed_regions", user_regions_col),
    )


def write_mane_bed(
    cds_df: pl.DataFrame,
    output_path: str | Path,
) -> Path:
    """
    Write MANE CDS coverage results as BED-detail file.

    Output columns:
        CHROM, START, END, NAME (gene|transcript|exon), SCORE (fraction*1000),
        STRAND, gene_name, transcript_id, ncbi_tr, top_tag,
        covered_bp, total_bp, fraction, covered, user_bed_regions

    Args:
        cds_df: CDS DataFrame with coverage and optional user_bed_regions columns.
        output_path: Output BED file path.

    Returns:
        Path to the written BED file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[str] = []
    for rec in cds_df.iter_rows(named=True):
        chrom = rec.get("seqname", ".")
        start = rec.get("start", 1) - 1
        end = rec.get("end", 0)

        gene = rec.get("gene_name", ".")
        tx = rec.get("transcript_id", ".")
        ncbi = rec.get("ncbi_tr", ".")
        if isinstance(ncbi, list):
            ncbi = ",".join(str(x) for x in ncbi)
        top_tag = rec.get("top_tag", ".")

        fraction = rec.get("fraction", 0.0)
        score = int(round(fraction * 1000))
        strand = rec.get("strand", ".")
        covered_bp = rec.get("covered_bp", 0)
        total_bp = rec.get("total_len", end - start)
        covered = rec.get("covered", False)
        user_regions = rec.get("user_bed_regions", "")

        name = f"{gene}|{tx}"

        cols = [
            str(chrom), str(start), str(end), name, str(score), str(strand),
            str(gene), str(tx), str(ncbi), str(top_tag),
            str(covered_bp), str(total_bp), f"{fraction:.4f}",
            str(covered), str(user_regions),
        ]
        rows.append("\t".join(cols))

    header = "#chrom\tstart\tend\tname\tscore\tstrand\tgene_name\ttranscript_id\tncbi_tr\ttop_tag\tcovered_bp\ttotal_bp\tfraction\tcovered\tuser_bed_regions"
    output_path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")

    return output_path


def _detect_chr(bed_path: Path) -> bool:
    """Detect chr prefix in a BED file."""
    import gzip
    open_fn = gzip.open if str(bed_path).endswith(".gz") else open
    with open_fn(bed_path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            return line.startswith("chr")
    return False


def _normalize_bed(
    bed_path: Path, target_has_chr: bool, user_has_chr: bool,
) -> BedTool:
    """Normalize BED chr prefix to match target convention.

    Always reads into memory to avoid passing .gz to bedtools.
    """
    import gzip
    open_fn = gzip.open if str(bed_path).endswith(".gz") else open
    intervals: list[str] = []
    with open_fn(bed_path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            chrom = fields[0]
            if user_has_chr != target_has_chr:
                if target_has_chr and not chrom.startswith("chr"):
                    fields[0] = f"chr{chrom}"
                elif not target_has_chr and chrom.startswith("chr"):
                    fields[0] = chrom[3:]
            intervals.append("\t".join(fields))

    return BedTool("\n".join(intervals), from_string=True)
