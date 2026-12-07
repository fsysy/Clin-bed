"""Estimate BED-gap mutational opportunity using Roulette SNV rates.

This module estimates the fraction of coding SNV mutational opportunity that
falls outside a BED-defined target for MANE transcripts. It is intentionally
not a patient-level diagnostic miss probability and not a pathogenicity model.

Version 1 models coding SNVs only:
- stop_gained: a nonsense-SNV proxy for one component of LoF
- missense: all amino-acid-changing coding SNVs

Frameshift indels, canonical splice variants, and disease-mechanism-specific
pathogenicity weights require separate models and are not included here.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import polars as pl
from pyfaidx import Fasta

from src.PROCESS.io.GTF_Loader import SELECTION_CLASS_PLUS, SELECTION_CLASS_SELECT
from src.REPORT.gap_gc import (
    _detect_fasta_chr_prefix,
    _normalize_chrom_for_fasta,
    _resolve_fasta_path,
)
from src.REPORT.mane_coverage import load_mane_gtf
from src.DOWNLOADS.roulette import roulette_filename

DNA = frozenset("ACGT")
COMPLEMENT = str.maketrans("ACGT", "TGCA")
PER_GENERATION_SCALE = 1.015e-7

CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}


def normalize_chromosome(value: str) -> str:
    """Normalize a chromosome name to Roulette's no-``chr`` convention."""
    chrom = str(value).strip()
    if chrom.lower().startswith("chr"):
        chrom = chrom[3:]
    return chrom


def reverse_complement(sequence: str) -> str:
    return sequence.upper().translate(COMPLEMENT)[::-1]


def complement_base(base: str) -> str:
    return base.upper().translate(COMPLEMENT)


@dataclass(frozen=True)
class CodingSNV:
    gene: str
    transcript_id: str
    chromosome: str
    position: int
    genomic_ref: str
    genomic_alt: str
    coding_ref: str
    coding_alt: str
    codon_ref: str
    codon_alt: str
    amino_acid_ref: str
    amino_acid_alt: str
    consequence: str
    strand: str


@dataclass(frozen=True)
class RouletteRate:
    rate: float
    filter_label: str
    field: str


@dataclass
class BedIndex:
    """Small in-memory interval index for 0-based half-open BED intervals."""

    intervals: dict[str, list[tuple[int, int]]]
    starts: dict[str, list[int]]

    @classmethod
    def from_path(cls, bed_path: str | Path) -> "BedIndex":
        import gzip

        raw: dict[str, list[tuple[int, int]]] = {}
        path = Path(bed_path)
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt") as handle:
            for line in handle:
                if not line.strip() or line.startswith("#"):
                    continue
                fields = line.rstrip("\n").split("\t")
                if len(fields) < 3:
                    continue
                chrom = normalize_chromosome(fields[0])
                start = int(fields[1])
                end = int(fields[2])
                if end <= start:
                    continue
                raw.setdefault(chrom, []).append((start, end))

        merged: dict[str, list[tuple[int, int]]] = {}
        starts: dict[str, list[int]] = {}
        for chrom, values in raw.items():
            values.sort()
            out: list[tuple[int, int]] = []
            for start, end in values:
                if out and start <= out[-1][1]:
                    out[-1] = (out[-1][0], max(out[-1][1], end))
                else:
                    out.append((start, end))
            merged[chrom] = out
            starts[chrom] = [start for start, _ in out]
        return cls(merged, starts)

    def contains(self, chromosome: str, position_1based: int) -> bool:
        chrom = normalize_chromosome(chromosome)
        values = self.intervals.get(chrom)
        if not values:
            return False
        pos0 = int(position_1based) - 1
        idx = bisect.bisect_right(self.starts[chrom], pos0) - 1
        return idx >= 0 and values[idx][0] <= pos0 < values[idx][1]


def classify_coding_substitution(
    codon_ref: str,
    offset: int,
    coding_alt: str,
) -> tuple[str, str, str]:
    """Classify one coding-base substitution within a complete codon."""
    codon_ref = codon_ref.upper()
    coding_alt = coding_alt.upper()
    if len(codon_ref) != 3 or set(codon_ref) - DNA or coding_alt not in DNA:
        return "unknown", "?", "?"
    codon_alt = codon_ref[:offset] + coding_alt + codon_ref[offset + 1 :]
    aa_ref = CODON_TABLE[codon_ref]
    aa_alt = CODON_TABLE[codon_alt]
    if aa_ref != "*" and aa_alt == "*":
        consequence = "stop_gained"
    elif aa_ref == "*" and aa_alt != "*":
        consequence = "stop_lost"
    elif aa_ref == aa_alt:
        consequence = "synonymous"
    else:
        consequence = "missense"
    return consequence, aa_ref, aa_alt


def enumerate_coding_snvs(
    gene: str,
    transcript_id: str,
    chromosome: str,
    strand: str,
    coding_sequence: str,
    genomic_positions: list[int],
) -> Iterator[CodingSNV]:
    """Enumerate every possible SNV across a reconstructed coding sequence."""
    sequence = coding_sequence.upper()
    if len(sequence) != len(genomic_positions):
        raise ValueError("coding_sequence and genomic_positions must have equal length")
    if len(sequence) % 3:
        raise ValueError(
            f"CDS length for {gene}/{transcript_id} is not divisible by 3 "
            f"({len(sequence)} bp)"
        )
    if strand not in {"+", "-"}:
        raise ValueError(f"Unsupported strand: {strand!r}")

    for idx, coding_ref in enumerate(sequence):
        if coding_ref not in DNA:
            continue
        codon_start = (idx // 3) * 3
        codon_ref = sequence[codon_start : codon_start + 3]
        if len(codon_ref) != 3 or set(codon_ref) - DNA:
            continue
        codon_offset = idx % 3
        genomic_ref = coding_ref if strand == "+" else complement_base(coding_ref)
        for coding_alt in "ACGT":
            if coding_alt == coding_ref:
                continue
            consequence, aa_ref, aa_alt = classify_coding_substitution(
                codon_ref, codon_offset, coding_alt
            )
            codon_alt = (
                codon_ref[:codon_offset] + coding_alt + codon_ref[codon_offset + 1 :]
            )
            genomic_alt = coding_alt if strand == "+" else complement_base(coding_alt)
            yield CodingSNV(
                gene=gene,
                transcript_id=transcript_id,
                chromosome=normalize_chromosome(chromosome),
                position=genomic_positions[idx],
                genomic_ref=genomic_ref,
                genomic_alt=genomic_alt,
                coding_ref=coding_ref,
                coding_alt=coding_alt,
                codon_ref=codon_ref,
                codon_alt=codon_alt,
                amino_acid_ref=aa_ref,
                amino_acid_alt=aa_alt,
                consequence=consequence,
                strand=strand,
            )


def _select_gene_cds(
    gtf_df: pl.DataFrame,
    gene: str,
    transcript_class: str,
) -> pl.DataFrame:
    subset = gtf_df.filter(
        (pl.col("gene_name") == gene) & (pl.col("selection_class") == transcript_class)
    )
    if subset.is_empty():
        raise ValueError(f"No {transcript_class} CDS found for gene {gene}")
    transcript_ids = subset.get_column("transcript_id").unique().to_list()
    if len(transcript_ids) != 1:
        raise ValueError(
            f"Expected one resolved {transcript_class} transcript for {gene}; "
            f"found {transcript_ids}"
        )
    return subset.sort("start")


def reconstruct_cds(
    cds_df: pl.DataFrame,
    fasta: Fasta,
) -> tuple[str, list[int], str, str, str]:
    """Reconstruct transcript-oriented CDS sequence and genomic position map."""
    if cds_df.is_empty():
        raise ValueError("CDS DataFrame is empty")
    strands = cds_df.get_column("strand").unique().to_list()
    chroms = cds_df.get_column("seqname").unique().to_list()
    transcripts = cds_df.get_column("transcript_id").unique().to_list()
    genes = cds_df.get_column("gene_name").unique().to_list()
    if (
        len(strands) != 1
        or len(chroms) != 1
        or len(transcripts) != 1
        or len(genes) != 1
    ):
        raise ValueError(
            "CDS rows must belong to one gene, transcript, chromosome, and strand"
        )

    strand = str(strands[0])
    chromosome = str(chroms[0])
    transcript_id = str(transcripts[0])
    gene = str(genes[0])

    fasta_has_chr = _detect_fasta_chr_prefix(fasta)
    fasta_chrom = _normalize_chrom_for_fasta(chromosome, fasta_has_chr)
    if fasta_chrom not in set(fasta.keys()):
        raise ValueError(f"Chromosome {chromosome} not found in FASTA")

    rows = list(cds_df.iter_rows(named=True))
    rows.sort(key=lambda row: int(row["start"]), reverse=(strand == "-"))

    sequence_parts: list[str] = []
    positions: list[int] = []
    for row in rows:
        start = int(row["start"])
        end = int(row["end"])
        genomic_seq = fasta.get_seq(fasta_chrom, start, end).seq.upper()
        if strand == "+":
            sequence_parts.append(genomic_seq)
            positions.extend(range(start, end + 1))
        else:
            sequence_parts.append(reverse_complement(genomic_seq))
            positions.extend(range(end, start - 1, -1))

    sequence = "".join(sequence_parts)
    if len(sequence) % 3:
        raise ValueError(
            f"Reconstructed MANE CDS for {gene}/{transcript_id} has length "
            f"{len(sequence)}, which is not divisible by 3; refusing to infer codons."
        )
    return (
        sequence,
        positions,
        normalize_chromosome(chromosome),
        strand,
        transcript_id,
    )


def _write_region_bed(cds_df: pl.DataFrame, output_path: Path) -> None:
    """Write unique CDS intervals as a no-chr, 0-based BED for bcftools -R."""
    rows = (
        cds_df.select(["seqname", "start", "end"])
        .unique()
        .sort(["seqname", "start", "end"])
        .iter_rows()
    )
    with output_path.open("w", encoding="utf-8") as handle:
        for chrom, start, end in rows:
            handle.write(
                f"{normalize_chromosome(str(chrom))}\t"
                f"{int(start) - 1}\t{int(end)}\n"
            )


def query_roulette_rates(
    cds_df: pl.DataFrame,
    roulette_dir: str | Path,
    chromosome: str,
    rate_field: str = "AR",
    bcftools: str = "bcftools",
) -> dict[tuple[str, int, str, str], RouletteRate]:
    """Query a local Roulette VCF over CDS intervals using bcftools."""
    if rate_field not in {"AR", "MR"}:
        raise ValueError("rate_field must be 'AR' or 'MR'")
    executable = shutil.which(bcftools)
    if executable is None:
        raise RuntimeError(
            "bcftools is required for indexed Roulette queries. "
            "Install bcftools and retry."
        )

    roulette_path = Path(roulette_dir) / roulette_filename(chromosome)
    index_path = Path(str(roulette_path) + ".csi")
    if not roulette_path.is_file() or not index_path.is_file():
        raise FileNotFoundError(
            f"Roulette VCF/index missing for chromosome {chromosome}: "
            f"{roulette_path} and {index_path}. Run roulette_download first."
        )

    with tempfile.TemporaryDirectory(prefix="clinbed_roulette_") as tmp:
        region_bed = Path(tmp) / "cds_regions.bed"
        _write_region_bed(cds_df, region_bed)
        fmt = (
            f"%CHROM\\t%POS\\t%REF\\t%ALT\\t%FILTER\\t"
            f"%INFO/{rate_field}\\n"
        )
        cmd = [
            executable,
            "query",
            "-R",
            str(region_bed),
            "-f",
            fmt,
            str(roulette_path),
        ]
        completed = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
        )

    rates: dict[tuple[str, int, str, str], RouletteRate] = {}
    for line in completed.stdout.splitlines():
        fields = line.split("\t")
        if len(fields) != 6:
            continue
        chrom, pos, ref, alt, filter_label, raw_rate = fields
        if "," in alt or raw_rate in {"", "."}:
            continue
        try:
            rate = float(raw_rate)
        except ValueError:
            continue
        if not math.isfinite(rate) or rate < 0:
            continue
        rates[
            (normalize_chromosome(chrom), int(pos), ref.upper(), alt.upper())
        ] = RouletteRate(
            rate=rate,
            filter_label=filter_label,
            field=rate_field,
        )
    return rates


def aggregate_opportunity(
    variants: Iterable[CodingSNV],
    rates: dict[tuple[str, int, str, str], RouletteRate],
    bed_index: BedIndex,
    consequences: Iterable[str] = ("stop_gained", "missense"),
) -> tuple[list[dict], list[dict]]:
    """Return summary rows and auditable variant-level rows."""
    wanted = tuple(consequences)
    buckets: dict[str, dict[str, float | int]] = {
        consequence: {
            "candidate_snv_count": 0,
            "annotated_snv_count": 0,
            "gap_candidate_count": 0,
            "gap_annotated_count": 0,
            "total_rate": 0.0,
            "gap_rate": 0.0,
        }
        for consequence in wanted
    }
    detail: list[dict] = []

    for variant in variants:
        if variant.consequence not in buckets:
            continue
        bucket = buckets[variant.consequence]
        bucket["candidate_snv_count"] += 1
        in_gap = not bed_index.contains(variant.chromosome, variant.position)
        if in_gap:
            bucket["gap_candidate_count"] += 1
        key = (
            variant.chromosome,
            variant.position,
            variant.genomic_ref,
            variant.genomic_alt,
        )
        rate = rates.get(key)
        if rate is not None:
            bucket["annotated_snv_count"] += 1
            bucket["total_rate"] += rate.rate
            if in_gap:
                bucket["gap_annotated_count"] += 1
                bucket["gap_rate"] += rate.rate

        detail.append(
            {
                "gene": variant.gene,
                "transcript_id": variant.transcript_id,
                "chromosome": variant.chromosome,
                "position": variant.position,
                "ref": variant.genomic_ref,
                "alt": variant.genomic_alt,
                "strand": variant.strand,
                "consequence": variant.consequence,
                "codon_ref": variant.codon_ref,
                "codon_alt": variant.codon_alt,
                "aa_ref": variant.amino_acid_ref,
                "aa_alt": variant.amino_acid_alt,
                "in_bed": not in_gap,
                "in_gap": in_gap,
                "roulette_rate": None if rate is None else rate.rate,
                "roulette_filter": None if rate is None else rate.filter_label,
                "roulette_rate_field": None if rate is None else rate.field,
            }
        )

    summary: list[dict] = []
    for consequence in wanted:
        bucket = buckets[consequence]
        total_rate = float(bucket["total_rate"])
        gap_rate = float(bucket["gap_rate"])
        candidate_n = int(bucket["candidate_snv_count"])
        annotated_n = int(bucket["annotated_snv_count"])
        gap_candidate_n = int(bucket["gap_candidate_count"])
        summary.append(
            {
                "consequence": consequence,
                **bucket,
                "annotated_fraction": (
                    annotated_n / candidate_n if candidate_n else None
                ),
                "gap_candidate_fraction": (
                    gap_candidate_n / candidate_n if candidate_n else None
                ),
                "gap_opportunity_fraction": (
                    gap_rate / total_rate if total_rate > 0 else None
                ),
                "total_rate_per_generation": total_rate * PER_GENERATION_SCALE,
                "gap_rate_per_generation": gap_rate * PER_GENERATION_SCALE,
            }
        )
    return summary, detail


def analyze_gene(
    gene: str,
    bed_path: str | Path,
    roulette_dir: str | Path,
    fasta: Fasta,
    gtf_df: pl.DataFrame,
    transcript_class: str = SELECTION_CLASS_SELECT,
    rate_field: str = "AR",
    bcftools: str = "bcftools",
) -> tuple[list[dict], list[dict]]:
    """Analyze one gene and return consequence summaries plus variant details."""
    cds_df = _select_gene_cds(gtf_df, gene, transcript_class)
    sequence, positions, chromosome, strand, transcript_id = reconstruct_cds(
        cds_df, fasta
    )
    if chromosome not in {str(i) for i in range(1, 23)}:
        raise ValueError(
            f"Roulette does not provide X/Y mutation-rate estimates; "
            f"{gene} is on {chromosome}."
        )
    variants = list(
        enumerate_coding_snvs(
            gene,
            transcript_id,
            chromosome,
            strand,
            sequence,
            positions,
        )
    )
    rates = query_roulette_rates(
        cds_df,
        roulette_dir=roulette_dir,
        chromosome=chromosome,
        rate_field=rate_field,
        bcftools=bcftools,
    )
    bed_index = BedIndex.from_path(bed_path)
    summary, detail = aggregate_opportunity(variants, rates, bed_index)
    for row in summary:
        row.update(
            {
                "gene": gene,
                "transcript_id": transcript_id,
                "chromosome": chromosome,
                "strand": strand,
                "transcript_class": transcript_class,
                "rate_field": rate_field,
                "metric": "coding_snv_mutational_opportunity_outside_bed",
            }
        )
    return summary, detail


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate the fraction of MANE coding-SNV mutational opportunity "
            "outside a BED target using Roulette GRCh38 rates."
        )
    )
    parser.add_argument("--bed", type=Path, required=True, help="Target BED file.")
    parser.add_argument(
        "--gene",
        action="append",
        required=True,
        help="Gene symbol; repeat for multiple genes "
        "(e.g. --gene BRCA2 --gene NF1).",
    )
    parser.add_argument(
        "--roulette-dir",
        type=Path,
        default=Path("database/roulette"),
        help="Directory containing chromosome Roulette .vcf.bgz/.csi files.",
    )
    parser.add_argument(
        "--transcript-class",
        choices=[SELECTION_CLASS_SELECT, SELECTION_CLASS_PLUS],
        default=SELECTION_CLASS_SELECT,
        help="GENCODE embedded-MANE transcript class (default: MANE_Select).",
    )
    parser.add_argument(
        "--rate-field",
        choices=["AR", "MR"],
        default="AR",
        help="Roulette INFO field to aggregate: AR adjusted rate or MR raw rate.",
    )
    parser.add_argument(
        "--bcftools",
        default="bcftools",
        help="bcftools executable name/path (default: bcftools).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/mutation_opportunity.tsv"),
        help="Summary TSV output path.",
    )
    parser.add_argument(
        "--detail-output",
        type=Path,
        default=None,
        help="Variant-level audit TSV (default: <output>.variants.tsv).",
    )
    args = parser.parse_args()

    fasta_path = _resolve_fasta_path("grch38")
    if fasta_path is None:
        parser.error(
            "GRCh38 reference FASTA is unavailable. "
            "Run the database download or configure fastaV38."
        )
    fasta = Fasta(str(fasta_path))

    gtf = load_mane_gtf("grch38", "CDS")
    summaries: list[dict] = []
    details: list[dict] = []
    for gene in args.gene:
        gene_summary, gene_detail = analyze_gene(
            gene=gene,
            bed_path=args.bed,
            roulette_dir=args.roulette_dir,
            fasta=fasta,
            gtf_df=gtf.df,
            transcript_class=args.transcript_class,
            rate_field=args.rate_field,
            bcftools=args.bcftools,
        )
        summaries.extend(gene_summary)
        details.extend(gene_detail)

    _write_rows(args.output, summaries)
    detail_path = args.detail_output or args.output.with_suffix(".variants.tsv")
    _write_rows(detail_path, details)

    metadata = {
        "genome_build": "GRCh38",
        "bed": str(args.bed),
        "genes": args.gene,
        "transcript_class": args.transcript_class,
        "roulette_dir": str(args.roulette_dir),
        "roulette_rate_field": args.rate_field,
        "per_generation_scale": PER_GENERATION_SCALE,
        "included_variant_classes": ["stop_gained", "missense"],
        "excluded_from_v1": [
            "frameshift indels",
            "canonical splice variants",
            "in-frame indels",
            "disease-mechanism/pathogenicity weights",
        ],
        "interpretation": (
            "gap_opportunity_fraction is a relative coding-SNV "
            "mutational-opportunity fraction outside the BED target, "
            "not a patient-level diagnostic miss probability."
        ),
    }
    metadata_path = args.output.with_suffix(".metadata.json")
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"[OK] Summary: {args.output}")
    print(f"[OK] Variant audit: {detail_path}")
    print(f"[OK] Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
