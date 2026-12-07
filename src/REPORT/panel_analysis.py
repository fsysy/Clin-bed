"""Shared gene-scope, raw feature coverage, and ClinVar reference endpoints."""

from collections import defaultdict
import gzip
from pathlib import Path

import polars as pl
from pybedtools import BedTool

from src.REPORT.padded_bed import _chrom_key, read_fai_lengths, _merge
from src.REPORT.reference_coverage import PanelUnion, select_gene_scope, measure_raw_features

ANALYSIS_FLOW_VERSION = "gene-scope-raw-feature-clinvar-reference-v2"
PLUS_CLINICAL_CLASS = "MANE_Plus_Clinical"

# One wording for the policy recorded in every report's metadata.
REFERENCE_POLICY = {
    "gene_scope_policy": "raw BED overlap of the primary transcript feature union >= threshold",
    "bed_coverage_policy": "raw BED intersect unpadded transcript feature / feature",
    "evaluation_reference": "selected genes: primary transcript + additional MANE Plus Clinical transcripts",
    "clinvar_policy": "selected-gene eligible records; raw BED OR evaluation reference +/- padding",
}


def read_raw_union(path):
    path = Path(path)
    opener = gzip.open if str(path).endswith('.gz') else open
    values = defaultdict(list)
    with opener(path, 'rt') as f:
        for number, line in enumerate(f, 1):
            if not line.strip() or line.startswith(('#', 'track', 'browser')):
                continue
            fields = line.rstrip().split('\t')
            if len(fields) < 3:
                raise ValueError(f"Invalid BED row {number}: expected at least three columns")
            values[fields[0]].append((int(fields[1]), int(fields[2])))
    return PanelUnion(values)


def analyze_reference(gtf, bed_path, threshold):
    """Resolve gene scope from the primary reference, then measure raw features.

    is_selected is the annotation-priority nomination, not BED coverage. Tied
    candidates remain unresolved and cannot silently define a denominator.
    Gene scope uses the primary transcript only. Additional MANE Plus Clinical
    transcripts of the selected genes are returned separately: they join the
    evaluation reference but never the scope or the primary denominator.
    """
    raw = read_raw_union(bed_path)
    reference = gtf.df
    primary = reference.filter(pl.col('is_selected').fill_null(False))
    scope = select_gene_scope(primary, raw, threshold)
    features = measure_raw_features(reference, raw).join(
        scope.drop('transcript_id'), on='gene_id', how='left',
    ).with_columns(pl.col('gene_selected').fill_null(False))
    selected_genes = scope.filter(pl.col('gene_selected')).select('gene_id')
    selected = primary.join(selected_genes, on='gene_id', how='semi')
    plus = _additional_plus_clinical(reference).join(selected_genes, on='gene_id', how='semi')
    return features, scope, selected, plus


def _additional_plus_clinical(reference):
    """Plus Clinical rows that are not a gene's primary transcript.

    A Plus Clinical transcript nominated as primary (no Select) is already in
    the primary reference, so the two sets never share a transcript.
    """
    if 'selection_class' not in reference.columns:
        return reference.clear()
    return reference.filter(
        (pl.col('selection_class') == PLUS_CLINICAL_CLASS)
        & ~pl.col('is_selected').fill_null(False)
    )


def evaluation_reference(result):
    """Selected primary features plus the same genes' additional Plus Clinical features.

    This single reference defines the ClinVar reference regions, the
    reference/combined BED files and gene-level MANE statistics.
    """
    plus = result.get('plus_reference_df')
    primary = result['selected_reference_df']
    if plus is None or plus.is_empty():
        return primary
    return pl.concat([primary, plus], how='diagonal_relaxed')


def padded_reference_intervals(reference, padding, fai_path=None):
    """Reference feature boundaries +/- padding (pass ``evaluation_reference``).

    Raw BED is not extended and BED coverage remains raw/unpadded. Absent
    transcript features are still reference intervals for ClinVar assessment.
    """
    padding = int(padding)
    if padding < 0:
        raise ValueError('padding must be non-negative')
    lengths = read_fai_lengths(fai_path) if padding else {}
    by_chrom = defaultdict(list)
    for row in reference.iter_rows(named=True):
        chrom = _chrom_key(row['seqname'])
        start, end = int(row['start'])-1, int(row['end'])
        if padding:
            if chrom not in lengths:
                raise ValueError(f"Reference contig {row['seqname']} absent from FASTA index")
            if start < 0 or end > lengths[chrom][1]:
                raise ValueError('Reference feature lies outside configured contig')
            end = min(lengths[chrom][1], end+padding)
        start = max(0, start-padding)
        by_chrom[chrom].append((start, end))
    return {chrom: _merge(values) for chrom, values in by_chrom.items()}


def reference_bedtool(intervals):
    # Canonical aliases match ClinVar CHROM after the standard prefix handling.
    lines = []
    for chrom, values in sorted(intervals.items()):
        name = 'chrM' if chrom == 'mt' else 'chr'+(chrom.upper() if chrom in {'x','y'} else chrom)
        lines.extend(f'{name}\t{a}\t{b}' for a,b in values)
    return BedTool('\n'.join(lines), from_string=True)


def export_panel_evidence(result, output_dir, clinvar=None):
    """Export scope, primary raw coverage and original-record endpoint flags."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result['gene_scope_df'].write_csv(output_dir/'gene_scope.tsv', separator='\t')
    result['full_df'].select([c for c in [
        'gene_id', 'gene_name', 'transcript_id', 'selection_class', 'is_selected',
        'seqname', 'start', 'end', 'covered_bp', 'total_len', 'fraction',
        'covered', 'feature_status', 'gene_selected',
    ] if c in result['full_df'].columns]).write_csv(output_dir/'raw_feature_coverage.tsv', separator='\t')
    if clinvar is not None:
        clinvar.write_parquet(output_dir/'clinvar_variant_flags.parquet')
        clinvar.select([c for c in [
            'CHROM', 'POS', 'REF', 'ALT', 'VARIATION_ID', 'GENEINFO', 'GENE',
            'CLNSIG', 'CLNREVSTAT', 'raw_included', 'normalized_included',
            'covered', 'inclusion_state',
        ] if c in clinvar.columns]).write_csv(output_dir/'clinvar_variant_flags.tsv', separator='\t')
