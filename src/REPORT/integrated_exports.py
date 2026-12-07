"""Integrated-job downloads: purpose-specific BED files and a Summary Excel.

All interval arithmetic uses BED 0-based half-open coordinates. GTF rows
(1-based, end-inclusive) are converted once on entry; the Excel shows
1-based, end-inclusive coordinates (start + 1, end).

Nothing here changes an analysis value. Gene scope, the primary reference,
the padded ClinVar reference and the ClinVar denominator are read from the
integrated result exactly as computed; the padded reference is rebuilt with
the same function the ClinVar endpoint uses.
"""

from __future__ import annotations

import json
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import polars as pl

from src.REPORT.padded_bed import _chrom_key, _merge, _subtract
from src.REPORT.provenance import sha256_file, validate_padding
from src.REPORT.reference_coverage import PanelUnion

Interval = tuple[int, int]
ByChrom = dict[str, list[Interval]]

SUMMARY_XLSX = "integrated_summary.xlsx"
BED_DIR = "bed_files"
BED_BUNDLE = "integrated_bed_files.zip"
EXPORT_SUMMARY = "integrated_exports_summary.json"
EXCEL_ROW_CAP = 20_000
STRICT_LABEL = "Strict"
BROAD_LABEL = "Broad"


# --------------------------------------------------------------------------
# Interval helpers
# --------------------------------------------------------------------------

def _gtf_interval(row: dict) -> Interval:
    start, end = int(row["start"]) - 1, int(row["end"])
    if start < 0 or end <= start:
        raise ValueError("GTF intervals require 1 <= start <= end")
    return start, end


def _by_chrom(df: pl.DataFrame) -> ByChrom:
    """Merged GTF rows keyed by canonical contig, as 0-based half-open."""
    values: dict[str, list[Interval]] = defaultdict(list)
    for row in df.select("seqname", "start", "end").iter_rows(named=True):
        values[_chrom_key(row["seqname"])].append(_gtf_interval(row))
    return {chrom: _merge(items) for chrom, items in values.items()}


def _union(*sets: ByChrom) -> ByChrom:
    values: dict[str, list[Interval]] = defaultdict(list)
    for item in sets:
        for chrom, intervals in item.items():
            values[chrom].extend(intervals)
    return {chrom: _merge(items) for chrom, items in values.items()}


def _minus(source: ByChrom, mask: ByChrom) -> ByChrom:
    result = {chrom: _subtract(intervals, mask.get(chrom, [])) for chrom, intervals in source.items()}
    return {chrom: items for chrom, items in result.items() if items}


def _total(intervals: ByChrom | Iterable[Interval]) -> int:
    if isinstance(intervals, dict):
        return sum(end - start for items in intervals.values() for start, end in items)
    return sum(end - start for start, end in intervals)


def _chrom_order(chrom: str) -> tuple[int, int, str]:
    if chrom.isdigit():
        return (0, int(chrom), "")
    special = {"x": 1, "y": 2, "mt": 3}
    if chrom in special:
        return (1, special[chrom], "")
    return (2, 0, chrom)


class ChromNamer:
    """Write contigs with the input BED's naming convention where possible."""

    def __init__(self, bed_path: str | Path):
        self.seen: dict[str, str] = {}
        with_chr = without_chr = 0
        import gzip
        path = Path(bed_path)
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt") as handle:
            for line in handle:
                if not line.strip() or line.startswith(("#", "track", "browser")):
                    continue
                name = line.split("\t", 1)[0].strip()
                self.seen.setdefault(_chrom_key(name), name)
                if name.lower().startswith("chr"):
                    with_chr += 1
                else:
                    without_chr += 1
        self.prefix = with_chr >= without_chr

    def __call__(self, key: str) -> str:
        if key in self.seen:
            return self.seen[key]
        base = {"mt": "M" if self.prefix else "MT", "x": "X", "y": "Y"}.get(key, key)
        return f"chr{base}" if self.prefix else base


# --------------------------------------------------------------------------
# Plus-specific regions (shared calculation)
# --------------------------------------------------------------------------

def plus_specific_regions(primary_df: pl.DataFrame, plus_df: pl.DataFrame) -> pl.DataFrame:
    """Plus Clinical features minus the same gene's primary (MANE Select) features.

    Inputs are the selected-gene primary and additional Plus Clinical feature
    rows from the analysis (GTF coordinates). No further gene threshold is
    applied. Output rows are 0-based half-open fragments, one per Plus
    Clinical transcript fragment (overlapping source rows counted once).
    """
    schema = {"gene_id": pl.String, "gene_name": pl.String, "transcript_id": pl.String,
              "chrom_key": pl.String, "start": pl.Int64, "end": pl.Int64}
    if plus_df.is_empty():
        return pl.DataFrame(schema=schema)
    primary_blocks: dict[tuple[str, str], list[Interval]] = defaultdict(list)
    for row in primary_df.select("gene_id", "seqname", "start", "end").iter_rows(named=True):
        primary_blocks[(str(row["gene_id"]), _chrom_key(row["seqname"]))].append(_gtf_interval(row))
    primary_blocks = {key: _merge(items) for key, items in primary_blocks.items()}

    plus_blocks: dict[tuple[str, str, str, str], list[Interval]] = defaultdict(list)
    for row in plus_df.select("gene_id", "gene_name", "transcript_id", "seqname", "start", "end").iter_rows(named=True):
        key = (str(row["gene_id"]), str(row["gene_name"] or ""), str(row["transcript_id"]),
               _chrom_key(row["seqname"]))
        plus_blocks[key].append(_gtf_interval(row))

    rows = []
    for (gene_id, gene_name, transcript_id, chrom), items in sorted(plus_blocks.items()):
        for start, end in _subtract(_merge(items), primary_blocks.get((gene_id, chrom), [])):
            rows.append({"gene_id": gene_id, "gene_name": gene_name, "transcript_id": transcript_id,
                         "chrom_key": chrom, "start": start, "end": end})
    return pl.DataFrame(rows, schema=schema)


# --------------------------------------------------------------------------
# Per-transcript measurement against the original BED
# --------------------------------------------------------------------------

def _transcript_blocks(df: pl.DataFrame) -> dict[tuple, ByChrom]:
    """Group GTF rows (or 0-based fragments) into merged blocks per transcript."""
    blocks: dict[tuple, dict[str, list[Interval]]] = defaultdict(lambda: defaultdict(list))
    zero_based = "chrom_key" in df.columns
    extra = "selection_class" if "selection_class" in df.columns else None
    wanted = ["gene_id", "gene_name", "transcript_id", "chrom_key" if zero_based else "seqname",
              "start", "end"] + ([extra] if extra else [])
    df = df.select([c for c in wanted if c in df.columns])
    for row in df.iter_rows(named=True):
        key = (str(row["gene_id"]), str(row.get("gene_name") or ""), str(row["transcript_id"]),
               str(row[extra]) if extra else "")
        if zero_based:
            blocks[key][row["chrom_key"]].append((int(row["start"]), int(row["end"])))
        else:
            blocks[key][_chrom_key(row["seqname"])].append(_gtf_interval(row))
    return {key: {chrom: _merge(items) for chrom, items in value.items()} for key, value in blocks.items()}


def measure_transcripts(df: pl.DataFrame, raw: PanelUnion) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return (per-transcript summary, missing fragments) against the raw BED."""
    summary, fragments = [], []
    for (gene_id, gene_name, transcript_id, selection_class), blocks in _transcript_blocks(df).items():
        missing = _minus(blocks, raw.intervals)
        total, missing_bp = _total(blocks), _total(missing)
        summary.append({
            "gene_id": gene_id, "gene_name": gene_name, "transcript_id": transcript_id,
            "selection_class": selection_class, "total_bp": total,
            "included_bp": total - missing_bp, "missing_bp": missing_bp,
            "missing_intervals": sum(len(v) for v in missing.values()),
            "complete": missing_bp == 0,
        })
        for chrom, items in missing.items():
            for start, end in items:
                fragments.append({"gene_id": gene_id, "gene_name": gene_name,
                                  "transcript_id": transcript_id, "chrom_key": chrom,
                                  "start": start, "end": end})
    summary_schema = {"gene_id": pl.String, "gene_name": pl.String, "transcript_id": pl.String,
                      "selection_class": pl.String, "total_bp": pl.Int64, "included_bp": pl.Int64,
                      "missing_bp": pl.Int64, "missing_intervals": pl.Int64, "complete": pl.Boolean}
    fragment_schema = {"gene_id": pl.String, "gene_name": pl.String, "transcript_id": pl.String,
                       "chrom_key": pl.String, "start": pl.Int64, "end": pl.Int64}
    summary_df = pl.DataFrame(summary, schema=summary_schema).sort("gene_name", "transcript_id")
    fragment_df = pl.DataFrame(fragments, schema=fragment_schema)
    if not fragment_df.is_empty():
        fragment_df = _sort_fragments(fragment_df)
    return summary_df, fragment_df


def _sort_fragments(df: pl.DataFrame) -> pl.DataFrame:
    order = {key: index for index, key in enumerate(sorted(set(df["chrom_key"].to_list()), key=_chrom_order))}
    return (df.with_columns(pl.col("chrom_key").replace_strict(order, return_dtype=pl.Int64).alias("_o"))
            .sort("_o", "start", "end", "gene_name", "transcript_id").drop("_o"))


def completeness_row(label: str, summary: pl.DataFrame) -> dict[str, Any]:
    evaluated = summary.height
    complete = int(summary["complete"].sum()) if evaluated else 0
    total = int(summary["total_bp"].sum()) if evaluated else 0
    included = int(summary["included_bp"].sum()) if evaluated else 0
    return {
        "Region": label,
        "Transcripts evaluated, n": evaluated,
        "Complete, n": complete,
        "Complete, %": round(complete / evaluated * 100, 2) if evaluated else None,
        "Total bases, bp": total,
        "Included bases, bp": included,
        "Missing bases, bp": total - included,
        "Included bases, %": round(included / total * 100, 2) if total else None,
    }


# --------------------------------------------------------------------------
# ClinVar inclusion
# --------------------------------------------------------------------------

def clinvar_inclusion(clinvar_df: pl.DataFrame, strict_statuses: Iterable[str]) -> list[dict[str, Any]]:
    """Original / reference / combined inclusion on one eligible denominator."""
    strict_statuses = list(strict_statuses)
    rows = []
    for label, frame in [
        (BROAD_LABEL, clinvar_df),
        (STRICT_LABEL, clinvar_df.filter(pl.col("CLNREVSTAT").is_in(strict_statuses))
         if "CLNREVSTAT" in clinvar_df.columns else clinvar_df.clear()),
    ]:
        total = frame.height

        def count(column: str) -> int:
            return int(frame[column].sum()) if total and column in frame.columns else 0

        def pct(value: int) -> float | None:
            return round(value / total * 100, 2) if total else None

        raw, ref, combined = count("raw_included"), count("normalized_included"), count("covered")
        rows.append({
            "Variant set": label,
            "Eligible variants, n": total,
            "Original BED included, n": raw, "Original BED included, %": pct(raw),
            "Reference regions included, n": ref, "Reference regions included, %": pct(ref),
            "Combined regions included, n": combined, "Combined regions included, %": pct(combined),
            "Difference (combined - original), pp": (
                round(pct(combined) - pct(raw), 2) if total else None),
        })
    return rows


def _clinvar_by_gene(clinvar_df: pl.DataFrame) -> pl.DataFrame:
    if clinvar_df.is_empty() or "GENE" not in clinvar_df.columns:
        return pl.DataFrame(schema={"gene_name": pl.String, "cv_eligible": pl.Int64,
                                    "cv_original": pl.Int64, "cv_combined": pl.Int64})
    from src.REPORT.clinvar_filter import expand_variant_genes

    # Same gene expansion as the integrated report's per-gene ClinVar counts.
    return expand_variant_genes(clinvar_df, "GENE").group_by("GENE").agg(
        pl.len().cast(pl.Int64).alias("cv_eligible"),
        pl.col("raw_included").sum().cast(pl.Int64).alias("cv_original"),
        pl.col("covered").sum().cast(pl.Int64).alias("cv_combined"),
    ).rename({"GENE": "gene_name"}).with_columns(pl.col("gene_name").cast(pl.String))


# --------------------------------------------------------------------------
# BED writing
# --------------------------------------------------------------------------

def _write_bed(path: Path, rows: Iterable[tuple[str, int, int, str | None]]) -> dict[str, Any]:
    """Write rows; ``bp`` sums rows, ``unique_bp`` counts overlapping rows once."""
    count = bp = 0
    seen: dict[str, list[Interval]] = defaultdict(list)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for chrom, start, end, name in rows:
            handle.write(f"{chrom}\t{start}\t{end}" + (f"\t{name}" if name else "") + "\n")
            count += 1
            bp += end - start
            seen[chrom].append((start, end))
    return {"intervals": count, "bp": bp, "unique_bp": _total({c: _merge(v) for c, v in seen.items()})}


def _merged_rows(intervals: ByChrom, namer: ChromNamer):
    for chrom in sorted(intervals, key=_chrom_order):
        for start, end in intervals[chrom]:
            yield namer(chrom), start, end, None


def _fragment_rows(fragments: pl.DataFrame, namer: ChromNamer):
    for row in fragments.iter_rows(named=True):
        yield namer(row["chrom_key"]), row["start"], row["end"], f"{row['gene_name']}|{row['transcript_id']}"


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def build_integrated_exports(
    *,
    mane_result: dict,
    clinvar_df: pl.DataFrame,
    metadata: dict,
    bed_path: str | Path,
    out_dir: str | Path,
    feature: str,
    padding: int,
    fai_path: str | Path | None,
    strict_statuses: Iterable[str],
    clinvar_source: str | None = None,
) -> dict[str, Path]:
    """Write BED files, the BED bundle and the Summary Excel for one job."""
    from src.REPORT.panel_analysis import (
        evaluation_reference, padded_reference_intervals, read_raw_union,
    )

    out_dir = Path(out_dir)
    bed_path = Path(bed_path)
    padding = validate_padding(padding)
    label = "CDS" if feature == "CDS" else "exon"
    suffix = label.lower()

    raw = read_raw_union(bed_path)
    namer = ChromNamer(bed_path)

    primary_df = mane_result["selected_reference_df"]
    plus_df = mane_result.get("plus_reference_df", primary_df.clear())
    evaluation_df = evaluation_reference(mane_result)
    reference = padded_reference_intervals(evaluation_df, padding, fai_path if padding else None)
    combined = _union(raw.intervals, reference)
    missing_flank = _minus(_minus(reference, _by_chrom(evaluation_df)), raw.intervals)

    primary_summary, primary_missing = measure_transcripts(primary_df, raw)
    select_summary, _ = measure_transcripts(mane_result["select_cds_df"], raw)
    plus_summary, _ = measure_transcripts(plus_df, raw)
    specific = plus_specific_regions(primary_df, plus_df)
    specific_summary, specific_missing = measure_transcripts(specific, raw)

    bed_dir = out_dir / BED_DIR
    bed_dir.mkdir(parents=True, exist_ok=True)
    missing_name = f"missing_{suffix}.bed"
    plus_name = "missing_plus_specific.bed" if label == "CDS" else "missing_plus_specific_exon.bed"
    definitions = [
        ("reference.bed", f"Selected genes' primary and Plus Clinical {label} ± {padding} bp",
         lambda p: _write_bed(p, _merged_rows(reference, namer))),
        ("combined.bed", "Analysis regions: original BED ∪ reference.bed",
         lambda p: _write_bed(p, _merged_rows(combined, namer))),
        (missing_name, f"Selected primary {label} (no padding) not in original BED; name = gene|transcript",
         lambda p: _write_bed(p, _fragment_rows(primary_missing, namer))),
        ("missing_flank.bed", f"reference.bed flanks outside the reference {label}, not in original BED",
         lambda p: _write_bed(p, _merged_rows(missing_flank, namer))),
        (plus_name, f"Plus-specific {label} (no padding) not in original BED; name = gene|transcript",
         lambda p: _write_bed(p, _fragment_rows(specific_missing, namer))),
    ]
    bed_records = []
    for name, definition, writer in definitions:
        path = bed_dir / name
        stats = writer(path)
        bed_records.append({"File": name, "Definition": definition,
                            "Intervals, n": stats["intervals"], "Total length, bp": stats["bp"],
                            "Unique length, bp": stats["unique_bp"],
                            "SHA-256": sha256_file(path)})

    readme = bed_dir / "README.txt"
    readme.write_text(_bed_readme(bed_records, metadata, bed_path, padding), encoding="utf-8")
    bundle = out_dir / BED_BUNDLE
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(bed_dir.iterdir()):
            archive.write(path, f"{BED_DIR}/{path.name}")

    specific_row = completeness_row(f"Plus-specific {label}", specific_summary)
    (out_dir / EXPORT_SUMMARY).write_text(json.dumps({
        "feature": label,
        "plus_specific_complete": specific_row["Complete, n"],
        "plus_specific_evaluated": specific_row["Transcripts evaluated, n"],
        "plus_specific_missing_bp": specific_row["Missing bases, bp"],
        "primary_missing_bp": int(primary_summary["missing_bp"].sum()) if primary_summary.height else 0,
        "excel": SUMMARY_XLSX,
        "bed_bundle": BED_BUNDLE,
    }, indent=2) + "\n", encoding="utf-8")

    xlsx = out_dir / SUMMARY_XLSX
    write_summary_excel(
        xlsx,
        metadata=metadata,
        bed_path=bed_path,
        label=label,
        padding=padding,
        raw=raw,
        namer=namer,
        probe_detection=mane_result.get("probe_detection") or {},
        completeness=[
            completeness_row(f"MANE Select {label}", select_summary),
            completeness_row(f"MANE Plus Clinical {label}", plus_summary),
            specific_row,
        ],
        primary_summary=primary_summary,
        primary_missing=primary_missing,
        specific_summary=specific_summary,
        specific_missing=specific_missing,
        plus_select_map=_primary_transcripts(primary_df),
        clinvar_df=clinvar_df,
        clinvar_rows=clinvar_inclusion(clinvar_df, strict_statuses),
        bed_records=bed_records,
        flank_missing_bp=_total(missing_flank),
        reference_versions=_reference_versions(mane_result.get("metadata") or {}, clinvar_source),
    )
    return {"excel": xlsx, "bed_dir": bed_dir, "bed_bundle": bundle}


REFERENCE_KEYS = (
    "annotation_source", "annotation_release", "gtf_filename", "mane_definition_source",
    "cds_reference_version", "cds_definition", "metric_definition_version",
)


def _reference_versions(mane_metadata: dict, clinvar_source: str | None) -> list[tuple[str, Any]]:
    """Reference identities already recorded by the MANE step, plus the ClinVar file."""
    rows = [(f"reference.{key}", mane_metadata[key]) for key in REFERENCE_KEYS if key in mane_metadata]
    if clinvar_source:
        rows.append(("reference.clinvar_vcf", clinvar_source))
    return rows


def _primary_transcripts(primary_df: pl.DataFrame) -> dict[str, str]:
    if primary_df.is_empty():
        return {}
    pairs = primary_df.select("gene_id", "transcript_id").unique().sort("transcript_id")
    result: dict[str, list[str]] = defaultdict(list)
    for gene_id, transcript_id in pairs.iter_rows():
        result[str(gene_id)].append(str(transcript_id))
    return {gene: "; ".join(values) for gene, values in result.items()}


def _bed_readme(records, metadata, bed_path, padding) -> str:
    lines = [
        "clin-bed integrated BED files",
        f"Input BED: {bed_path.name}",
        f"Input SHA-256: {metadata.get('original_input_sha256', '')}",
        f"Genome build: {str(metadata.get('genome_build', '')).upper()}",
        f"Reference padding: {padding} bp",
        "Coordinates: BED, 0-based half-open. Contig names follow the input BED.",
        "",
    ]
    for record in records:
        lines.append(f"{record['File']}\t{record['Definition']}\t{record['Intervals, n']} intervals"
                     f"\t{record['Total length, bp']} bp (unique {record['Unique length, bp']} bp)")
    lines += ["", "Named missing files keep one row per transcript; rows of overlapping genes",
              "can overlap, so 'unique' counts each base once."]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Excel
# --------------------------------------------------------------------------

def _flatten(prefix: str, value: Any, out: list[tuple[str, Any]]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _flatten(f"{prefix}.{key}" if prefix else str(key), item, out)
    elif isinstance(value, (list, tuple)):
        out.append((prefix, json.dumps(value, ensure_ascii=False)))
    else:
        out.append((prefix, value))


def _cell_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)


class _Book:
    """Small write-only workbook wrapper; text values are stored as text."""

    def __init__(self):
        import openpyxl
        from openpyxl.cell import WriteOnlyCell
        from openpyxl.styles import Font

        self._cell = WriteOnlyCell
        self._bold = Font(bold=True)
        self.book = openpyxl.Workbook(write_only=True)
        self.counts: dict[str, int] = {}

    def _row(self, sheet, values, bold=False):
        cells = []
        for value in values:
            cell = self._cell(sheet, value=_cell_value(value))
            if isinstance(value, str):
                cell.data_type = "s"  # never interpret text as a formula
            if bold:
                cell.font = self._bold
            cells.append(cell)
        sheet.append(cells)

    def sheet(self, name: str, notes: list[str], rows: list[dict[str, Any]],
              columns: list[str] | None = None, widths: dict[str, int] | None = None) -> None:
        sheet = self.book.create_sheet(name)
        columns = columns or (list(rows[0].keys()) if rows else [])
        from openpyxl.utils import get_column_letter
        for index, column in enumerate(columns, 1):
            sheet.column_dimensions[get_column_letter(index)].width = (widths or {}).get(
                column, max(12, min(48, len(column) + 2)))
        sheet.freeze_panes = f"A{len(notes) + 2}"
        for note in notes:
            self._row(sheet, [note])
        self._row(sheet, columns, bold=True)
        for row in rows:
            self._row(sheet, [row.get(column) for column in columns])
        self.counts[name] = len(rows)

    def save(self, path: Path) -> None:
        self.book.save(path)


def _fragment_records(fragments: pl.DataFrame, namer: ChromNamer) -> list[dict[str, Any]]:
    return [{
        "Gene": row["gene_name"], "Transcript": row["transcript_id"],
        "Chromosome": namer(row["chrom_key"]),
        "Start (1-based)": row["start"] + 1, "End (inclusive)": row["end"],
        "Length, bp": row["end"] - row["start"],
    } for row in fragments.iter_rows(named=True)]


def write_summary_excel(
    path: Path,
    *,
    metadata: dict,
    bed_path: Path,
    label: str,
    padding: int,
    raw: PanelUnion,
    namer: ChromNamer,
    probe_detection: dict,
    completeness: list[dict[str, Any]],
    primary_summary: pl.DataFrame,
    primary_missing: pl.DataFrame,
    specific_summary: pl.DataFrame,
    specific_missing: pl.DataFrame,
    plus_select_map: dict[str, str],
    clinvar_df: pl.DataFrame,
    clinvar_rows: list[dict[str, Any]],
    bed_records: list[dict[str, Any]],
    flank_missing_bp: int,
    reference_versions: list[tuple[str, Any]] | None = None,
) -> Path:
    book = _Book()
    build = str(metadata.get("genome_build", "")).upper()
    coord_note = (f"Coordinates: {build}, 1-based, end-inclusive (BED start + 1). "
                  "BED files use 0-based half-open coordinates.")
    limited: list[tuple[str, int, int, str]] = []

    # --- Missing by gene / transcript (primary reference) ---
    clinvar_gene = {row["gene_name"]: row for row in _clinvar_by_gene(clinvar_df).iter_rows(named=True)}
    missing_columns = [
        "Gene", "Gene ID", "Transcript", "Transcript class", f"{label} length, bp", "Included, bp",
        "Missing, bp", "Missing intervals, n", "ClinVar Broad eligible, n",
        "ClinVar original BED included, n", "ClinVar combined included, n",
    ]
    specific_columns = [
        "Gene", "Gene ID", "MANE Select transcript", "Plus Clinical transcript",
        f"Plus-specific {label}, bp", "Included, bp", "Missing, bp", "Missing intervals, n", "Complete",
    ]
    missing_rows = []
    for row in primary_summary.filter(pl.col("missing_bp") > 0).iter_rows(named=True):
        cv = clinvar_gene.get(row["gene_name"], {})
        missing_rows.append({
            "Gene": row["gene_name"], "Gene ID": row["gene_id"], "Transcript": row["transcript_id"],
            "Transcript class": row["selection_class"],
            f"{label} length, bp": row["total_bp"], "Included, bp": row["included_bp"],
            "Missing, bp": row["missing_bp"], "Missing intervals, n": row["missing_intervals"],
            "ClinVar Broad eligible, n": cv.get("cv_eligible", 0),
            "ClinVar original BED included, n": cv.get("cv_original", 0),
            "ClinVar combined included, n": cv.get("cv_combined", 0),
        })

    # --- Plus-specific per transcript ---
    specific_rows = [{
        "Gene": row["gene_name"], "Gene ID": row["gene_id"],
        "MANE Select transcript": plus_select_map.get(row["gene_id"], ""),
        "Plus Clinical transcript": row["transcript_id"],
        f"Plus-specific {label}, bp": row["total_bp"], "Included, bp": row["included_bp"],
        "Missing, bp": row["missing_bp"], "Missing intervals, n": row["missing_intervals"],
        "Complete": "Yes" if row["complete"] else "No",
    } for row in specific_summary.sort("missing_bp", "gene_name", descending=[True, False]).iter_rows(named=True)]

    specific_interval_rows = _fragment_records(specific_missing, namer)
    if len(specific_interval_rows) > EXCEL_ROW_CAP:
        limited.append(("Plus missing intervals", len(specific_interval_rows), 0, bed_records[4]["File"]))
        specific_interval_rows = []

    primary_interval_rows: list[dict[str, Any]] = []
    if primary_missing.height <= EXCEL_ROW_CAP:
        primary_interval_rows = _fragment_records(primary_missing, namer)
    else:
        limited.append(("Missing intervals", primary_missing.height, 0, bed_records[2]["File"]))

    # --- ClinVar variants outside the combined regions ---
    not_included = clinvar_df.filter(~pl.col("covered")) if "covered" in clinvar_df.columns else clinvar_df.clear()
    cv_columns = [c for c in ["CHROM", "POS", "REF", "ALT", "VARIATION_ID", "GENE", "CLNSIG", "CLNREVSTAT"]
                  if c in not_included.columns]
    cv_rows = [
        {key: row[key] for key in cv_columns}
        for row in not_included.select(cv_columns).head(EXCEL_ROW_CAP).iter_rows(named=True)
    ]
    if not_included.height > EXCEL_ROW_CAP:
        limited.append(("ClinVar not included", not_included.height, EXCEL_ROW_CAP, "clinvar_variant_flags.tsv"))

    # --- Summary ---
    select_row, plus_row, specific_row = completeness
    broad = clinvar_rows[0]
    strict = clinvar_rows[1]
    summary_rows = [
        {"Item": "Input BED", "Value": bed_path.name},
        {"Item": "Genome build", "Value": build},
        {"Item": "Feature", "Value": label},
        {"Item": "Gene selection threshold", "Value": metadata.get("gene_selection_threshold")},
        {"Item": "ClinVar reference padding, bp", "Value": padding},
        {"Item": "Selected genes (MANE Select or fallback transcript), n",
         "Value": primary_summary.select("gene_id").n_unique() if primary_summary.height else 0},
        {"Item": f"MANE Select {label} complete / evaluated",
         "Value": f"{select_row['Complete, n']} / {select_row['Transcripts evaluated, n']}"},
        {"Item": f"MANE Select {label} included bases, %", "Value": select_row["Included bases, %"]},
        {"Item": f"MANE Plus Clinical {label} complete / evaluated",
         "Value": f"{plus_row['Complete, n']} / {plus_row['Transcripts evaluated, n']}"},
        {"Item": f"Plus-specific {label} complete / evaluated",
         "Value": f"{specific_row['Complete, n']} / {specific_row['Transcripts evaluated, n']}"},
        {"Item": f"Plus-specific {label} missing, bp (per-transcript sum)",
         "Value": specific_row["Missing bases, bp"]},
        {"Item": f"Plus-specific {label} missing, bp (unique)", "Value": bed_records[4]["Unique length, bp"]},
        {"Item": f"Primary {label} missing, bp (per-transcript sum)",
         "Value": int(primary_summary["missing_bp"].sum()) if primary_summary.height else 0},
        {"Item": f"Primary {label} missing, bp (unique)", "Value": bed_records[2]["Unique length, bp"]},
        {"Item": "Flank missing (reference padding), bp", "Value": flank_missing_bp},
        {"Item": "ClinVar Broad: original / combined, %",
         "Value": f"{broad['Original BED included, %']} / {broad['Combined regions included, %']}"},
        {"Item": "ClinVar Strict: original / combined, %",
         "Value": f"{strict['Original BED included, %']} / {strict['Combined regions included, %']}"},
    ]

    # --- BED information ---
    bed_info = [
        {"Item": "File name", "Value": bed_path.name},
        {"Item": "SHA-256", "Value": metadata.get("original_input_sha256") or sha256_file(bed_path)},
        {"Item": "Intervals (merged), n", "Value": sum(len(v) for v in raw.intervals.values())},
        {"Item": "Merged length, bp", "Value": _total(raw.intervals)},
        {"Item": "Contig naming", "Value": "chr-prefixed" if namer.prefix else "no chr prefix"},
        {"Item": "Probe-pattern check (intra-exon gap)", "Value": probe_detection.get("level", "")},
        {"Item": "Intra-exon gap, %", "Value": probe_detection.get("gap_pct")},
    ]

    conditions: list[tuple[str, Any]] = list(reference_versions or [])
    _flatten("", metadata, conditions)
    condition_rows = [{"Parameter": key, "Value": value} for key, value in conditions]

    plans = [
        ("Summary", "Key results", [coord_note], summary_rows, None),
        ("BED", "Input BED information", [], bed_info, ["Item", "Value"]),
        ("BED files", "Generated BED files", ["0-based half-open BED coordinates; contig names follow the input BED."],
         bed_records, None),
        ("Completeness", f"Select, Plus Clinical and Plus-specific {label} completeness",
         [f"Complete = every base of the transcript {label} is in the original, unpadded BED.",
          f"Plus-specific {label} = Plus Clinical {label} not shared with the same gene's Select {label}; "
          "selected-gene scope only."], completeness, None),
        ("Missing by gene", f"Transcripts with missing primary {label}",
         [f"Selected primary transcripts only; {primary_summary.height} evaluated, "
          f"{len(missing_rows)} with missing bases. Full coordinates: {bed_records[2]['File']}."],
         missing_rows, missing_columns),
        ("Missing intervals", f"Missing primary {label} intervals",
         [coord_note, f"Total {primary_missing.height} intervals; {len(primary_interval_rows)} listed here."
          + ("" if primary_interval_rows or primary_missing.is_empty()
             else f" Use {bed_records[2]['File']} for all coordinates.")],
         primary_interval_rows,
         ["Gene", "Transcript", "Chromosome", "Start (1-based)", "End (inclusive)", "Length, bp"]),
        ("Plus-specific", f"Plus-specific {label} by transcript",
         [f"{specific_summary.height} Plus Clinical transcripts with Plus-specific {label}."],
         specific_rows, specific_columns),
        ("Plus missing intervals", f"Missing Plus-specific {label} intervals",
         [coord_note, f"Total {specific_missing.height} intervals; {len(specific_interval_rows)} listed here."],
         specific_interval_rows,
         ["Gene", "Transcript", "Chromosome", "Start (1-based)", "End (inclusive)", "Length, bp"]),
        ("ClinVar", "ClinVar Broad / Strict inclusion",
         ["Same eligible denominator for all regions. Reference = selected genes' primary and "
          f"Plus Clinical {label} ± {padding} bp; combined = original BED OR reference."],
         clinvar_rows, None),
        ("ClinVar not included", "Eligible ClinVar variants outside the combined regions",
         [f"POS is the 1-based VCF position. Total {not_included.height}; {len(cv_rows)} listed here (first rows in file order); full list in clinvar_variant_flags.tsv."],
         cv_rows, cv_columns),
        ("Conditions", "Analysis conditions, reference versions and checksums",
         ["Reference versions from the MANE step metadata and configured ClinVar file; "
          "other rows from integrated_coverage_metadata.json."], condition_rows, ["Parameter", "Value"]),
    ]

    contents = []
    for name, description, _, rows, _ in plans:
        contents.append({"Sheet": name, "Content": description, "Rows, n": len(rows)})
    book.sheet("Contents",
               [f"clin-bed integrated summary — {bed_path.name}",
                f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}", coord_note]
               + [f"{name}: {total} rows in total, {listed} in this workbook; full list in {source}."
                  for name, total, listed, source in limited],
               contents)
    for name, _, notes, rows, columns in plans:
        book.sheet(name, notes, rows, columns,
                   {"Value": 40, "Item": 40, "Parameter": 50, "Definition": 70, "SHA-256": 66})
    book.save(path)
    return path
