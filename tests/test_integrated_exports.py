"""Integrated Summary Excel and purpose-specific BED downloads."""

import asyncio
import hashlib
import zipfile
from datetime import datetime
from pathlib import Path

import httpx
import openpyxl
import polars as pl
import pytest

from src.REPORT.integrated_exports import (
    BED_BUNDLE,
    EXPORT_SUMMARY,
    SUMMARY_XLSX,
    build_integrated_exports,
    plus_specific_regions,
)

STRICT = {"criteria_provided,_multiple_submitters,_no_conflicts"}


def _rows(gene_id, gene_name, transcript_id, selection_class, seqname, blocks):
    return [{"gene_id": gene_id, "gene_name": gene_name, "transcript_id": transcript_id,
             "selection_class": selection_class, "seqname": seqname, "start": s, "end": e}
            for s, e in blocks]


def _mane_result():
    # GTF coordinates (1-based, inclusive).
    select = pl.DataFrame(
        _rows("G1", "MARCH1", "T1", "MANE_Select", "chr1", [(101, 200), (301, 400)])
        + _rows("G2", "=1+1", "T2", "MANE_Select", "chr2", [(1001, 1100)])
    )
    plus = pl.DataFrame(
        _rows("G1", "MARCH1", "P1", "MANE_Plus_Clinical", "chr1",
              [(101, 200), (251, 300), (391, 420), (251, 260)])  # duplicate row on purpose
    )
    return {"select_cds_df": select, "plus_reference_df": plus,
            "selected_reference_df": select, "probe_detection": {"level": "none", "gap_pct": 0.0},
            "metadata": {"annotation_release": "v48", "gtf_filename": "gencode.v48.gtf.gz"}}


def _clinvar():
    return pl.DataFrame({
        "CHROM": ["chr1", "chr1", "chr2"], "POS": [160, 120, 1050],
        "REF": ["A", "C", "G"], "ALT": ["T", "G", "A"], "VARIATION_ID": ["11", "12", "13"],
        "GENE": ["MARCH1", "MARCH1", "=1+1"], "CLNSIG": ["Pathogenic"] * 3,
        "CLNREVSTAT": ["criteria_provided,_single_submitter", sorted(STRICT)[0], sorted(STRICT)[0]],
        "raw_included": [False, True, True], "normalized_included": [True, True, True],
        "covered": [True, True, True],
    })


def _build(tmp_path, bed_text, padding=0, fai=None):
    bed = tmp_path / "input.bed"
    bed.write_text(bed_text, encoding="utf-8")
    before = hashlib.sha256(bed.read_bytes()).hexdigest()
    out = tmp_path / "out"
    out.mkdir()
    build_integrated_exports(
        mane_result=_mane_result(), clinvar_df=_clinvar(),
        metadata={"genome_build": "GRCH38", "original_input_sha256": before,
                  "gene_selection_threshold": 0.5, "nested": {"value": 1}},
        bed_path=bed, out_dir=out, feature="CDS", padding=padding, fai_path=fai,
        strict_statuses=STRICT, clinvar_source="clinvar_20260201.vcf.gz",
    )
    assert hashlib.sha256(bed.read_bytes()).hexdigest() == before
    return out


def _bed(path):
    return [line.rstrip("\n").split("\t") for line in path.read_text().splitlines()]


def _table(book, sheet, first):
    rows = list(book[sheet].values)
    index = next(i for i, row in enumerate(rows) if row and row[0] == first)
    header = rows[index]
    # Read-only rows drop trailing empty cells; pad them back.
    return [dict(zip(header, tuple(row) + (None,) * (len(header) - len(row)))) for row in rows[index + 1:]]


# Raw BED (0-based) leaves two gaps in T1: [150,170) and [190,200).
GAPPY = "1\t100\t150\n1\t170\t190\n1\t300\t400\n1\t260\t280\n2\t990\t1110\n"


def test_plus_specific_excludes_select_shared_bases() -> None:
    result = _mane_result()
    specific = plus_specific_regions(result["selected_reference_df"], result["plus_reference_df"])
    assert [(r["start"], r["end"]) for r in specific.iter_rows(named=True)] == [(250, 300), (400, 420)]
    for row in specific.iter_rows(named=True):
        assert row["end"] <= 100 or row["start"] >= 200
        assert row["end"] <= 300 or row["start"] >= 400


def test_padding_zero_multiple_fragments_and_input_naming(tmp_path) -> None:
    out = _build(tmp_path, GAPPY)
    beds = out / "bed_files"

    missing = _bed(beds / "missing_cds.bed")
    assert missing == [["1", "150", "170", "MARCH1|T1"], ["1", "190", "200", "MARCH1|T1"]]
    assert _bed(beds / "missing_flank.bed") == []
    # Reference = primary CDS + the gene's Plus Clinical CDS ([250,300) and [400,420)).
    assert _bed(beds / "reference.bed") == [["1", "100", "200"], ["1", "250", "420"], ["2", "1000", "1100"]]
    # Plus-specific [250,300) and [400,420) minus raw [260,280): no padding applied.
    assert _bed(beds / "missing_plus_specific.bed") == [
        ["1", "250", "260", "MARCH1|P1"], ["1", "280", "300", "MARCH1|P1"], ["1", "400", "420", "MARCH1|P1"],
    ]
    combined = _bed(beds / "combined.bed")
    assert combined[0] == ["1", "100", "200"]

    book = openpyxl.load_workbook(out / SUMMARY_XLSX, read_only=True)
    by_gene = _table(book, "Missing by gene", "Gene")
    assert sum(r["Missing, bp"] for r in by_gene) == sum(int(b[2]) - int(b[1]) for b in missing) == 30
    intervals = _table(book, "Missing intervals", "Gene")
    assert [(r["Chromosome"], r["Start (1-based)"], r["End (inclusive)"]) for r in intervals] == [
        ("1", 151, 170), ("1", 191, 200)]
    specific = _table(book, "Plus-specific", "Gene")
    assert specific[0]["Missing, bp"] == 50 and specific[0]["Plus-specific CDS, bp"] == 70
    assert specific[0]["MANE Select transcript"] == "T1"

    clinvar = {r["Variant set"]: r for r in _table(book, "ClinVar", "Variant set")}
    assert clinvar["Broad"]["Eligible variants, n"] == 3
    assert clinvar["Broad"]["Original BED included, n"] == 2
    assert clinvar["Broad"]["Combined regions included, n"] == 3
    assert clinvar["Strict"]["Eligible variants, n"] == 2


def test_flank_bed_uses_padding_and_chr_prefix(tmp_path) -> None:
    fai = tmp_path / "ref.fa.fai"
    fai.write_text("chr1\t100000\t0\t60\t61\nchr2\t100000\t0\t60\t61\n", encoding="utf-8")
    out = _build(tmp_path, GAPPY.replace("1\t", "chr1\t").replace("2\t", "chr2\t"), padding=5, fai=fai)
    beds = out / "bed_files"
    assert _bed(beds / "reference.bed")[:2] == [["chr1", "95", "205"], ["chr1", "245", "425"]]
    # chr2 flanks are inside the raw BED; chr1 flanks are not.
    assert _bed(beds / "missing_flank.bed") == [
        ["chr1", "95", "100"], ["chr1", "200", "205"], ["chr1", "245", "250"], ["chr1", "420", "425"],
    ]
    # Primary missing is unchanged by padding.
    assert len(_bed(beds / "missing_cds.bed")) == 2
    assert _bed(beds / "missing_plus_specific.bed")[0][:3] == ["chr1", "250", "260"]


def test_no_missing_regions_and_text_identifiers(tmp_path) -> None:
    out = _build(tmp_path, "chr1\t0\t1000\nchr2\t0\t2000\n")
    beds = out / "bed_files"
    for name in ["missing_cds.bed", "missing_flank.bed", "missing_plus_specific.bed"]:
        assert (beds / name).read_text() == ""
    with zipfile.ZipFile(out / BED_BUNDLE) as archive:
        assert "bed_files/missing_cds.bed" in archive.namelist()
        assert "bed_files/README.txt" in archive.namelist()

    book = openpyxl.load_workbook(out / SUMMARY_XLSX)
    assert _table(book, "Missing by gene", "Gene") == []
    rows = {r["Region"]: r for r in _table(book, "Completeness", "Region")}
    assert rows["MANE Select CDS"]["Complete, n"] == 2
    assert rows["Plus-specific CDS"]["Complete, n"] == 1
    # Gene symbols and formula-like text stay text.
    cells = [c for row in book["ClinVar not included"].iter_rows() for c in row]
    assert all(c.data_type != "f" for c in cells)
    conditions = _table(book, "Conditions", "Parameter")
    assert {"Parameter": "nested.value", "Value": 1} in conditions
    assert {"Parameter": "reference.annotation_release", "Value": "v48"} in conditions
    assert {"Parameter": "reference.clinvar_vcf", "Value": "clinvar_20260201.vcf.gz"} in conditions


def test_formula_like_gene_is_stored_as_text(tmp_path) -> None:
    out = _build(tmp_path, "chr1\t100\t150\n")
    book = openpyxl.load_workbook(out / SUMMARY_XLSX)
    sheet = book["Missing by gene"]
    gene_cells = [row[0] for row in sheet.iter_rows() if row[0].value in {"=1+1", "MARCH1"}]
    assert {c.value for c in gene_cells} == {"=1+1", "MARCH1"}
    assert all(c.data_type == "s" for c in gene_cells)


def test_download_endpoints_and_zip(tmp_path, monkeypatch) -> None:
    from src.app import services
    from src.app.main import app
    from src.app.routers import api, pages

    store = services.JobStore(tmp_path / "jobs.sqlite3")
    monkeypatch.setattr(services, "job_store", store)
    monkeypatch.setattr(api, "job_store", store)
    monkeypatch.setattr(pages, "job_store", store)
    monkeypatch.setattr(services, "_OUTPUT_DIR", tmp_path / "output")

    job_id = store.create_job("integrated", "input.bed")
    out = _build(tmp_path, GAPPY)
    target = tmp_path / "output" / job_id
    target.parent.mkdir(parents=True)
    out.rename(target)
    (target / "integrated_coverage_report.html").write_text("ok", encoding="utf-8")
    store.update_job(job_id, status="completed", completed_at=datetime.now(),
                     html_path=target / "integrated_coverage_report.html")
    other = store.create_job("mane", "input.bed")
    store.update_job(other, status="completed", completed_at=datetime.now())

    async def fetch():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return (await client.get(f"/api/report/{job_id}/summary-excel"),
                    await client.get(f"/api/report/{job_id}/bed-files"),
                    await client.get(f"/api/report/{other}/bed-files"),
                    await client.get("/api/report/missing/bed-files"),
                    await client.get(f"/report/{job_id}"))

    excel, beds, wrong_type, missing, page = asyncio.run(fetch())
    assert excel.status_code == 200 and excel.content[:2] == b"PK"
    assert beds.status_code == 200
    assert wrong_type.status_code == 400
    assert missing.status_code == 404
    assert page.status_code == 200
    assert "Summary Excel" in page.text and "BED files" in page.text
    assert "Plus-specific CDS: 0 / 1 complete" in page.text

    zip_path = services.build_download_zip(job_id)
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
    assert SUMMARY_XLSX in names and "bed_files/missing_plus_specific.bed" in names
    assert BED_BUNDLE not in names and EXPORT_SUMMARY in names


def test_exon_outputs_are_not_named_cds(tmp_path) -> None:
    bed = tmp_path / "input.bed"
    bed.write_text(GAPPY, encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    build_integrated_exports(
        mane_result=_mane_result(), clinvar_df=_clinvar(), metadata={"genome_build": "GRCH38"},
        bed_path=bed, out_dir=out, feature="exon", padding=0, fai_path=None, strict_statuses=STRICT,
    )
    names = {p.name for p in (out / "bed_files").iterdir()}
    assert "missing_exon.bed" in names and "missing_plus_specific_exon.bed" in names
    assert not any("cds" in name for name in names)
    book = openpyxl.load_workbook(out / SUMMARY_XLSX, read_only=True)
    regions = [r["Region"] for r in _table(book, "Completeness", "Region")]
    assert regions == ["MANE Select exon", "MANE Plus Clinical exon", "Plus-specific exon"]


def test_row_cap_states_total_and_listed_counts(tmp_path, monkeypatch) -> None:
    from src.REPORT import integrated_exports

    monkeypatch.setattr(integrated_exports, "EXCEL_ROW_CAP", 1)
    out = _build(tmp_path, GAPPY)
    book = openpyxl.load_workbook(out / SUMMARY_XLSX, read_only=True)
    contents = [row[0] for row in book["Contents"].values if row and row[0]]
    assert "Missing intervals: 2 rows in total, 0 in this workbook; full list in missing_cds.bed." in contents
    notes = [row[0] for row in book["Missing intervals"].values][:3]
    assert any("Total 2 intervals; 0 listed here." in str(n) for n in notes)
    # The BED file still carries every interval.
    assert len(_bed(out / "bed_files" / "missing_cds.bed")) == 2


def test_overlapping_genes_report_unique_length(tmp_path) -> None:
    result = _mane_result()
    overlap = pl.DataFrame(_rows("G3", "OVL", "T3", "MANE_Select", "chr1", [(141, 170)]))
    result["select_cds_df"] = pl.concat([result["select_cds_df"], overlap])
    result["selected_reference_df"] = result["select_cds_df"]
    bed = tmp_path / "input.bed"
    bed.write_text(GAPPY, encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    build_integrated_exports(
        mane_result=result, clinvar_df=_clinvar(), metadata={"genome_build": "GRCH38"},
        bed_path=bed, out_dir=out, feature="CDS", padding=0, fai_path=None, strict_statuses=STRICT,
    )
    book = openpyxl.load_workbook(out / SUMMARY_XLSX, read_only=True)
    files = {r["File"]: r for r in _table(book, "BED files", "File")}
    # T1 misses [150,170) and [190,200); T3 misses [150,170) again.
    assert files["missing_cds.bed"]["Total length, bp"] == 50
    assert files["missing_cds.bed"]["Unique length, bp"] == 30
    summary = {r["Item"]: r["Value"] for r in _table(book, "Summary", "Item")}
    assert summary["Primary CDS missing, bp (per-transcript sum)"] == 50
    assert summary["Primary CDS missing, bp (unique)"] == 30


def test_gene_clinvar_counts_expand_multi_gene_records(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr('src.REPORT.gene_symbols.load_hgnc_alias_map', lambda: {'MARCH1': 'MARCHF1'})
    from src.REPORT.integrated_exports import _clinvar_by_gene

    clinvar = _clinvar().with_columns(pl.Series("GENEINFO", ["MARCH1:1|OTHER:2", "MARCH1:1", "X:3"]))
    counts = {r["gene_name"]: r for r in _clinvar_by_gene(clinvar).iter_rows(named=True)}
    assert counts["OTHER"]["cv_eligible"] == 1
    # Symbols are canonicalized as in the integrated report (MARCH1 -> MARCHF1).
    assert counts["MARCHF1"]["cv_eligible"] == 2 and counts["MARCHF1"]["cv_original"] == 1


def test_clinvar_cap_points_to_full_tsv(tmp_path, monkeypatch) -> None:
    from src.REPORT import integrated_exports

    monkeypatch.setattr(integrated_exports, "EXCEL_ROW_CAP", 1)
    bed = tmp_path / "input.bed"
    bed.write_text(GAPPY, encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    clinvar = _clinvar().with_columns(pl.lit(False).alias("covered"))
    build_integrated_exports(
        mane_result=_mane_result(), clinvar_df=clinvar, metadata={"genome_build": "GRCH38"},
        bed_path=bed, out_dir=out, feature="CDS", padding=0, fai_path=None, strict_statuses=STRICT,
    )
    book = openpyxl.load_workbook(out / SUMMARY_XLSX, read_only=True)
    contents = [row[0] for row in book["Contents"].values if row and row[0]]
    assert ("ClinVar not included: 3 rows in total, 1 in this workbook; "
            "full list in clinvar_variant_flags.tsv.") in contents
    assert len(_table(book, "ClinVar not included", "CHROM")) == 1


def test_missing_files_partition_reference_minus_raw(tmp_path) -> None:
    from src.REPORT.padded_bed import _merge, _subtract

    fai = tmp_path / "ref.fa.fai"
    fai.write_text("chr1\t100000\t0\t60\t61\nchr2\t100000\t0\t60\t61\n", encoding="utf-8")
    out = _build(tmp_path, GAPPY, padding=5, fai=fai)
    beds = out / "bed_files"

    def by_chrom(*names):
        values = {}
        for name in names:
            for chrom, start, end, *_ in _bed(beds / name):
                values.setdefault(chrom, []).append((int(start), int(end)))
        return {chrom: _merge(items) for chrom, items in values.items()}

    raw = {"1": [(100, 150), (170, 190), (260, 280), (300, 400)], "2": [(990, 1110)]}  # GAPPY
    reference = by_chrom("reference.bed")
    expected = {c: _subtract(v, raw.get(c, [])) for c, v in reference.items()}
    missing = by_chrom("missing_cds.bed", "missing_plus_specific.bed", "missing_flank.bed")
    assert {c: v for c, v in expected.items() if v} == missing
