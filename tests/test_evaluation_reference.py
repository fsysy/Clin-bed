"""Evaluation reference: selected genes' primary + additional Plus Clinical transcripts."""

import polars as pl

from src.REPORT.integrated_stats import build_merged_mane_cds, merge_gene_stats_mane_only
from src.REPORT.mane_coverage import analyze_mane_reference
from src.REPORT.panel_analysis import evaluation_reference
from tests.test_analysis_flow_integration import load


def _gtf(path, rows):
    lines = [
        f'chr1\tGENCODE\t{feature}\t{a + 1}\t{b}\t.\t+\t0\tgene_id "{gene}"; gene_name "{gene}"; '
        f'transcript_id "{tx}"; tag "{tag}";'
        for gene, tx, feature, a, b, tag in rows
    ]
    path.mkdir(parents=True, exist_ok=True)
    (path / "reference.gtf").write_text("\n".join(lines) + "\n")
    (path / "mapping.tsv").write_text("")


def test_plus_rows_join_reference_but_not_scope(tmp_path) -> None:
    _gtf(tmp_path, [
        ("G1", "SEL", "CDS", 100, 200, "MANE_Select"),
        ("G1", "PLUS", "CDS", 300, 340, "MANE_Plus_Clinical"),
        # A gene whose only MANE transcript is Plus Clinical: it is the primary.
        ("G2", "PONLY", "CDS", 1000, 1100, "MANE_Plus_Clinical"),
        # An unselected gene's Plus Clinical transcript stays out.
        ("G3", "S3", "CDS", 2000, 2100, "MANE_Select"),
        ("G3", "P3", "CDS", 2200, 2300, "MANE_Plus_Clinical"),
    ])
    (tmp_path / "panel.bed").write_text("chr1\t100\t200\nchr1\t1000\t1100\n")
    result = analyze_mane_reference(load(tmp_path, "CDS"), tmp_path / "panel.bed", 0.5)

    # Scope is decided by the primary transcript alone; PLUS (uncovered) changes nothing.
    scope = {r["gene_id"]: r["gene_selected"] for r in result["gene_scope_df"].iter_rows(named=True)}
    assert scope == {"G1": True, "G2": True, "G3": False}
    assert set(result["selected_reference_df"]["transcript_id"]) == {"SEL", "PONLY"}
    # Only the additional Plus transcript of a selected gene; never a primary.
    assert set(result["plus_reference_df"]["transcript_id"]) == {"PLUS"}
    assert set(evaluation_reference(result)["transcript_id"]) == {"SEL", "PONLY", "PLUS"}


def test_gene_level_mane_stats_include_plus_clinical(tmp_path) -> None:
    full = pl.DataFrame({
        "gene_id": ["G1", "G1", "G2"], "gene_name": ["G1", "G1", "G2"],
        "transcript_id": ["SEL", "PLUS", "S2"],
        "selection_class": ["MANE_Select", "MANE_Plus_Clinical", "MANE_Select"],
        "gene_selected": [True, True, True],
        "seqname": ["chr1"] * 3, "start": [101, 301, 1001], "end": [200, 340, 1100],
    })
    bed = tmp_path / "panel.bed"
    bed.write_text("chr1\t100\t200\nchr1\t1000\t1100\n")
    stats = {r["gene"]: r for r in build_merged_mane_cds(full, bed, coverage_threshold=0.5).iter_rows(named=True)}
    # G1's Select CDS is complete, but its Plus Clinical CDS is not in the BED.
    assert stats["G1"]["mane_total_bp"] == 140 and stats["G1"]["mane_covered_bp"] == 100
    assert stats["G1"]["mane_cds_pct"] < 100
    assert stats["G2"]["mane_cds_pct"] == 100

    clinvar = pl.DataFrame({"gene": ["G1", "G2"], "cv_total": [0, 0], "cv_covered": [0, 0],
                            "cv_uncovered": [0, 0], "cv_pct": [0.0, 0.0]})
    from src.REPORT.integrated_stats import _classify_risk
    merged, _ = merge_gene_stats_mane_only(clinvar, build_merged_mane_cds(full, bed, coverage_threshold=0.5))
    risk = {r["gene"]: r["risk_class"] for r in _classify_risk(merged).iter_rows(named=True)}
    assert risk == {"G1": "CDS Gap", "G2": "OK"}
