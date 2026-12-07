"""Public-path regression tests for MANE transcript selection."""

from pathlib import Path

import polars as pl

from src.PROCESS.io.GTF_Loader import GTFLoader
from src.REPORT import mane_coverage
from src.REPORT.mane_coverage import build_mane_metadata, build_mane_result
from src.REPORT.mane_stats import compute_gene_coverage, compute_mane_summary


def _gtf_line(gene: str, transcript: str, tag: str, start: int) -> str:
    return (
        f"chr1\tGENCODE\ttranscript\t{start}\t{start + 9}\t.\t+\t.\t"
        f"gene_id \"{gene}\"; transcript_id \"{transcript}\"; "
        f"gene_name \"SHARED\"; tag \"{tag}\";"
    )


def test_gtf_loader_assigns_selection_classes_and_keeps_plus(tmp_path: Path) -> None:
    gtf_path = tmp_path / "synthetic.gtf"
    gtf_path.write_text("\n".join([
        _gtf_line("G1", "T_SELECT", "MANE_Select", 100),
        _gtf_line("G1", "T_PLUS", "MANE_Plus_Clinical", 200),
        _gtf_line("G2", "T_PLUS_ONLY", "MANE_Plus_Clinical", 300),
        _gtf_line("G3", "T_CANON", "Ensembl_canonical", 400),
        _gtf_line("G4", "T_UNKNOWN_A", "other", 500),
        _gtf_line("G4", "T_UNKNOWN_B", "other", 600),
    ]) + "\n")

    loader = GTFLoader(str(gtf_path))
    loader.load()
    loader.filter_by_feature("transcript")
    loader.get_top_tag()
    candidates = loader.annotate_selection_classes()
    loader.filter_clinical_trs()

    assert candidates.filter(pl.col("selection_class") == "MANE_Select")["gene_id"].to_list() == ["G1"]
    assert loader.df.filter(pl.col("gene_id") == "G1")["transcript_id"].to_list() == ["T_PLUS", "T_SELECT"]
    assert loader.df.filter(pl.col("gene_id") == "G4")["selection_class"].unique().to_list() == ["unresolved_fallback"]


def test_build_result_uses_gene_scope_and_raw_feature_completeness(tmp_path, monkeypatch):
    from tests.test_analysis_flow_integration import fixture_files
    from src.CONFIG.loader import CONFIG
    fixture_files(tmp_path)
    for dataset in CONFIG["datasets"]:
        if dataset["name"] == "gencode_v48":
            monkeypatch.setitem(dataset, "path", str(tmp_path/"reference.gtf"))
        if dataset["name"] == "gencode_v48meta":
            monkeypatch.setitem(dataset, "path", str(tmp_path/"mapping.tsv"))
    monkeypatch.setitem(CONFIG["cache"], "enabled", False)
    result = build_mane_result("grch38",tmp_path/"panel.bed",normalization_padding_bp=20,exon_cover_pct=.5)
    assert result["selected_gene_symbols"] == {"G1","CANON"}
    assert result["select_cds_df"]["gene_name"].unique().to_list() == ["G1"]
    assert result["select_cds_df"]["covered_bp"].sum() == 500
    assert result["select_cds_df"]["total_len"].sum() == 903
    assert result["canonical_fallback_cds_df"]["gene_name"].unique().to_list() == ["CANON"]
    assert set(result["unresolved_fallback_df"]["transcript_id"].to_list()) == {"TU1","TU2"}
    assert result["noncovered_genes_df"]["gene_name"].unique().to_list() == ["G2"]
    summary = compute_mane_summary(result["select_cds_df"],result["noncovered_genes_df"])
    assert summary["covered_genes"] == 1
    assert summary["total_genes"] == 2
    assert summary["total_bp"] == 903
    assert summary["covered_bp"] == 500


def test_metadata_identifies_gencode_embedded_mane_not_mane_release() -> None:
    metadata = build_mane_metadata("grch37", "CDS", 20, 0.9)

    assert metadata["annotation_release"] == "v48"
    assert metadata["gtf_filename"] == "gencode.v48lift37.basic.annotation.gtf.gz"
    assert metadata["mane_definition_source"] == "GENCODE v48 embedded MANE annotation"
    assert "MANE v1.5" not in str(metadata)


def test_gene_stats_do_not_merge_same_symbol_with_different_gene_ids() -> None:
    cds = pl.DataFrame({
        "gene_id": ["ENSG_A", "ENSG_B"],
        "gene_name": ["SAME", "SAME"],
        "transcript_id": ["T_A", "T_B"],
        "top_tag": ["MANE_Select", "MANE_Select"],
        "covered": [True, False],
        "total_len": [100, 100],
        "covered_bp": [100, 0],
    })

    stats = compute_gene_coverage(cds)
    assert stats.height == 2
    assert set(stats["gene_id"].to_list()) == {"ENSG_A", "ENSG_B"}
