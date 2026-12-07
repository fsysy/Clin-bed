"""CDS references include annotated stops without inventing missing bases."""

from src.PROCESS.io.GTF_Loader import GTFLoader
from src.REPORT.mane_feature_completeness import load_mane_feature_rows


def test_cds_union_handles_minus_split_stops_duplicates_and_missing_annotation(tmp_path):
    path = tmp_path / "test.gtf"
    records = [
        ("A", "CDS", 101, 110, "+"),
        ("A", "stop_codon", 111, 113, "+"),
        ("A", "stop_codon", 111, 113, "+"),
        ("B", "CDS", 201, 210, "-"),
        ("B", "stop_codon", 199, 200, "-"),
        ("B", "stop_codon", 150, 150, "-"),
        ("C", "CDS", 301, 310, "+"),
        ("ORPHAN", "stop_codon", 401, 403, "+"),
    ]
    path.write_text("\n".join(
        f'chr1\tGENCODE\t{feature}\t{start}\t{end}\t.\t{strand}\t0\t'
        f'gene_id "{transcript}"; gene_name "{transcript}"; '
        f'transcript_id "{transcript}"; tag "MANE_Select";'
        for transcript, feature, start, end, strand in records
    ) + "\n")
    expected = {"A": [(100, 113)], "B": [(149, 150), (198, 210)], "C": [(300, 310)]}
    loader = GTFLoader(str(path))
    loader.load()
    loader.filter_by_feature("CDS")
    actual = {}
    for row in loader.df.iter_rows(named=True):
        actual.setdefault(row["transcript_id"], []).append((row["start"] - 1, row["end"]))
    assert {key: sorted(value) for key, value in actual.items()} == expected
    standalone = {}
    for row in load_mane_feature_rows(path, "CDS"):
        standalone.setdefault(row["transcript_id"], []).append((row["start"], row["end"]))
    assert {key: sorted(value) for key, value in standalone.items()} == expected


def test_legacy_cds_only_is_available_for_frozen_result_reproduction(tmp_path):
    path = tmp_path / "test.gtf"
    attrs = 'gene_id "G"; transcript_id "T"; tag "MANE_Select";'
    path.write_text(
        f"chr1\t.\tCDS\t101\t110\t.\t+\t0\t{attrs}\n"
        f"chr1\t.\tstop_codon\t111\t113\t.\t+\t0\t{attrs}\n"
    )
    rows = load_mane_feature_rows(path, "CDS", include_stop_codon=False)
    assert [(row["start"], row["end"]) for row in rows] == [(100, 110)]
