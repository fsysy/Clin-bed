"""Hand-derived flags, independently checked against integer base sets."""

import polars as pl

from src.REPORT.clinvar_pipeline import intersect_clinvar_endpoints


def test_reference_spans_and_raw_only_intronic_target(tmp_path):
    raw = tmp_path / "raw.bed"
    normalized = tmp_path / "normalized.bed"
    raw.write_text("chr1\t100\t110\nchr1\t100\t110\nchr1\t1000\t1010\n")
    normalized.write_text("chr1\t90\t120\n")
    # deep intronic SNV; boundary-only SNV; shared insertion anchor;
    # neither; deletion whose last REF base overlaps; MNV outside both.
    variants = pl.DataFrame({
        "CHROM": ["1"] * 6,
        "POS": [1005, 91, 101, 2000, 89, 121],
        "REF": ["A", "A", "A", "A", "AAA", "AA"],
        "ALT": ["C", "C", "AT", "C", "A", "CC"],
        "GENEINFO": ["G1:1|G2:2"] * 6,
    })
    expected_raw = [True, False, True, False, False, False]
    expected_normalized = [False, True, True, False, True, False]
    actual = intersect_clinvar_endpoints(variants, raw, normalized)
    assert actual["raw_included"].to_list() == expected_raw
    assert actual["normalized_included"].to_list() == expected_normalized
    assert actual["covered"].to_list() == [True, True, True, False, True, False]
    assert actual["inclusion_state"].to_list() == [
        "raw_only", "normalized_only", "both", "neither", "normalized_only", "neither",
    ]
    for path, column in [(raw, "raw_included"), (normalized, "normalized_included")]:
        bases = set()
        for line in path.read_text().splitlines():
            _, start, end = line.split("\t")
            bases.update(range(int(start), int(end)))
        oracle = [bool(bases & set(range(r["POS"] - 1, r["POS"] - 1 + len(r["REF"]))))
                  for r in variants.iter_rows(named=True)]
        assert actual[column].to_list() == oracle
    assert actual.height == variants.height == 6
    assert actual["covered"].sum() == 4


def test_empty_eligible_set(tmp_path):
    bed = tmp_path / "empty.bed"
    bed.write_text("")
    variants = pl.DataFrame(schema={"CHROM": pl.String, "POS": pl.Int64,
                                    "REF": pl.String, "ALT": pl.String})
    result = intersect_clinvar_endpoints(variants, bed, bed)
    assert result.height == 0
    assert result.schema["covered"] == pl.Boolean


def test_generated_normalized_bed_survives_raw_intersection_cleanup(tmp_path):
    from pybedtools import BedTool

    raw = tmp_path / "raw.bed"
    raw.write_text("chr1\t1000\t1010\n")
    normalized = BedTool("chr1\t90\t120\n", from_string=True)
    variants = pl.DataFrame({"CHROM": ["1"], "POS": [100], "REF": ["A"], "ALT": ["C"]})
    result = intersect_clinvar_endpoints(variants, raw, normalized.fn)
    assert result["raw_included"].to_list() == [False]
    assert result["normalized_included"].to_list() == [True]
    assert result["covered"].to_list() == [True]


def test_selected_gene_scope_precedes_or_and_multigene_rows_count_once(tmp_path):
    from src.REPORT.clinvar_pipeline import assess_selected_gene_clinvar

    raw = tmp_path / "raw.bed"
    normalized = tmp_path / "normalized.bed"
    raw.write_text("chr1\t100\t110\nchr1\t1000\t1010\nchr1\t2000\t2010\n")
    normalized.write_text("chr1\t90\t120\n")
    variants = pl.DataFrame({
        "CHROM": ["1"] * 6, "POS": [101, 1005, 95, 500, 2005, 105],
        "REF": ["A"] * 6, "ALT": ["C"] * 6,
        "GENE": ["G1", "G2", "G3", "G1", "G1", ""],
        "GENEINFO": ["G1:1", "G2:2", "G3:3|G1:1", "G1:1", "G1:1", ""],
    })
    actual = assess_selected_gene_clinvar(variants, {"G1"}, raw, normalized)
    assert actual["POS"].to_list() == [101, 95, 500, 2005]
    assert actual["inclusion_state"].to_list() == ["both", "normalized_only", "neither", "raw_only"]
    assert actual.height == 4
    assert actual["raw_included"].sum() == actual["normalized_included"].sum() == 2
    assert actual["covered"].sum() == 3
    # POS 1005 overlaps raw, but its unselected G2 is outside the denominator.
    # POS 2005 is deep-intronic raw-only in selected G1 and is preserved by OR.


def test_selected_reference_and_variant_symbols_use_same_alias_policy(tmp_path, monkeypatch):
    from src.REPORT.clinvar_pipeline import assess_selected_gene_clinvar
    from src.REPORT import gene_symbols
    monkeypatch.setattr(gene_symbols,'load_hgnc_alias_map',lambda:{'OLD':'NEW'})
    bed=tmp_path/'raw.bed';bed.write_text('chr1\t100\t110\n')
    variants=pl.DataFrame({'CHROM':['1'],'POS':[105],'REF':['A'],'ALT':['C'],
                           'GENE':['OLD'],'GENEINFO':['OLD:1']})
    app=assess_selected_gene_clinvar(variants,{'OLD'},bed,bed)
    paper=assess_selected_gene_clinvar(variants,{'OLD'},bed,bed,normalize_gene_aliases=False)
    assert app.height==paper.height==1
    assert app['covered'].item() and paper['covered'].item()


def test_vcf_export_preserves_raw_only_normalized_only_and_final_flags(tmp_path):
    from src.REPORT.vcf_export import write_clinvar_vcf
    variants=pl.DataFrame({'CHROM':['1']*3,'POS':[101,201,301],'REF':['A']*3,'ALT':['C']*3,
        'covered':[True,True,False],'raw_included':[True,False,False],
        'normalized_included':[False,True,False]})
    path=write_clinvar_vcf(variants,tmp_path/'result.vcf',compress=False)
    content=path.read_text()
    rows=[line.split('\t') for line in content.splitlines() if not line.startswith('#')]
    assert [row[6] for row in rows]==['COVERED','COVERED','NOT_COVERED']
    assert 'RAW_INCLUDED' in rows[0][7] and 'NORMALIZED_INCLUDED' not in rows[0][7]
    assert 'NORMALIZED_INCLUDED' in rows[1][7] and 'RAW_INCLUDED' not in rows[1][7]
    assert 'raw OR reference' in content
