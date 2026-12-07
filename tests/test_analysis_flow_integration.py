"""Real GTF/VCF/BED calculations; no whole analysis-function mocks."""

import json
from pathlib import Path

import polars as pl
import pytest

from src.PROCESS.io.GTF_Loader import GTFLoader
from src.REPORT.mane_coverage import analyze_mane_reference, compute_bed_coverage
from src.REPORT.clinvar_pipeline import intersect_clinvar_variants
from src.REPORT.panel_analysis import padded_reference_intervals
from src.REPORT.mane_stats import compute_mane_summary


def fixture_files(path):
    path.mkdir(parents=True, exist_ok=True)
    lines = []
    def row(gene, tx, feature, a, b, tag):
        lines.append(f'chr1\tGENCODE\t{feature}\t{a+1}\t{b}\t.\t+\t0\tgene_id "{gene}"; gene_name "{gene}"; transcript_id "{tx}"; tag "{tag}";')
    for feature,a,b in [('exon',100,700),('exon',1000,1403),('CDS',200,700),('CDS',1000,1400),('stop_codon',1400,1403)]:
        row('G1','T1',feature,a,b,'MANE_Select')
    row('G1','TPLUS','CDS',1500,1550,'MANE_Plus_Clinical')
    row('G1','TPLUS','exon',1480,1570,'MANE_Plus_Clinical')
    for feature in ['exon','CDS']:
        row('G2','T2',feature,3000,4000,'MANE_Select')
        row('CANON','TC',feature,5000,5100,'Ensembl_canonical')
        for tx in ['TU1','TU2']:
            row('TIE',tx,feature,6000,6100,'other')
    (path/'reference.gtf').write_text('\n'.join(lines)+'\n')
    (path/'reference.fai').write_text('chr1\t10000\n')
    (path/'panel.bed').write_text('chr1\t100\t700\nchr1\t100\t700\nchr1\t2000\t2010\nchr1\t3000\t3100\nchr1\t5000\t5060\nchr1\t6000\t6100\n')
    (path/'mapping.tsv').write_text('T1\tNM_1.1\tNP_1.1\nTPLUS\tNM_2.1\tNP_2.1\nT2\tNM_3.1\tNP_3.1\nTC\tNM_4.1\tNP_4.1\n')
    variants = pl.DataFrame({
        'CHROM':['1']*8, 'POS':[2005,705,250,2500,1100,1520,3050,5010],
        'REF':['A']*8,'ALT':['C']*8,'GENE':['G1']*6+['G2','CANON'],
        'GENEINFO':['G1:1']*6+['G2:2','CANON:3'],
        'CLNREVSTAT':['criteria_provided,_single_submitter']*8,
    })
    records = ['##fileformat=VCFv4.2','#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO']
    for i,r in enumerate(variants.iter_rows(named=True),1):
        records.append(f'1\t{r["POS"]}\t{i}\tA\tC\t.\t.\tGENEINFO={r["GENEINFO"]};CLNSIG=Pathogenic;CLNREVSTAT={r["CLNREVSTAT"]}')
    (path/'clinvar.vcf').write_text('\n'.join(records)+'\n')
    return variants


def load(path, feature):
    gtf = GTFLoader(str(path/'reference.gtf'))
    gtf.load();gtf.filter_by_feature(feature);gtf.get_top_tag()
    gtf.annotate_selection_classes();gtf.filter_clinical_trs()
    return gtf


@pytest.mark.parametrize('feature,total,covered', [('CDS',903,500),('exon',1003,600)])
def test_actual_raw_feature_bp_ignores_clinvar_padding(tmp_path,feature,total,covered,monkeypatch):
    variants = fixture_files(tmp_path)
    gtf = load(tmp_path, feature)
    result = analyze_mane_reference(gtf,tmp_path/'panel.bed',.5)
    scope = result['gene_scope_df'].filter(pl.col('gene_id')=='G1')
    assert scope['reference_total_bp'].item()==total
    assert scope['raw_covered_bp'].item()==covered
    assert result['selected_gene_symbols']=={'G1','CANON'}
    first = compute_bed_coverage(gtf,tmp_path/'panel.bed',0)
    second = compute_bed_coverage(gtf,tmp_path/'panel.bed',20)
    assert first.equals(second)
    selected = result['full_df'].filter((pl.col('gene_id')=='G1') & pl.col('is_selected'))
    assert selected['total_len'].sum()==total
    assert selected['covered_bp'].sum()==covered
    assert selected['covered'].to_list().count(False)>=1
    from src.REPORT import mane_coverage
    monkeypatch.setattr(mane_coverage,'_resolve_fai_path',lambda _:tmp_path/'reference.fai')
    cv0 = intersect_clinvar_variants(variants,tmp_path/'panel.bed','grch38',
        normalization_padding_bp=0,reference_result=result,gene_threshold=.5,feature=feature)
    cv20 = intersect_clinvar_variants(variants,tmp_path/'panel.bed','grch38',
        normalization_padding_bp=20,reference_result=result,gene_threshold=.5,feature=feature)
    assert cv20.height==cv0.height==7  # G2 is out of scope; CANON retained
    assert cv20['POS'].to_list()==[2005,705,250,2500,1100,1520,5010]
    assert cv20['inclusion_state'].to_list()==['raw_only','normalized_only','both','neither','normalized_only','normalized_only','both']
    assert cv20['covered'].sum()==6
    assert cv0['covered'].sum()==5
    assert selected['covered_bp'].sum()==covered  # no full-gene inflation
    # The selected gene's Plus Clinical CDS joins the ClinVar reference ...
    assert cv0.filter(pl.col('POS')==1520)['normalized_included'].item()
    # ... but never the gene scope or the primary denominator.
    assert result['plus_reference_df']['transcript_id'].unique().to_list()==['TPLUS']
    assert 'TPLUS' not in result['selected_reference_df']['transcript_id'].to_list()


def test_reference_padding_clips_contig_bounds_and_uses_no_other_transcript(tmp_path):
    fixture_files(tmp_path)
    gtf = load(tmp_path,'CDS')
    selected = gtf.df.filter(pl.col('is_selected') & (pl.col('gene_id')=='G1'))
    result = padded_reference_intervals(selected,20,tmp_path/'reference.fai')
    assert result=={'1':[(180,720),(980,1423)]}
    tiny = selected.head(1).with_columns(pl.lit(1).alias('start'),pl.lit(10000).alias('end'))
    assert padded_reference_intervals(tiny,20,tmp_path/'reference.fai')=={'1':[(0,10000)]}


def test_gene_selection_is_independent_of_any_complete_feature(tmp_path):
    fixture_files(tmp_path)
    gtf = load(tmp_path,'CDS')
    # The priority G1 transcript: 2 partly included features, 500+100 /903 bp.
    (tmp_path/'partial.bed').write_text('chr1\t200\t500\nchr1\t1000\t1300\n')
    result = analyze_mane_reference(gtf,tmp_path/'partial.bed',.5)
    selected = result['full_df'].filter((pl.col('gene_id')=='G1') & pl.col('is_selected'))
    assert selected['gene_selected'].all()
    assert not selected['covered'].any()
    summary = compute_mane_summary(selected,selected.head(0))
    assert summary['covered_genes']==1
    assert summary['covered_cds']==0


@pytest.mark.parametrize('tag,category',[
    ('MANE_Select','MANE_Select'),('MANE_Plus_Clinical','MANE_Plus_Clinical'),
    ('Ensembl_canonical','canonical_fallback'),('appris_principal_1','canonical_fallback'),
])
def test_real_priority_fallbacks_define_one_gene_reference(tmp_path,tag,category):
    (tmp_path/'reference.gtf').write_text(
        f'chr1\t.\tCDS\t101\t200\t.\t+\t0\tgene_id "G"; gene_name "G"; transcript_id "T"; tag "{tag}";\n')
    (tmp_path/'panel.bed').write_text('chr1\t100\t160\n')
    result=analyze_mane_reference(load(tmp_path,'CDS'),tmp_path/'panel.bed',.5)
    assert result['selected_gene_symbols']=={'G'}
    assert result['selected_reference_df']['selection_class'].to_list()==[category]
    assert result['gene_scope_df']['raw_covered_bp'].item()==60


def test_tied_canonical_candidates_do_not_manufacture_primary_reference(tmp_path):
    (tmp_path/'reference.gtf').write_text('\n'.join(
        f'chr1\t.\tCDS\t101\t200\t.\t+\t0\tgene_id "G"; gene_name "G"; transcript_id "{tx}"; tag "Ensembl_canonical";'
        for tx in ['T1','T2'])+'\n')
    (tmp_path/'panel.bed').write_text('chr1\t100\t200\n')
    result=analyze_mane_reference(load(tmp_path,'CDS'),tmp_path/'panel.bed',.5)
    assert result['selected_reference_df'].is_empty()
    assert result['gene_scope_df'].is_empty()
    assert result['full_df']['selection_class'].to_list()==['unresolved_fallback']*2
    assert not result['full_df']['gene_selected'].any()


@pytest.mark.parametrize('reference_chrom,variant_chrom',[('chrX','X'),('chrY','Y'),('chrM','MT'),('chrMT','MT')])
def test_clinvar_reference_serialization_preserves_chromosome_identity(tmp_path,monkeypatch,reference_chrom,variant_chrom):
    from src.REPORT import mane_coverage
    (tmp_path/'reference.gtf').write_text(
        f'{reference_chrom}\t.\tCDS\t101\t200\t.\t+\t0\tgene_id "G"; gene_name "G"; transcript_id "T"; tag "MANE_Select";\n')
    (tmp_path/'reference.fai').write_text(f'{reference_chrom}\t1000\n')
    (tmp_path/'panel.bed').write_text(f'{reference_chrom}\t100\t160\n')
    result=analyze_mane_reference(load(tmp_path,'CDS'),tmp_path/'panel.bed',.5)
    monkeypatch.setattr(mane_coverage,'_resolve_fai_path',lambda _:tmp_path/'reference.fai')
    variants=pl.DataFrame({'CHROM':[variant_chrom]*2,'POS':[145,195],'REF':['A']*2,'ALT':['C']*2,'GENE':['G']*2,'GENEINFO':['G:1']*2})
    cv=intersect_clinvar_variants(variants,tmp_path/'panel.bed','grch38',normalization_padding_bp=20,reference_result=result)
    assert cv['raw_included'].to_list()==[True,False]
    assert cv['normalized_included'].to_list()==[True,True]
    assert cv['covered'].to_list()==[True,True]


def test_gene_level_output_does_not_drop_retired_reference_symbols(monkeypatch):
    from src.REPORT import gene_symbols
    from src.REPORT.integrated_stats import merge_gene_stats_mane_only
    monkeypatch.setattr(gene_symbols,'load_hgnc_alias_map',lambda:{'OLD':'NEW'})
    cv=pl.DataFrame({'gene':['NEW'],'cv_total':[2],'cv_covered':[1],'cv_uncovered':[1],'cv_pct':[50.]})
    mane=pl.DataFrame({'gene':['OLD'],'mane_total_cds':[1],'mane_covered_cds':[1],'mane_cds_pct':[100.],
                       'mane_total_bp':[100],'mane_covered_bp':[100],'mane_bp_pct':[100.]})
    merged,excluded=merge_gene_stats_mane_only(cv,mane)
    assert excluded==0
    assert merged['gene'].to_list()==['NEW']
    assert merged['cv_total'].to_list()==[2]


def test_comparison_joins_multiple_gene_id_panels_without_duplicate_names():
    from src.REPORT.compare_stats import compute_gene_comparison
    panel=pl.DataFrame({'gene_id':['G'],'gene':['GENE'],'cv_total':[2],
                        'cv_pct':[50.],'mane_cds_pct':[100.],'risk_class':['Variant Gap']})
    result=compute_gene_comparison(['A','B'],[panel,panel])
    assert result['gene_id'].to_list()==['G']
    assert result['gene'].to_list()==['GENE']
    assert result['A_cv_pct'].to_list()==result['B_cv_pct'].to_list()==[50.]
    assert 'gene_right' not in result.columns
