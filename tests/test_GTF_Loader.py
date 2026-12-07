import polars as pl
from pathlib import Path
import pytest
from src.PROCESS.io.GTF_Loader import GTFLoader

def test_GTFLoader():
    if not Path('database/gencode.v48lift37.basic.annotation.gtf.gz').is_file():
        pytest.skip('Downloaded GRCh37 GENCODE annotation is required for this smoke test')
    ensembl = GTFLoader('database/gencode.v48lift37.basic.annotation.gtf.gz')
    ensembl.load()
    ensembl.filter_by_feature("transcript")
    ensembl.get_top_tag()
    ensembl.filter_top_gene_rank()
    bed_df = ensembl.get_pandas_bed()
    assert ensembl.df.filter(pl.col("gene_name") == "SHANK3").get_column("transcript_id").to_list()[0] == "ENST00000692848.2_3"
    assert ensembl.df.filter(pl.col("top_rank") == 999).filter(pl.col("gene_id") == "ENSG00000207813.1").get_column("gene_id")[0] == "ENSG00000207813.1"
    assert bed_df.loc[0, "start"] == 11425



