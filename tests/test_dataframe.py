from src.PROCESS.core.dataframe import tag_arrange

def test_tag_arrange():
    import pandas as pd
    df = pd.DataFrame({
        "gene": ["GENE1", "GENE2"],
        "tx": ["TX1", "TX2"],
        "tags": ["RNA_Seq_supported_partial;basic;Ensembl_canonical;GENCODE_Primary;MANE_Select;CCDS", "basic;appris_principal_1"]
    })
    tag_df = tag_arrange(df, tag_column="tags")
    """
    gene   tx  MANE_Select  Ensembl_canonical  GENCODE_Primary  appris_principal_lv   CCDS  RNA_Seq_supported_partial  basic
0  GENE1  TX1         True               True             True                  NaN   True                       True   True
1  GENE2  TX2        False              False            False                  1.0  False                      False   True
    """
    assert bool(tag_df.loc[0, "MANE_Select"])
    assert not bool(tag_df.loc[1, "Ensembl_canonical"])
