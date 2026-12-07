import pandas as pd

def tag_arrange(
        df: pd.DataFrame, 
        tag_column: str="tags"
        ) -> pd.Series:
    """
    Given a DataFrame extracted from Ensembl GTF: the tag column is semicolon-joined;
    expand it into a DataFrame where each tag becomes a boolean column.
    """
    all_tags = set()
    df[tag_column].str.split(";").apply(all_tags.update)

    for t in all_tags:
        if t.startswith("appris_principal_"):
            continue
        df[t] = df[tag_column].str.contains(t).astype(bool)

    df["appris_principal_lv"] = df[tag_column].str.extract(r"appris_principal_(\d+)").astype(float)

    fixed_cols = ["gene", "tx", "MANE_Select", "MANE_Plus_Clinical", "Ensembl_canonical", "GENCODE_Primary", "appris_principal_lv", "CCDS"]
    ban_cols = [tag_column]
    other_cols = [c for c in df.columns if c not in fixed_cols and c not in ban_cols]
    total_cols = [c for c in fixed_cols if c in df.columns] + other_cols
    return df[total_cols]

if __name__ == "__main__":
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
    print(bool(tag_df.loc[0, "MANE_Select"]))
    print(not bool(tag_df.loc[1, "Ensembl_canonical"]))
