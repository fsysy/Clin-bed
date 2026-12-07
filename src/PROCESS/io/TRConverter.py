from dataclasses import dataclass, field
from src.CONFIG.loader import CONFIG, get_from_name
import polars as pl


@dataclass
class TRConverter:
    genome_build: str
    split_underbar: bool = True
    tr_df: pl.DataFrame = field(init=False)

    def load_TR(self) -> None:
        """
        Load transcript conversion table from transcript meta information.
        """
        if self.genome_build not in ["grch37", "grch38"]:
            raise ValueError("genomebuild should be grch37 or grch38")
        gtf_name = "gencode_v48lift37meta" if self.genome_build == "grch37" else "gencode_v48meta"
        gtf_url = get_from_name(CONFIG, "datasets", gtf_name)["path"]
        self.tr_df = pl.read_csv(
                gtf_url, separator="\t", 
                has_header=False, new_columns=["ensembl_tr", "ncbi_tr", "ncbi_p"])
        return

    def ensembl2ncbi(self, ensem_tr_id: str, protein: bool = False) -> None:
        """
        Convert Ensembl transcript ID to NCBI ID.
        """
        if self.tr_df is None:
            raise ValueError("self.tr_df is not defiend. use self.load_tr() method")
        if self.split_underbar:
            ensem_tr_id = ensem_tr_id.split("_")[0]
        return_column="ncbi_p" if protein else "ncbi_tr"
        ncbi_tr = (self.tr_df.filter( pl.col("ensembl_tr") == ensem_tr_id )
                       .select(return_column).unique().to_series().to_list())
        return ncbi_tr

    def ncbi2ensembl(self, ncbi_id: str, protein: bool = False) -> None:
        """
        Convert NCBI ID to Ensembl transcript ID.
        """
        if self.tr_df is None:
            raise ValueError("self.tr_df is not defiend. use self.load_tr() method")
        from_column = "ncbi_p" if protein else "ncbi_tr"
        ncbi = (self.tr_df.filter( pl.col(from_column) == ncbi_id )
                    .select("ensembl_tr").unique().to_series().to_list())
        return ncbi

    def convert_ncbi_tr(
            self,
            input_df: pl.DataFrame=field(init=False),
            ensembl_column: str="transcript_id"
            ) -> pl.DataFrame:
        """
        Replace Ensembl transcript IDs with NCBI transcript IDs in input_df.
        Result may be list[str] due to possible multiple matches.
        """
        if self.tr_df is None:
            raise ValueError("self.tr_df is not defiend. use self.load_tr() method")
        if self.split_underbar:
            match_key = pl.col("transcript_id").str.extract(r"^([^_]+)")
        else:
            match_key = pl.col("transcript_id")

        ensembl2ncbi_grouped = self.tr_df.group_by("ensembl_tr").agg(pl.col("ncbi_tr"))
        result_df = (
                input_df
                .with_columns(
                    # Strip version suffix (_N) from Ensembl transcript IDs
                    match_key = match_key
                    )
                .join(
                    ensembl2ncbi_grouped,
                    left_on="match_key",
                    right_on="ensembl_tr",
                    how="left"
                    )
                .drop("match_key")
                )
        return result_df




if __name__ == "__main__":
    trconverter = TRConverter("grch37")
    trconverter.load_TR()
    print( trconverter.ensembl2ncbi("ENST00000469289.1") )   # ['NR_036051.1', 'NR_036268.1', 'NR_036266.1', 'NR_036267.1']
    print( trconverter.ensembl2ncbi("ENST00000711286.1", protein=True) ) # ['NP_002177.2']
    print( trconverter.ncbi2ensembl("NR_036267.1") ) # ['ENST00000469289.1', 'ENST00000422679.1']


