from src.PROCESS.io.GTF_Loader import GTFLoader
from src.PROCESS.io.TRConverter import TRConverter
from src.CONFIG.loader import CONFIG, get_from_name
from pybedtools import BedTool
from pathlib import Path
from typing import Union
import polars as pl
from dataclasses import dataclass, field
import matplotlib.pyplot as plt

@dataclass
class Coverage:
    genome_build: str
    feature: str
    user_bed_path: Union[str, Path] = field(init=False)
    gtf: GTFLoader = field(init=False)
    trconverter: TRConverter = field(init=False)
    bed_df: pl.DataFrame = field(init=False)
    cov_df: pl.DataFrame = field(init=False)
    noncovered_df: pl.DataFrame = field(init=False)
    covered_df: pl.DataFrame = field(init=False)

    def load(self) -> None:
        """
        Load GTF automatically based on CONFIG settings and genome build.
        """
        if self.genome_build not in ["grch37", "grch38"]:
            raise ValueError("genomebuild should be grch37 or grch38")
        if self.feature not in ["CDS", "exon", "transcript"]:
            raise ValueError("feature should be CDS, exon, transcript")
        gtf_name = "genecode_v48lift37" if self.genome_build == "grch37" else "genecode_v48"
        gtf_url = get_from_name(CONFIG, "datasets", gtf_name)["path"]
        GTF = GTFLoader(gtf_url)
        GTF.load()
        GTF.filter_by_feature(self.feature)
        GTF.get_top_tag()
        GTF.annotate_selection_classes()
        GTF.filter_clinical_trs()
        self.gtf = GTF
        trconverter = TRConverter(self.genome_build)
        trconverter.load_TR()
        self.trconverter = trconverter
        """
        assert trconverter.ensembl2ncbi("ENST00000469289.1")[0] in ['NR_036051.1', 'NR_036268.1', 'NR_036266.1', 'NR_036267.1']
        assert trconverter.ensembl2ncbi("ENST00000711286.1", protein=True)[0] in  ['NP_002177.2']
        assert trconverter.ncbi2ensembl("NR_036267.1")[0] in ['ENST00000469289.1', 'ENST00000422679.1']
        """

    def get_coverage(self, user_bed_path) -> None:
        """
        Compute coverage between GTF content and user BED.
        """
        user_bed_path = Path(user_bed_path)
        gtf_bed_df = self.gtf.get_pandas_bed()
        gtf_pybed = BedTool.from_dataframe(gtf_bed_df)
        user_pybed = BedTool(user_bed_path)
        raw_bed = pl.read_csv(
                user_bed_path, separator="\t", 
                has_header=False, infer_schema_length=1000
                )
        num_cols = len(raw_bed.columns)
        if num_cols >= 4:
            bed_df = raw_bed.select([
                pl.col(raw_bed.columns[0]).alias("chrom"),
                pl.col(raw_bed.columns[1]).alias("start"),
                pl.col(raw_bed.columns[2]).alias("end"),
                pl.col(raw_bed.columns[3]).alias("name"),
                ])
        elif num_cols == 3:
            bed_df = raw_bed.select([
                pl.col(raw_bed.columns[0]).alias("chrom"),
                pl.col(raw_bed.columns[1]).alias("start"),
                pl.col(raw_bed.columns[2]).alias("end"),
                ]).with_columns(pl.lit(".").alias("name"))
        else:
            raise ValueError("At least 3 columns should be prepaired in a bed input.")

        bed_df = bed_df.with_columns([
            pl.col("chrom").cast(pl.Utf8),
            pl.col("start").cast(pl.Int64),
            pl.col("end").cast(pl.Int64),
            pl.col("name").cast(pl.Utf8),
        ])

        cov_df = (
                gtf_pybed.coverage(user_pybed)
                         .to_dataframe(names=[
                             "chrom", "start", "end", "orig_index", "score", "strand",
                             "count", "covered_bp", "total_len", "fraction"
                             ]))

        self.user_bed_path = user_bed_path
        self.gtf_bed_df = gtf_bed_df
        self.bed_df = bed_df
        self.cov_df = pl.from_pandas(cov_df)

    def merge_cov_with_gtf(self) -> None:
        """
        Merge coverage_df with GTF.
        """
        if self.cov_df is None:
            raise ValueError("cov_df is not defined yet. use 'get_coverage' method")
        if self.gtf is None:
            raise ValueError("gtf is not defined yet. use 'load_gtf' method")

        cov_pl = self.cov_df.select(["orig_index", "count", "fraction"])
        cov_gtf_df = self.gtf.df.join(
                cov_pl.with_columns(pl.col("orig_index").cast(pl.UInt32)),
                on="orig_index",
                how="left")
        self.cov_df = cov_gtf_df

    def filter_non_cov_gene(self) -> None:
        """
        Filter out genes with zero coverage.
        """
        self.noncovered_df = self.cov_df.filter(
            pl.col("fraction").max().over("gene_id") == 0
        )

        self.covered_df = self.cov_df.filter(
            pl.col("fraction").max().over("gene_id") > 0
        )

    def add_ncbi_tr(self) -> None:
        """
        Add NCBI transcript IDs matching Ensembl transcript IDs.
        """
        if self.covered_df is None:
            raise ValueError("covered_df is not defined yet. use 'filter_non_cov_gene' method")
        self.covered_df = self.trconverter.convert_ncbi_tr( self.covered_df )

    def report(self) -> None:
        """
        Generate coverage report.
        """
        #print(self.noncovered_df)
        #print(self.covered_df)

        if self.covered_df is None:
            raise ValueError("covered_df is not defined yet. use 'filter_non_cov_gene' method")
        if "ncbi_tr" not in self.covered_df.columns:
            raise ValueError("ncbi_tr column is not in  covered_df. 'use add_ncbi_tr' method")

        noncovered_genes = (
            self.noncovered_df
            .select(["gene_id", "gene_name", "transcript_id", "top_tag", "hgnc_id"])
            .unique(subset=["gene_id"])
        )

        num_noncovered = noncovered_genes.height
        covered_genes = (
            self.covered_df
                .select(["gene_id", "gene_name", "transcript_id", "top_tag", "hgnc_id"])
                .unique(subset=["gene_id"])
                )
        num_covered = covered_genes.height




        print("=== Non-covered Genes Report ===")
        print(f"Total Unique Non-covered Genes: {num_noncovered}")
        #print(noncovered_genes)
        ################################################################################
        ##                        Bed Profile Graph                                    #
        ################################################################################
        result = self.bed_df.with_columns(
            (pl.col("end") - pl.col("start")).alias("length")
            )
        lengths = result.select(pl.col("length")).to_series()
        q1 = lengths.quantile(0.25)
        q3 = lengths.quantile(0.75)
        iqr = q3 - q1
        upper_bound = q3 + (1.5 * iqr)  # Tukey fence for outlier detection
        filtered_lengths = lengths.filter(lengths <= upper_bound)
        plt.figure(figsize=(10, 6))
        plt.hist(filtered_lengths, bins=50, color='skyblue', edgecolor='black')
        plt.axvline(upper_bound, color='red', linestyle='dashed', linewidth=1, label=f'Outlier Boundary ({upper_bound:.0f}bp)')
        plt.title("Distribution of BED Region Lengths (Outliers Removed)")
        plt.xlabel("Length (bp)")
        plt.ylabel("Frequency")
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        plt.savefig("length.png")


        ###############################################################################
        ##                       Bed Profile (Total Size)                             #
        ###############################################################################
        print(f"total size is {lengths.sum()}")
        

        ###############################################################################
        ##                       Coverage Profile                                     #
        ###############################################################################
        print(f"Covered Gene Count: {num_covered}")
        

        ###############################################################################
        ##                       Cover Profile                                        #
        ###############################################################################
        simple_covered_df = self.covered_df.select(["gene_id", "gene_name", "hgnc_id", "transcript_id", "ncbi_tr", "fraction", "top_rank", "top_tag"])
        full_covered_df = simple_covered_df.filter(pl.col("fraction") == 1.0)
        partial_covered_df = simple_covered_df.filter( (pl.col("fraction") < 1) & (pl.col("fraction")>0) )
        uncovered_df = simple_covered_df.filter(pl.col("fraction") == 0)
        print(full_covered_df)
        print(partial_covered_df)
        print(uncovered_df)
        print(self.covered_df.filter( pl.col("top_rank") <=2 ))

        representative_df = simple_covered_df.sort(
                    by=["gene_id", "top_rank"],
                    descending=[False, True]
                ).unique(subset=["gene_id"], keep="first")
        mane_cp_df = simple_covered_df.filter(
                pl.col("top_rank") == 2
                ).unique(subset=["gene_id"], keep="first")
        representative_cds_df = simple_covered_df.join(
                representative_df.select(["gene_id", "transcript_id"]), 
                on=["gene_id", "transcript_id"],
                how="inner")
        mane_cp_cds_df = simple_covered_df.join(
                mane_cp_df.select(["gene_id", "transcript_id"]),
                on=["gene_id", "transcript_id"],
                how="inner")

        print(representative_df)
        print(mane_cp_df)
        print(representative_cds_df)
        print(mane_cp_cds_df)
        """
        covered_gene_representitive_transcripts
        missing_exons
        """










def main():
    coverage = Coverage("grch37", "CDS")
    coverage.load()
    coverage.get_coverage("/tmp/tmp.bed")
    coverage.merge_cov_with_gtf()
    coverage.filter_non_cov_gene()
    coverage.add_ncbi_tr()
    coverage.report()

if __name__ == "__main__":
    """
    ['orig_index', 'seqname', 'source', 'feature', 'start', 
    'end', 'score', 'strand', 'frame', 'attribute', 'gene_id', 
    'transcript_id', 'gene_name', 'hgnc_id', 'tags', 'top_tag', 'top_rank']
    Match transcripts by hgnc_id for CDS (or Exon).
    If no match, fall back to gene_name.
    """

    main()
    
