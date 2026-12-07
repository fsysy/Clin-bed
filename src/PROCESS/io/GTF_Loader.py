from dataclasses import dataclass, field
from typing import Union
from pathlib import Path
import polars as pl
import pandas as pd


SELECTION_CLASS_SELECT = "MANE_Select"
SELECTION_CLASS_PLUS = "MANE_Plus_Clinical"
SELECTION_CLASS_CANONICAL = "canonical_fallback"
SELECTION_CLASS_UNRESOLVED = "unresolved_fallback"

SELECTION_TAG_RANKS = {
    "MANE_Select": 1,
    "MANE_Plus_Clinical": 2,
    "Ensembl_canonical": 3,
    "appris_principal_1": 4,
}

@dataclass
class GTFLoader:
    gtf_path:str #eg. 'database/gencode.v48lift37.basic.annotation.gtf.gz'
    gtf_cols:list[str] = field(
            init=False,
            default_factory=lambda: ["seqname", "source", "feature", "start", "end", "score", "strand", "frame", "attribute"]
            )
    df: pl.DataFrame = field(init=False)

    def load(self) -> None:
        """
        Read GTF and load into Polars DataFrame (self.df).
        """
        self.df = (
            pl.scan_csv(
                self.gtf_path,
                separator='\t',
                comment_prefix='#',
                has_header=False,
                new_columns=self.gtf_cols
            )
            .with_columns(
                pl.col("attribute").str.extract(r'gene_id "([^"]+)"', 1).str.split("_").list.get(0).alias("gene_id"),
                pl.col("attribute").str.extract(r'transcript_id "([^"]+)"', 1).alias("transcript_id"),
                pl.col("attribute").str.extract(r'gene_name "([^"]+)"', 1).alias("gene_name"),
                pl.col("attribute").str.extract(r'hgnc_id "([^"]+)"', 1).alias("hgnc_id"),

                pl.col("attribute")
                    .str.extract_all(r'tag "[^"]+"')
                    .list.eval(
                        pl.element()
                            .str.replace(r'^tag "', "")
                            .str.replace(r'"$', "")
                    )
                    .alias("tags")
            )
            .with_row_index("orig_index")
            .collect()
        )
        return
        
    def filter_by_tag(self, tag_name: str) -> None:
        """
        Filter rows where the tags list contains the given tag_name.
        """
        self.df = self.df.filter(pl.col("tags").list.contains(tag_name))
        return

    def filter_by_feature(self, feature_name: str, *, include_stop_codon: bool = True) -> None:
        """
        Filter rows by feature name.
        """
        if feature_name == "CDS" and include_stop_codon:
            from .coding_reference import coding_reference_rows

            source = self.df.filter(pl.col("feature").is_in(["CDS", "stop_codon"]))
            rows = coding_reference_rows(source.iter_rows(named=True), chrom_column="seqname", inclusive=True)
            self.df = pl.DataFrame(rows, schema=source.schema) if rows else source.head(0)
            # Merged/split annotation intervals must each have a unique coverage key.
            self.df = self.df.drop("orig_index").with_row_index("orig_index")
        else:
            self.df = self.df.filter(pl.col("feature") == feature_name)
        return

    def save_custom_bed6(self, output_path: Union[str, Path]) -> None:
        """
        Convert DataFrame to 6-column BED format and save to file.
        """
        bed_df = self.df.with_columns([
            (
                pl.col("gene_id").fill_null("NA") + "|" +
                pl.col("transcript_id").fill_null("NA") + "|" +
                pl.col("gene_name").fill_null("NA") + "|" +
                pl.col("tags").list.join(",").fill_null("no_tags")
            ).alias("custom_name")
        ]).select([
            pl.col("seqname").alias("chrom"),
            (pl.col("start") - 1).alias("chromStart"),
            pl.col("end").alias("chromEnd"),
            pl.col("custom_name").alias("name"),
            pl.lit(0).alias("score"),
            pl.col("strand")
        ])

        bed_df.write_csv(output_path, separator="\t", include_header=False)
        print(f"[OK] Custom BED6 file saved: {output_path}")

    def get_pandas_bed(self) -> pd.DataFrame:
        bed_df = (
                self.df.select([
                    pl.col("seqname").alias("chrom"),
                    (pl.col("start") - 1).alias("start"),
                    pl.col("end"),
                    pl.col("orig_index").cast(pl.String).alias("name"),
                    pl.lit(".").alias("score"),
                    pl.col("strand")
                ])
            .sort(["chrom", "start"])
            .to_pandas()
        )
        return bed_df

    def get_top_tag(
            self,
            order_dict=SELECTION_TAG_RANKS,
            ) -> None:
        """
        Find top-tier tag among tags.
        """
        payload = (
            self.df.select(pl.col("tags")).with_row_index("_idx")
            .explode("tags", empty_as_null=True)
            .with_columns(
                # 999 = default rank for unrecognized tags
                rank = pl.col("tags").replace_strict(order_dict, default=999).cast(pl.Int32)
            )
            .sort(["_idx", "rank", "tags"])
            .group_by("_idx", maintain_order=True)
            .agg([
                pl.col("tags").first().alias("top_tag"),
                pl.col("rank").first().alias("top_rank")
            ])
        )

        self.df = (
            self.df.with_row_index("_idx")
            .join(payload, on="_idx", how="left")
            .drop("_idx")
        )

    def annotate_selection_classes(self) -> pl.DataFrame:
        """Annotate transcript candidates with an explicit selection class.

        A transcript is clinically resolved only when it is the sole transcript
        at the best available priority for its ``gene_id``.  Ties, including
        rank-999 transcripts with no recognised priority tag, are retained and
        marked ``unresolved_fallback``; transcript ID order is used only to make
        output deterministic and never to manufacture a clinical representative.

        Returns the transcript-level candidate table and adds the same columns
        to ``self.df`` for downstream feature-level coverage calculations.
        """
        if "top_rank" not in self.df.columns or "top_tag" not in self.df.columns:
            self.get_top_tag()

        required = ["gene_id", "transcript_id", "top_tag", "top_rank"]
        missing = [column for column in required if column not in self.df.columns]
        if missing:
            raise ValueError(f"GTF data is missing selection columns: {missing}")

        transcript_df = (
            self.df
            .select([c for c in [
                "gene_id", "gene_name", "hgnc_id", "transcript_id",
                "top_tag", "top_rank", "tags",
            ] if c in self.df.columns])
            .unique(subset=["gene_id", "transcript_id"], maintain_order=True)
        )

        candidates: list[dict] = []
        for gene_key, gene_rows in transcript_df.group_by("gene_id", maintain_order=True):
            gene_id = gene_key[0] if isinstance(gene_key, tuple) else gene_key
            rows = gene_rows.sort("transcript_id").iter_rows(named=True)
            rows = list(rows)
            if not rows:
                continue
            best_rank = min(int(row["top_rank"] or 999) for row in rows)
            best_rows = [
                row for row in rows
                if int(row["top_rank"] or 999) == best_rank
            ]
            resolved = len(best_rows) == 1 and best_rank < 999
            if not resolved:
                selection_class = SELECTION_CLASS_UNRESOLVED
            elif best_rank == 1:
                selection_class = SELECTION_CLASS_SELECT
            elif best_rank == 2:
                selection_class = SELECTION_CLASS_PLUS
            else:
                selection_class = SELECTION_CLASS_CANONICAL

            best_ids = {row["transcript_id"] for row in best_rows}
            plus_rows = [
                row for row in rows
                if int(row["top_rank"] or 999) == 2
            ]
            # Plus Clinical is always retained as an alternative class when a
            # Select transcript exists, but it cannot become the primary.
            plus_resolved = len(plus_rows) == 1
            candidate_rows = list(best_rows)
            if best_rank == 1:
                candidate_rows.extend(
                    row for row in plus_rows
                    if row["transcript_id"] not in best_ids
                )
            for row in candidate_rows:
                row_rank = int(row["top_rank"] or 999)
                row_is_best = row["transcript_id"] in best_ids
                row_resolved = resolved if row_is_best else plus_resolved
                if row_is_best:
                    row_class = selection_class
                else:
                    row_class = SELECTION_CLASS_PLUS
                candidates.append({
                    "gene_id": gene_id,
                    "gene_name": row.get("gene_name"),
                    "hgnc_id": row.get("hgnc_id"),
                    "transcript_id": row["transcript_id"],
                    "top_tag": row.get("top_tag"),
                    "top_rank": row_rank,
                    "candidate_rank": best_rank if row_is_best else 2,
                    "selection_class": row_class,
                    "selection_resolved": row_resolved,
                    "is_selected": resolved and row_is_best,
                })

        candidate_df = pl.DataFrame(candidates) if candidates else pl.DataFrame(schema={
            "gene_id": pl.Utf8,
            "gene_name": pl.Utf8,
            "transcript_id": pl.Utf8,
            "top_tag": pl.Utf8,
            "top_rank": pl.Int64,
            "candidate_rank": pl.Int64,
            "selection_class": pl.Utf8,
            "selection_resolved": pl.Boolean,
            "is_selected": pl.Boolean,
        })

        self.df = (
            self.df
            .drop([c for c in [
                "selection_class", "selection_resolved", "is_selected",
                "candidate_rank",
            ] if c in self.df.columns])
            .join(
                candidate_df.select([
                    "gene_id", "transcript_id", "candidate_rank",
                    "selection_class", "selection_resolved", "is_selected",
                ]),
                on=["gene_id", "transcript_id"],
                how="left",
            )
        )
        return candidate_df

    def filter_top_gene_rank(self) -> None:
        """
        Filter to keep only top-tier genes.
        """
        if "selection_class" in self.df.columns:
            self.df = self.df.filter(pl.col("is_selected").is_true())
            return
        self.df = (
            self.df
                .sort("top_rank")
                .group_by("gene_id")
                .agg(
                    pl.all().first()
                )
        )

    def filter_clinical_trs(self) -> None:
        """Keep only the best transcript candidates for each gene.

        With selection annotations present this preserves every tied or
        untagged candidate as ``unresolved_fallback``.  The legacy rank-based
        behaviour remains available for callers that use this method before
        ``annotate_selection_classes``.
        """
        if "selection_class" in self.df.columns:
            self.df = (
                self.df
                .filter(pl.col("selection_class").is_not_null())
                .sort(["gene_id", "transcript_id", "orig_index"])
            )
            return
        self.df = self.df.filter(
            (pl.col("top_rank") <= 2) |
            (pl.col("top_rank") == pl.col("top_rank").min().over("gene_id"))
        )


if __name__ == "__main__":
    ensembl = GTFLoader('database/gencode.v48lift37.basic.annotation.gtf.gz')
    ensembl.load()
    ensembl.filter_by_feature("transcript")
    ensembl.get_top_tag()
    ensembl.annotate_selection_classes()
    ensembl.filter_clinical_trs()
    print(ensembl.df)

    #print( ensembl.get_pandas_bed() )
    #print(ensembl.df)
    #print(ensembl.df.filter(pl.col("gene_name") == "SHANK3").get_column("transcript_id").to_list()[0])
    #print(ensembl.df.filter(pl.col("top_rank") == 999).head())
    """
    # SHANK1 MANE_SELECT TR: ENST00000293441.6_8
    # SHANK3 MANE_SELECT TR: ENST00000692848.2_3
    cds_ensembl = GTFLoader('database/gencode.v48lift37.basic.annotation.gtf.gz')
    cds_ensembl.load()
    cds_ensembl.filter_by_feature("CDS")
    a=cds_ensembl.df.filter(pl.col("transcript_id") == "ENST00000692848.2_3")
    ( a.select("seqname", "feature", "start", "end", "tags")
        .with_columns(
        pl.col("tags").list.join(separator=", ")
        )
    ).write_csv("tmp/SHANK3.tsv", separator="\t", include_header=False)
    """
    
