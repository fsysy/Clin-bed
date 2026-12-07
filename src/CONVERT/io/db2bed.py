import warnings
from src.CONVERT.io.file_checker import file_exists

warnings.warn(
    "src.CONVERT.io.db2bed is deprecated and will be removed in a future release.",
    DeprecationWarning,
    stacklevel=2,
)


def db2bed(input_db, output_bed, feature_type):
    if file_exists(output_bed):
        print("output_bed is already exists")
        return output_bed
    if not file_exists(input_db):
        raise ValueError(f"no db file: {input_db}")

    with open(output_bed, "w") as out:
        features = input_db.features_of_type(feature_type)
        for i, cds in enumerate(features, 1):
            gene_id = cds.attributes.get("gene_id", ["NA"])[0]
            tx_id   = cds.attributes.get("transcript_id", ["NA"])[0]
            exon_no = cds.attributes.get("exon_number", ["NA"])[0]
            name = f"{gene_id}|{tx_id}|{exon_no}"
            out.write(
                f"{cds.chrom}\t{cds.start-1}\t{cds.end}\t{name}\t0\t{cds.strand}\n"
            )
    return output_bed
