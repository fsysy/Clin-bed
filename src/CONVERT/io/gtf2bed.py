import warnings
import pybedtools
from src.CONVERT.io.file_checker import file_exists, open_maybe_gz
from src.CONVERT.core.interval import to_bed6, to_bed6_raw, to_gene_id

warnings.warn(
    "src.CONVERT.io.gtf2bed is deprecated and will be removed in a future release. "
    "Use GTFLoader or modern BED processing pipelines instead.",
    DeprecationWarning,
    stacklevel=2,
)

def load_bed(input_bed, to_df=False):
    if not file_exists(input_bed):
        raise ValueError(f"{input_bed} is not exists")
    output_pybed = pybedtools.BedTool(input_bed)

    if to_df:
        return output_pybed.to_dataframe()
    else:
        return output_pybed


def convert(
        input_gtf, 
        method="pybedtools",
        feature_type="CDS",
        rename_method="to_bed6",
        output_bed=None,
        to_df=False,
    ):
    """Convert GTF features to BED6 format using gene|tx|exon definitions."""

    rename_method_dict = {
            "to_bed6": to_bed6,
            "to_gene_id": to_gene_id,
    }
    if not file_exists(input_gtf):
        raise ValueError(f"{input_gtf} is not exists")

    if output_bed is not None:
        if file_exists(output_bed):
            print(f"{output_bed} is already exists")
            return load_bed(output_bed, to_df)

    if (feature_type is not None and (
            (not isinstance(feature_type, str)) or 
            (feature_type not in ['CDS', 'exon', 'transcript', 'gene'])
            )):
        raise ValueError(
        f"""Feature type should be \n
        None, CDS, exon, transcript or gene. \n
        Your input is: {feature_type}
        """)
    ALLOWED_METHODS = ["pybedtools", "raw_converter"]
    RAW_CONVETER = {
            "raw_converter": to_bed6_raw
            }
    if method not in ALLOWED_METHODS:
        raise ValueError(f"method should be {', '.join(ALLOWED_METHODS)}!!! Yours: {method}")
    

    # GTF Load and feature extraction
    if method == "pybedtools":
        gtf = pybedtools.BedTool(input_gtf)
        if feature_type is not None:
            gtf = gtf.filter(lambda x: x[2] == feature_type)
    else:
        converter = RAW_CONVETER[method]
        gtf = pybedtools.BedTool(raw_converter(input_gtf, feature=feature_type, converter=converter))

    # Rename step
    if rename_method is not None:
        if rename_method not in rename_method_dict:
            raise ValueError(f"{rename_method} is not defined")
        rename_f = rename_method_dict[rename_method]
        gtf = gtf.each(rename_f)

    # Sort step
    gtf = gtf.sort()

    # Bed file saving
    if output_bed is not None:
        gtf.saveas(output_bed)

    # function output
    if to_df:
        return gtf.to_dataframe()
    else:
        return gtf



def raw_converter(
        input_gtf, 
        feature = "transcripts",
        converter = to_bed6_raw):
    """Handle multi-tag GTF entries that bedtools cannot process due to dict-style parsing."""
    with open_maybe_gz(input_gtf) as f_in:
        for line in f_in:
            if line.startswith("#"):
                continue
            line = line.rstrip()
            taps = line.split("\t")
            if feature is not None and (len(taps) < 3 or taps[2] != feature):
                continue
            # interval is pybedtools.Interval format!
            interval = converter(line)
            yield interval


"""
def raw_converter_gene(
        input_gtf,
        feature = "CDS",
        tag =  "MANE Select",
        converter = to_gene_raw
        ):
    with open_maybe_gz(input_gtf) as f_in:
        for line in f_in:
            if line.startswith("#"): continue
            line = line.rstrip()
            taps = line.split("\t")
            if feature is not None and \
                (len(taps) < 3 or (feature_here := taps[2]) != feature): continue
            # edit from here
            # interval is pybedtools.Interval format!
            interval = converter(line)
            yield interval
"""


if __name__ == "__main__":
    # for testing and simple how to use!
    bed = convert(
            "database/gencode.v48lift37.basic.annotation.gtf.gz",
            method="raw_converter",
            feature_type="transcript",
            rename_method=None,
            output_bed="database/gencode.v48lift37.basic.annotation.transcript.bed",
            to_df=True
            )
    print(bed)
    bed = convert(
            "database/gencode.v48lift37.basic.annotation.gtf.gz",
            feature_type="CDS")
    print(bed)
    bed = convert(
            "database/gencode.v48lift37.basic.annotation.gtf.gz",
            feature_type="exon",
            to_df = True)
    print(bed)
