import pybedtools

def to_bed6(f):
    gene_id = f.attrs.get("gene_id", "NA")
    tx_id   = f.attrs.get("transcript_id", "NA")
    exon_no = f.attrs.get("exon_number", "NA")
    name = f"{gene_id}|{tx_id}|{exon_no}"

    return pybedtools.Interval(
        f.chrom,
        f.start,
        f.end,
        name=name,
        score="0",
        strand=f.strand
    )


def to_gene_id(f): 
    gene_id = f.attrs.get("gene_id", "NA")

    return pybedtools.Interval(
        f.chrom,
        f.start,
        f.end,
        name=gene_id,
        score="0",
        strand=f.strand
    )

def get_attr(attr_str):
    key_values = attr_str.strip().split(";")
    attr_dict = {}
    for key_value in key_values:
        key_value = key_value.strip()
        if " " not in key_value:
            continue
        key, value = key_value.split(" ", 1)
        key = key.strip()
        value = value.strip().replace('"', '')
        if key not in attr_dict and value:
            attr_dict[key] = value
        else:
            attr_dict[key] += ";"+value
    return attr_dict


def get_multi_tag(attr_str):
    """Return all GTF tag values as a semicolon-delimited string."""
    return get_attr(attr_str).get("tag", "NA")



def to_bed6_tx(f):
    gene_id = f.attrs.get("gene_id", "NA")
    tx_id   = f.attrs.get("transcript_id", "NA")
    tag = get_multi_tag(f[8])
    name = f"{gene_id}|{tx_id}|{tag}"
    return pybedtools.Interval(
        f.chrom,
        f.start,
        f.end,
        name=name,
        score="0",
        strand=f.strand
    )


def to_bed6_raw(line, name_keys=["gene_id", "transcript_id", "tag"], sep="|"):
    chrom, source, feature, start, end, score, strand, frame, attr = \
        line.split("\t")
    attr_dict = get_attr(attr)

    # Make name!
    name_list = []
    for name_key in name_keys:
        name_list.append( attr_dict.get(name_key, "NA") )

    name = sep.join(name_list)
    return pybedtools.Interval(
        chrom,
        int(start) -1,
        int(end),
        name=name,
        score="0",
        strand=strand
    )



#line = """chr1\tHAVANA\ttranscript\t11426\t14409\t.\t+\t.\tgene_id "ENSG00000290825.2_3"; transcript_id "ENST00000832828.1_1"; gene_type "lncRNA"; gene_name "DDX11L16"; transcript_type "lncRNA"; transcript_name "DDX11L16-264"; level 2; tag "basic"; tag "TAGENE"; remap_num_mappings 1; remap_status "full_contig"; remap_target_status "new";"""
#print(to_bed6_raw(line))
