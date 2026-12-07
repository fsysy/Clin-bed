"""Shared annotated CDS-plus-stop coordinate union policy."""

from collections import defaultdict

CDS_REFERENCE_VERSION = "cds-union-annotated-stop-v1"


def coding_reference_rows(rows, *, chrom_column="chrom", inclusive=False):
    """Union CDS and actual stop annotations within each coding transcript.

    No strand-based coordinate arithmetic or synthetic three-base extension is
    used. A split stop stays split across introns. Stop-only transcripts are
    excluded; missing stop annotations leave the original CDS unchanged.
    """
    groups = defaultdict(list)
    coding = set()
    for row in rows:
        key = (row["gene_id"], row["transcript_id"], row[chrom_column], row["strand"])
        groups[key].append(row)
        if row["feature"] == "CDS":
            coding.add(key)
    result = []
    for key, group in groups.items():
        if key not in coding:
            continue
        merged = []
        for row in sorted(group, key=lambda r: (r["start"], r["end"])):
            if merged and row["start"] <= merged[-1]["end"] + int(inclusive):
                previous = merged[-1]
                start, end = previous["start"], max(previous["end"], row["end"])
                if previous["feature"] == "stop_codon" and row["feature"] == "CDS":
                    previous.update(row)
                previous.update(start=start, end=end)
            else:
                merged.append(dict(row))
        for row in merged:
            row["feature"] = "CDS"
        result.extend(merged)
    return result
