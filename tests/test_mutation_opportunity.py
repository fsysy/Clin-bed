import math

from src.REPORT.mutation_opportunity import (
    BedIndex,
    CodingSNV,
    RouletteRate,
    aggregate_opportunity,
    classify_coding_substitution,
    enumerate_coding_snvs,
)


def test_classify_stop_gained_and_missense():
    consequence, aa_ref, aa_alt = classify_coding_substitution("AAA", 0, "T")
    assert consequence == "stop_gained"
    assert aa_ref == "K"
    assert aa_alt == "*"

    consequence, aa_ref, aa_alt = classify_coding_substitution("AAA", 1, "C")
    assert consequence == "missense"
    assert aa_ref == "K"
    assert aa_alt == "T"


def test_enumerate_negative_strand_uses_genomic_alleles():
    variants = list(
        enumerate_coding_snvs(
            gene="TEST",
            transcript_id="ENST_TEST",
            chromosome="1",
            strand="-",
            coding_sequence="ATGAAA",
            genomic_positions=[6, 5, 4, 3, 2, 1],
        )
    )
    stop = [
        variant
        for variant in variants
        if variant.position == 3
        and variant.genomic_ref == "T"
        and variant.genomic_alt == "A"
    ]
    assert len(stop) == 1
    assert stop[0].coding_ref == "A"
    assert stop[0].coding_alt == "T"
    assert stop[0].consequence == "stop_gained"


def test_bed_index_uses_bed_half_open_coordinates(tmp_path):
    bed = tmp_path / "panel.bed"
    bed.write_text("chr1\t9\t20\n1\t30\t40\n", encoding="utf-8")
    index = BedIndex.from_path(bed)

    assert index.contains("1", 10)
    assert index.contains("chr1", 20)
    assert not index.contains("1", 21)
    assert index.contains("1", 31)
    assert not index.contains("1", 41)


def test_aggregate_opportunity_weights_gap_by_roulette_rate(tmp_path):
    bed = tmp_path / "panel.bed"
    bed.write_text("1\t9\t10\n", encoding="utf-8")
    bed_index = BedIndex.from_path(bed)

    variants = [
        CodingSNV(
            gene="TEST",
            transcript_id="T1",
            chromosome="1",
            position=10,
            genomic_ref="A",
            genomic_alt="T",
            coding_ref="A",
            coding_alt="T",
            codon_ref="AAA",
            codon_alt="TAA",
            amino_acid_ref="K",
            amino_acid_alt="*",
            consequence="stop_gained",
            strand="+",
        ),
        CodingSNV(
            gene="TEST",
            transcript_id="T1",
            chromosome="1",
            position=11,
            genomic_ref="A",
            genomic_alt="T",
            coding_ref="A",
            coding_alt="T",
            codon_ref="AAA",
            codon_alt="TAA",
            amino_acid_ref="K",
            amino_acid_alt="*",
            consequence="stop_gained",
            strand="+",
        ),
    ]
    rates = {
        ("1", 10, "A", "T"): RouletteRate(1.0, "high", "AR"),
        ("1", 11, "A", "T"): RouletteRate(3.0, "high", "AR"),
    }

    summary, detail = aggregate_opportunity(
        variants,
        rates,
        bed_index,
        consequences=("stop_gained",),
    )
    row = summary[0]
    assert row["candidate_snv_count"] == 2
    assert row["gap_candidate_count"] == 1
    assert row["annotated_snv_count"] == 2
    assert math.isclose(row["gap_candidate_fraction"], 0.5)
    assert math.isclose(row["gap_opportunity_fraction"], 0.75)
    assert [item["in_gap"] for item in detail] == [False, True]
