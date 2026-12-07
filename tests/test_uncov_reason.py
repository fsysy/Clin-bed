"""uncov_reason module unit tests."""

import polars as pl

from src.REPORT.uncov_reason import (
    _parse_mc_types,
    assign_uncov_reasons,
    classify_single_variant,
    make_reason_pie_chart,
    summarize_uncov_reasons,
    gene_uncov_reason_summary,
)


class TestParseMcTypes:
    def test_normal(self) -> None:
        result = _parse_mc_types("SO:0001583|missense_variant,SO:0001627|intron_variant")
        assert result == ["missense_variant", "intron_variant"]

    def test_empty(self) -> None:
        assert _parse_mc_types("") == []
        assert _parse_mc_types(".") == []

    def test_no_pipe(self) -> None:
        assert _parse_mc_types("missense_variant") == ["missense_variant"]


class TestClassifySingleVariant:
    def test_intronic(self) -> None:
        code, detail = classify_single_variant(
            mc="SO:0001627|intron_variant",
            dist_nearest_exon=None,
            exon_number=None,
            gene="BRCA1",
            mane_gene_set={"BRCA1"},
        )
        assert code == "INTRONIC"

    def test_utr(self) -> None:
        code, _ = classify_single_variant(
            mc="SO:0001623|5_prime_UTR_variant",
            dist_nearest_exon=None,
            exon_number=None,
            gene="TP53",
            mane_gene_set={"TP53"},
        )
        assert code == "UTR"

    def test_no_mane_tr(self) -> None:
        code, _ = classify_single_variant(
            mc="SO:0001583|missense_variant",
            dist_nearest_exon=None,
            exon_number=None,
            gene="FAKE_GENE",
            mane_gene_set={"BRCA1", "TP53"},
        )
        assert code == "NO_MANE_TR"

    def test_distal_cds(self) -> None:
        code, _ = classify_single_variant(
            mc="SO:0001583|missense_variant",
            dist_nearest_exon=50,
            exon_number=None,
            gene="BRCA1",
            mane_gene_set={"BRCA1"},
        )
        assert code == "DISTAL_CDS_50bp"

    def test_panel_gap(self) -> None:
        code, _ = classify_single_variant(
            mc="SO:0001583|missense_variant",
            dist_nearest_exon=0,
            exon_number="3",
            gene="BRCA1",
            mane_gene_set={"BRCA1"},
        )
        assert code == "PANEL_GAP"


class TestAssignUncovReasons:
    def test_basic(self) -> None:
        df = pl.DataFrame({
            "GENE": ["BRCA1", "TP53", "FAKE"],
            "covered": [True, False, False],
            "MC": [".", "SO:0001627|intron_variant", "SO:0001583|missense_variant"],
        })
        result = assign_uncov_reasons(df, mane_gene_set={"BRCA1", "TP53"})
        assert "uncov_reason" in result.columns
        assert "uncov_detail" in result.columns
        reasons = result["uncov_reason"].to_list()
        assert reasons[0] == ""
        assert reasons[1] == "INTRONIC"
        assert reasons[2] == "NO_MANE_TR"

    def test_empty_df(self) -> None:
        df = pl.DataFrame(schema={
            "GENE": pl.Utf8, "covered": pl.Boolean, "MC": pl.Utf8,
        })
        result = assign_uncov_reasons(df, mane_gene_set=set())
        assert result.is_empty()
        assert "uncov_reason" in result.columns


class TestSummarizeUncovReasons:
    def test_basic(self) -> None:
        df = pl.DataFrame({
            "uncov_reason": ["INTRONIC", "INTRONIC", "UTR", "", "PANEL_GAP"],
        })
        summary = summarize_uncov_reasons(df)
        assert summary.height == 3
        top = summary.row(0, named=True)
        assert top["reason"] == "INTRONIC"
        assert top["count"] == 2

    def test_distal_grouped(self) -> None:
        df = pl.DataFrame({
            "uncov_reason": ["DISTAL_CDS_10bp", "DISTAL_CDS_50bp", "INTRONIC"],
        })
        summary = summarize_uncov_reasons(df)
        distal = summary.filter(pl.col("reason") == "DISTAL_CDS")
        assert distal["count"].item() == 2

    def test_empty(self) -> None:
        df = pl.DataFrame(schema={"uncov_reason": pl.Utf8})
        assert summarize_uncov_reasons(df).is_empty()

    def test_all_covered(self) -> None:
        df = pl.DataFrame({"uncov_reason": ["", "", ""]})
        assert summarize_uncov_reasons(df).is_empty()


class TestGeneUncovReasonSummary:
    def test_basic(self) -> None:
        df = pl.DataFrame({
            "GENE": ["BRCA1", "BRCA1", "TP53"],
            "uncov_reason": ["INTRONIC", "UTR", "PANEL_GAP"],
        })
        result = gene_uncov_reason_summary(df)
        assert result.height == 2

    def test_empty(self) -> None:
        df = pl.DataFrame(schema={"GENE": pl.Utf8, "uncov_reason": pl.Utf8})
        result = gene_uncov_reason_summary(df)
        assert result.is_empty()


class TestMakeReasonPieChart:
    def test_returns_base64_for_valid_data(self) -> None:
        summary_df = pl.DataFrame({
            "reason": ["INTRONIC", "UTR", "PANEL_GAP"],
            "count": [100, 50, 20],
            "percentage": [58.8, 29.4, 11.8],
        })
        result = make_reason_pie_chart(summary_df)
        assert isinstance(result, str)
        assert len(result) > 100

    def test_empty_returns_empty_string(self) -> None:
        empty = pl.DataFrame(schema={
            "reason": pl.Utf8, "count": pl.UInt32, "percentage": pl.Float64,
        })
        assert make_reason_pie_chart(empty) == ""

    def test_single_category(self) -> None:
        summary_df = pl.DataFrame({
            "reason": ["INTRONIC"],
            "count": [500],
            "percentage": [100.0],
        })
        result = make_reason_pie_chart(summary_df)
        assert isinstance(result, str)
        assert len(result) > 100

    def test_all_known_categories(self) -> None:
        summary_df = pl.DataFrame({
            "reason": [
                "INTRONIC", "UTR", "NON_CODING", "UPSTREAM",
                "DOWNSTREAM", "NO_MANE_TR", "DISTAL_CDS", "PANEL_GAP",
            ],
            "count": [100, 80, 60, 40, 30, 20, 15, 10],
            "percentage": [28.2, 22.5, 16.9, 11.3, 8.5, 5.6, 4.2, 2.8],
        })
        result = make_reason_pie_chart(summary_df)
        assert isinstance(result, str)
        assert len(result) > 100

    def test_unknown_category(self) -> None:
        summary_df = pl.DataFrame({
            "reason": ["UNKNOWN_REASON"],
            "count": [10],
            "percentage": [100.0],
        })
        result = make_reason_pie_chart(summary_df)
        assert isinstance(result, str)
        assert len(result) > 100
