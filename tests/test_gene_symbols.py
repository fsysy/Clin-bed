"""Tests for HGNC gene-symbol normalization."""

import polars as pl

from src.REPORT.gene_symbols import _build_hgnc_alias_map, canonicalize_gene_symbols


def test_alias_map_skips_ambiguous_and_current_symbols() -> None:
    rows = [
        {"symbol": "NEW1", "prev_symbol": "OLD1|SHARED", "alias_symbol": "ALIAS1"},
        {"symbol": "NEW2", "prev_symbol": "SHARED", "alias_symbol": "NEW1"},
    ]

    aliases = _build_hgnc_alias_map(rows)

    assert aliases["OLD1"] == "NEW1"
    assert aliases["ALIAS1"] == "NEW1"
    assert "SHARED" not in aliases
    assert "NEW1" not in aliases


def test_canonicalize_gene_symbols_preserves_unknowns() -> None:
    source = pl.DataFrame({"GENE": ["OLD1", "CURRENT", "UNKNOWN"]})

    result = canonicalize_gene_symbols(
        source,
        "GENE",
        {"OLD1": "CURRENT"},
    )

    assert result["GENE"].to_list() == ["CURRENT", "CURRENT", "UNKNOWN"]
