from __future__ import annotations

import polars as pl

from src.REPORT.clinvar_scope import (
    STATUS_MANE_OUT_OF_SCOPE,
    STATUS_NO_GENE,
    STATUS_NON_MANE,
    STATUS_SCOPE,
    classify_clinvar_records,
    compute_global_and_scope_clinvar_stats,
)


def _records() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "GENE": ["A", "B", "A", "", "X"],
            "GENEINFO": ["A:1", "B:2", "A:1|C:3", "", "X:9"],
            "CLNREVSTAT": [
                "criteria_provided,_single_submitter",
                "criteria_provided,_multiple_submitters,_no_conflicts",
                "practice_guideline",
                "criteria_provided,_multiple_submitters,_no_conflicts",
                "reviewed_by_expert_panel",
            ],
            "covered": [True, False, True, True, True],
        }
    )


def test_scope_uses_existing_gene_annotation_and_counts_multigene_once(monkeypatch) -> None:
    monkeypatch.setattr('src.REPORT.gene_symbols.load_hgnc_alias_map', lambda: {'B': 'PPIB'})
    # Existing symbol canonicalization maps the synthetic symbol B to PPIB.
    classified = classify_clinvar_records(_records(), {"A", "PPIB", "C"}, {"A", "C"})
    assert classified["clinvar_scope_status"].to_list() == [
        STATUS_SCOPE,
        STATUS_MANE_OUT_OF_SCOPE,
        STATUS_SCOPE,
        STATUS_NO_GENE,
        STATUS_NON_MANE,
    ]
    assert classified["clinvar_multi_gene_record"].to_list() == [False, False, True, False, False]
    assert classified["clinvar_scope_mapped"].sum() == 2


def test_global_and_scope_broad_strict_denominators_are_separate() -> None:
    classified = classify_clinvar_records(_records(), {"A", "PPIB", "C"}, {"A", "C"})
    stats = compute_global_and_scope_clinvar_stats(classified)
    assert stats["global_broad"] == {"total": 5, "covered": 4, "percentage": 80.0}
    assert stats["scope_broad"] == {"total": 2, "covered": 2, "percentage": 100.0}
    assert stats["global_strict"] == {"total": 4, "covered": 3, "percentage": 75.0}
    assert stats["scope_strict"] == {"total": 1, "covered": 1, "percentage": 100.0}
    assert stats["broad_denominator_reduction"] == 3
    assert stats["strict_denominator_reduction"] == 3
    assert stats["broad_multi_gene_records_total"] == 1
    assert stats["broad_multi_gene_records_scope"] == 1
