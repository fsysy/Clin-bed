"""HGNC-based canonical gene-symbol normalization."""

from __future__ import annotations

import csv
import logging
from collections import defaultdict
from functools import lru_cache
from typing import Iterable, Mapping

import polars as pl

from src.CONFIG.loader import CONFIG, find_root, get_from_name

logger = logging.getLogger(__name__)


def _build_hgnc_alias_map(rows: Iterable[Mapping[str, str]]) -> dict[str, str]:
    """Map unambiguous previous/alias symbols to current HGNC symbols."""
    current_symbols: set[str] = set()
    candidates: dict[str, set[str]] = defaultdict(set)

    for row in rows:
        current = (row.get("symbol") or "").strip()
        if not current:
            continue
        current_symbols.add(current)
        for column in ("prev_symbol", "alias_symbol"):
            for alias in (row.get(column) or "").split("|"):
                alias = alias.strip()
                if alias and alias != current:
                    candidates[alias].add(current)

    # Current approved symbols always win. Ambiguous legacy aliases are skipped.
    return {
        alias: next(iter(targets))
        for alias, targets in candidates.items()
        if alias not in current_symbols and len(targets) == 1
    }


@lru_cache(maxsize=1)
def load_hgnc_alias_map() -> dict[str, str]:
    """Load the configured HGNC table once per process."""
    try:
        dataset = get_from_name(CONFIG, "datasets", "HGNC")
        path = find_root(__file__, "config.toml") / dataset["path"]
        with path.open(encoding="utf-8", newline="") as handle:
            return _build_hgnc_alias_map(csv.DictReader(handle, delimiter="\t"))
    except (FileNotFoundError, KeyError, ValueError) as exc:
        logger.warning("HGNC alias normalization disabled: %s", exc)
        return {}


def canonicalize_gene_symbols(
    df: pl.DataFrame,
    gene_col: str,
    alias_map: Mapping[str, str] | None = None,
) -> pl.DataFrame:
    """Replace unambiguous retired/alias symbols with current HGNC symbols."""
    if df.is_empty() or gene_col not in df.columns:
        return df
    aliases = dict(alias_map) if alias_map is not None else load_hgnc_alias_map()
    if not aliases:
        return df
    return df.with_columns(pl.col(gene_col).replace(aliases).alias(gene_col))
