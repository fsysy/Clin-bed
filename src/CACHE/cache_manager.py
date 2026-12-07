"""
Parquet-based cache manager for deterministic dataset operations.

Eliminates redundant VCF/GTF parsing by storing results as Parquet files
with composite cache keys derived from source file identity and filter parameters.
"""

import hashlib
import json
import logging
import tempfile
from pathlib import Path
from typing import Any, Callable

import polars as pl

from src.CONFIG.loader import CONFIG, find_root

logger = logging.getLogger(__name__)

_PROJECT_ROOT = find_root(__file__, "config.toml")


def _get_cache_config() -> dict[str, Any]:
    """Load cache configuration from config.toml [cache] section."""
    cfg = CONFIG.get("cache", {})
    return {
        "enabled": cfg.get("enabled", False),
        "cache_dir": _PROJECT_ROOT / cfg.get("cache_dir", "cache"),
    }


def _compute_cache_key(
    sources: list[Path],
    params: dict[str, Any] | None = None,
) -> str:
    """
    Compute a deterministic cache key from source file identities and parameters.

    Includes file path, mtime, and size for each source, plus sorted parameter hash.

    Args:
        sources: List of source file paths.
        params: Additional filter/configuration parameters.

    Returns:
        Hex string (SHA-256 truncated to 16 chars).
    """
    parts: list[str] = []
    for src in sources:
        src = src.resolve()
        parts.append(str(src))
        if src.exists():
            stat = src.stat()
            parts.append(f"mtime={stat.st_mtime}")
            parts.append(f"size={stat.st_size}")

    if params:
        parts.append(json.dumps(params, sort_keys=True, default=str))

    digest = hashlib.sha256("|".join(parts).encode()).hexdigest()
    return digest[:16]


def get_or_compute(
    category: str,
    label: str,
    sources: list[Path],
    params: dict[str, Any] | None,
    compute_fn: Callable[[], pl.DataFrame],
) -> pl.DataFrame:
    """
    Return cached DataFrame or compute, cache, and return it.

    Args:
        category: Cache subdirectory (e.g. "clinvar", "gtf").
        label: Human-readable label for log messages.
        sources: Source file paths used to derive cache key.
        params: Filter/configuration parameters for key derivation.
        compute_fn: Callable that produces the DataFrame on cache miss.

    Returns:
        The (possibly cached) DataFrame.
    """
    cfg = _get_cache_config()
    if not cfg["enabled"]:
        return compute_fn()

    key = _compute_cache_key(sources, params)
    cache_dir: Path = cfg["cache_dir"] / category
    cache_path = cache_dir / f"{label}_{key}.parquet"

    if cache_path.exists():
        try:
            df = pl.read_parquet(cache_path)
            logger.info("Cache HIT [%s/%s] %s (%d rows)", category, label, cache_path.name, df.height)
            return df
        except Exception as exc:
            logger.warning("Cache read failed, recomputing: %s", exc)

    logger.info("Cache MISS [%s/%s] — computing...", category, label)
    df = compute_fn()

    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_path = tempfile.mkstemp(dir=str(cache_dir), suffix=".parquet.tmp")
        import os
        os.close(tmp_fd)
        tmp_file = Path(tmp_path)
        df.write_parquet(tmp_file)
        tmp_file.rename(cache_path)
        logger.info("Cache WRITE [%s/%s] %s (%d rows)", category, label, cache_path.name, df.height)
    except Exception as exc:
        logger.warning("Cache write failed (non-fatal): %s", exc)

    return df


def invalidate(category: str | None = None) -> int:
    """
    Remove cached files.

    Args:
        category: Specific subdirectory to clear, or None for all.

    Returns:
        Number of files removed.
    """
    cfg = _get_cache_config()
    base: Path = cfg["cache_dir"]
    if not base.exists():
        return 0

    target = base / category if category else base
    count = 0
    for f in target.rglob("*.parquet"):
        f.unlink(missing_ok=True)
        count += 1
    logger.info("Cache invalidated: %d files removed from %s", count, target)
    return count


def clear_cache_cli() -> None:
    """CLI entry point: remove all cached Parquet files."""

    cfg = _get_cache_config()
    base: Path = cfg["cache_dir"]

    if not base.exists():
        print(f"Cache directory does not exist: {base}")
        return

    count = 0
    for f in base.rglob("*.parquet"):
        f.unlink(missing_ok=True)
        count += 1

    for sub in list(base.iterdir()):
        if sub.is_dir() and not any(sub.iterdir()):
            sub.rmdir()

    print(f"Cache cleared: {count} file(s) removed from {base}")
