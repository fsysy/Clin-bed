"""Unit tests for legacy CONVERT modules and gffutils optional dependency checks."""

import sys
import pytest


def test_gtf2db_deprecation_warning() -> None:
    with pytest.deprecated_call(match="src.CONVERT.io.gtf2db is deprecated"):
        if "src.CONVERT.io.gtf2db" in sys.modules:
            del sys.modules["src.CONVERT.io.gtf2db"]
        import src.CONVERT.io.gtf2db  # noqa: F401


def test_db2bed_deprecation_warning() -> None:
    with pytest.deprecated_call(match="src.CONVERT.io.db2bed is deprecated"):
        if "src.CONVERT.io.db2bed" in sys.modules:
            del sys.modules["src.CONVERT.io.db2bed"]
        import src.CONVERT.io.db2bed  # noqa: F401


def test_gtf2bed_deprecation_warning() -> None:
    with pytest.deprecated_call(match="src.CONVERT.io.gtf2bed is deprecated"):
        if "src.CONVERT.io.gtf2bed" in sys.modules:
            del sys.modules["src.CONVERT.io.gtf2bed"]
        import src.CONVERT.io.gtf2bed  # noqa: F401


def test_gffutils_missing_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins
    from src.CONVERT.io.gtf2db import _get_gffutils

    orig_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "gffutils":
            raise ImportError("No module named 'gffutils'")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(ImportError, match=r"pip install clin-bed\[legacy-convert\]"):
        _get_gffutils()
