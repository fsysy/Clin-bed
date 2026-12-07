"""Shared analysis-policy and provenance helpers.

The input BED is an immutable source artifact.  A non-zero padding value is
always an explicit, post hoc sensitivity analysis and is never read from the
configuration file.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from src._version import __version__


DEFAULT_PADDING_BP = 0
POST_HOC_PADDING_LABEL = "post_hoc_padding_reanalysis"
RAW_ANALYSIS_LABEL = "as_supplied_primary"
PADDING_NORMALIZATION_VERSION = "selected-transcript-reference-padding-v1"


def validate_padding(padding: int | None) -> int:
    """Validate and normalize the one effective padding value."""
    value = DEFAULT_PADDING_BP if padding is None else int(padding)
    if value < 0:
        raise ValueError("padding must be >= 0")
    return value


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 of the exact source file bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def software_version() -> str:
    """Identify the executing source, including a checkout using a shared venv."""
    return __version__


def make_provenance(
    bed_path: str | Path,
    genome_build: str,
    padding_bp: int | None,
    entry_point: str,
    *,
    intervals_transformed: bool = False,
    intervals_merged: bool = False,
    command: Iterable[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the common metadata record required for every report output."""
    source = Path(bed_path).expanduser().resolve()
    effective_padding = validate_padding(padding_bp)
    metadata: dict[str, Any] = {
        "original_filename": source.name,
        "original_input_path": str(source),
        "original_input_sha256": sha256_file(source),
        "genome_build": genome_build.upper(),
        "padding_bp": effective_padding,
        "effective_padding_bp": effective_padding,
        "analysis_label": (
            RAW_ANALYSIS_LABEL if effective_padding == 0 else POST_HOC_PADDING_LABEL
        ),
        "bed_as_supplied": effective_padding == 0,
        "intervals_transformed_before_intersection": bool(intervals_transformed),
        "intervals_merged_before_intersection": bool(intervals_merged),
        "interval_transform_note": (
            "No interval boundary expansion; chromosome prefix matching may be "
            "normalized in memory."
            if effective_padding == 0
            else "Explicit padding applied for coordinate-boundary sensitivity; "
            "this is not recovered analytical coverage."
        ),
        "entry_point": entry_point,
        "command": list(command) if command is not None else list(sys.argv),
        "software_version": software_version(),
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    if extra:
        metadata.update(extra)
    if effective_padding > 0:
        metadata["padding_normalization_version"] = PADDING_NORMALIZATION_VERSION
    return metadata


def guard_output_directory(output_dir: str | Path, metadata: dict[str, Any]) -> None:
    """Prevent a raw and padded analysis from sharing an output directory."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / "analysis_provenance.json"
    metadata = dict(metadata)
    if validate_padding(metadata.get("effective_padding_bp", 0)) > 0:
        metadata.setdefault("padding_normalization_version", PADDING_NORMALIZATION_VERSION)
    if marker.exists():
        previous = json.loads(marker.read_text(encoding="utf-8"))
        identity = (
            previous.get("analysis_label"),
            previous.get("effective_padding_bp"),
            previous.get("original_input_sha256"),
            previous.get("analysis_flow_version"), previous.get("feature"),
            previous.get("gene_selection_threshold", previous.get("threshold")),
        )
        current = (
            metadata.get("analysis_label"),
            metadata.get("effective_padding_bp"),
            metadata.get("original_input_sha256"),
            metadata.get("analysis_flow_version"), metadata.get("feature"),
            metadata.get("gene_selection_threshold", metadata.get("threshold")),
        )
        if identity != current:
            raise FileExistsError(
                "Output directory already belongs to a different padding analysis; "
                "use a separate output directory."
            )
    marker.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
