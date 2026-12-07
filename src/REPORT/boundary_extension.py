"""Conservative flanking-padding estimate shared by reports and manuscript audits."""

BOUNDARY_EXTENSION_VERSION = "outward-flanking-min-v1"


def estimate_flanking_padding(
    reference_start: int, reference_end: int, bed_start: int, bed_end: int,
) -> int:
    """Return the smaller outward extension, using BED half-open coordinates.

    A missing reference boundary is not padding. If either BED boundary lies
    inside the reference (or matches it), bilateral padding is zero. Callers
    include only overlapping reference/BED pairs in their summary.
    """
    return max(0, min(reference_start - bed_start, bed_end - reference_end))
