"""Shared VCF parsing utilities used across REPORT modules."""


def parse_info_value(info_str: str, key: str) -> str | None:
    """Extract a value from a VCF INFO field by key.

    Args:
        info_str: Semicolon-delimited INFO string (e.g. "CLNSIG=Pathogenic;AF=0.01").
        key: The INFO key to look up.

    Returns:
        The value string if found, otherwise None.
    """
    for part in info_str.split(";"):
        if part.startswith(key + "="):
            return part.split("=", 1)[1]
    return None


def parse_mc_types(mc_raw: str) -> list[str]:
    """Extract readable consequence types from ClinVar MC field.

    Args:
        mc_raw: Raw MC value, e.g. "SO:0001583|missense_variant,SO:0001627|intron_variant".

    Returns:
        List of consequence type strings (e.g. ["missense_variant", "intron_variant"]).
    """
    if not mc_raw or mc_raw == ".":
        return []
    types: list[str] = []
    for part in mc_raw.split(","):
        if "|" in part:
            types.append(part.split("|", 1)[1])
        else:
            types.append(part)
    return types
