"""Download chromosome-level Roulette mutation-rate VCFs.

Roulette data are distributed as one bgzip-compressed, CSI-indexed VCF per
autosome (GRCh38). The upstream project does not provide X/Y estimates.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

from src.DOWNLOADS.download import download_file

ROULETTE_BASE_URL = "https://genetics.bwh.harvard.edu/downloads/Vova/Roulette"
ROULETTE_VERSION = "v5.2_TFBS_correction_all"


def normalize_chromosome(value: str | int) -> str:
    """Return an autosomal chromosome label accepted by Roulette (1..22)."""
    chrom = str(value).strip()
    if chrom.lower().startswith("chr"):
        chrom = chrom[3:]
    if not chrom.isdigit() or not 1 <= int(chrom) <= 22:
        raise ValueError("Roulette provides autosomal GRCh38 estimates only (chromosomes 1-22).")
    return str(int(chrom))


def roulette_filename(chromosome: str | int) -> str:
    """Return the upstream bgzip VCF filename for a chromosome."""
    chrom = normalize_chromosome(chromosome)
    return f"{chrom}_rate_{ROULETTE_VERSION}.vcf.bgz"


def roulette_index_filename(chromosome: str | int) -> str:
    """Return the upstream CSI index filename for a chromosome."""
    return roulette_filename(chromosome) + ".csi"


def roulette_urls(chromosome: str | int, base_url: str = ROULETTE_BASE_URL) -> tuple[str, str]:
    """Return VCF and CSI URLs for one autosome."""
    base = base_url.rstrip("/")
    return (
        f"{base}/{roulette_filename(chromosome)}",
        f"{base}/{roulette_index_filename(chromosome)}",
    )


def download_roulette_chromosome(
    chromosome: str | int,
    dest_dir: str | Path = "database/roulette",
    base_url: str = ROULETTE_BASE_URL,
) -> tuple[Path, Path]:
    """Download one Roulette bgzip VCF and its CSI index.

    Existing files are left in place by the repository's shared downloader.
    """
    chrom = normalize_chromosome(chromosome)
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    vcf_url, csi_url = roulette_urls(chrom, base_url)
    vcf_path = dest / roulette_filename(chrom)
    csi_path = dest / roulette_index_filename(chrom)
    download_file(vcf_url, vcf_path)
    download_file(csi_url, csi_path)
    return vcf_path, csi_path


def download_roulette(
    chromosomes: Iterable[str | int],
    dest_dir: str | Path = "database/roulette",
    base_url: str = ROULETTE_BASE_URL,
) -> list[tuple[Path, Path]]:
    """Download a selected set of autosomal Roulette files."""
    seen: set[str] = set()
    outputs: list[tuple[Path, Path]] = []
    for value in chromosomes:
        chrom = normalize_chromosome(value)
        if chrom in seen:
            continue
        seen.add(chrom)
        outputs.append(download_roulette_chromosome(chrom, dest_dir, base_url))
    return outputs


def _parse_chromosome_args(values: list[str] | None, download_all: bool) -> list[str]:
    if download_all:
        return [str(i) for i in range(1, 23)]
    if not values:
        raise ValueError("Specify --chromosome at least once, or use --all.")
    chromosomes: list[str] = []
    for value in values:
        chromosomes.extend(part.strip() for part in value.split(",") if part.strip())
    return [normalize_chromosome(chrom) for chrom in chromosomes]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download selected chromosome-level Roulette GRCh38 mutation-rate VCFs.",
    )
    parser.add_argument(
        "--chromosome",
        action="append",
        help="Autosome to download; repeat or use comma-separated values (e.g. 13,17).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download chromosomes 1-22. This is very large; prefer selected chromosomes.",
    )
    parser.add_argument(
        "--dest-dir",
        type=Path,
        default=Path("database/roulette"),
        help="Destination directory (default: database/roulette).",
    )
    parser.add_argument(
        "--base-url",
        default=ROULETTE_BASE_URL,
        help="Override the Roulette download base URL.",
    )
    args = parser.parse_args()

    try:
        chromosomes = _parse_chromosome_args(args.chromosome, args.all)
    except ValueError as exc:
        parser.error(str(exc))

    for vcf_path, csi_path in download_roulette(chromosomes, args.dest_dir, args.base_url):
        print(f"[OK] {vcf_path}")
        print(f"[OK] {csi_path}")


if __name__ == "__main__":
    main()
