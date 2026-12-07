import tempfile
from pathlib import Path

import requests

from src.CONFIG.loader import CONFIG, find_root
from src.CONVERT.io.norm_bed import convert as norm_convert

UCSC_API_BASE = "https://api.genome.ucsc.edu/getData/track"
PROJECT_ROOT = find_root(Path(__file__))


def _fetch_track_items(genome: str, track: str) -> list[dict]:
    params = {"genome": genome, "track": track, "maxItemsOutput": -1}
    resp = requests.get(UCSC_API_BASE, params=params, timeout=300)
    resp.raise_for_status()
    data = resp.json()
    return data.get(track, [])


def _write_raw_bed(items: list[dict], path: Path) -> None:
    with open(path, "w") as f:
        for item in items:
            chrom = item.get("chrom", "")
            start = item.get("chromStart", "")
            end = item.get("chromEnd", "")
            name = item.get("name") or "."
            f.write(f"{chrom}\t{start}\t{end}\t{name}\n")


def fetch_panel(genome: str, track: str, dest_path: Path) -> None:
    if dest_path.exists():
        print(f"[SKIP] Already exists: {dest_path}")
        return

    print(f"Fetching {track} ({genome}) ...")
    items = _fetch_track_items(genome, track)
    if not items:
        print(f"[WARN] No data returned for track={track} genome={genome}")
        return

    tmp = Path(tempfile.mktemp(suffix=".bed", dir="/tmp"))
    try:
        _write_raw_bed(items, tmp)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        norm_convert(tmp, dest_path)
        print(f"[OK] {dest_path} ({len(items):,} regions)")
    finally:
        tmp.unlink(missing_ok=True)


def fetch_panels() -> None:
    panels = CONFIG.get("benchmark_panels", [])
    if not panels:
        print("[INFO] No [[benchmark_panels]] entries in config.toml")
        return

    work_dir = Path(CONFIG["work_dir"]) if "work_dir" in CONFIG else PROJECT_ROOT

    for panel in panels:
        dest_path = work_dir / panel["path"]
        try:
            fetch_panel(panel["genome"], panel["track"], dest_path)
        except Exception as e:
            print(f"[ERROR] {panel['name']} ({panel['genome']}): {e}")


if __name__ == "__main__":
    fetch_panels()
