import argparse
import os
import tomllib
from pathlib import Path
from typing import Any, Union


def find_root(
    path: Union[str, Path],
    indicator: str = "config.toml",
) -> Path:
    """Find the nearest project root containing ``indicator``.

    The working directory is checked first so an installed wheel can use a
    project-local configuration. The module path is the fallback for editable
    installs and the packaged default configuration.
    """
    candidates: list[Path] = []
    for start in (Path.cwd().resolve(), Path(path).resolve()):
        start_dir = start if start.is_dir() else start.parent
        for candidate in (start_dir, *start_dir.parents):
            if candidate not in candidates:
                candidates.append(candidate)

    for candidate in candidates:
        if (candidate / indicator).is_file():
            return candidate

    return Path(path).resolve().parent


def config_load(toml_file: Union[str, Path] = "config.toml") -> dict[str, Any]:
    requested = Path(os.environ.get("CLIN_BED_CONFIG", str(toml_file))).expanduser()
    if requested.is_absolute():
        config_path = requested
    elif requested.is_file():
        config_path = requested.resolve()
    else:
        project_root = find_root(__file__, indicator=str(requested))
        config_path = project_root / requested

    if not config_path.is_file():
        raise FileNotFoundError(
            f"clin-bed configuration not found: {config_path}. "
            "Run from a project containing config.toml or set CLIN_BED_CONFIG."
        )

    with open(config_path, "rb") as f:
        config = tomllib.load(f)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output_dir", type=str)
    parser.add_argument("--work_dir", type=str)

    args, _ = parser.parse_known_args()

    if args.output_dir:
        config["output_dir"] = args.output_dir
    if args.work_dir:
        config["work_dir"] = args.work_dir

    return config


def get_from_name(config: dict[str, Any], part: str, name: str) -> dict[str, Any]:
    items = config.get(part)
    if items is None:
        raise ValueError(f"No {part} in config")

    if not isinstance(items, list):
        raise ValueError(f"Config part '{part}' is not a list (found {type(items).__name__})")
    
    for item in items:
        if not isinstance(item, dict):
            continue
        item_name = item.get("name")
        if isinstance(item_name, str) and item_name.strip() == name.strip():
            return item

    raise ValueError(f"No datasets with that part: {part} or name: {name}")
    


CONFIG = config_load()

if __name__ == "__main__":
    #print( CONFIG )
    print(get_from_name(CONFIG, "datasets", "gencode_v48")["url"])
