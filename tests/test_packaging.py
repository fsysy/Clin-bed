"""Regression tests for source and wheel runtime assets."""

import subprocess
import tomllib
from pathlib import Path

from src.CONFIG import loader


_ROOT = Path(__file__).resolve().parents[1]


def test_api_reports_package_and_lockfile_identify_the_same_release() -> None:
    from src._version import __version__
    from src.app.main import app
    from src.REPORT.provenance import software_version

    project = tomllib.loads((_ROOT / "pyproject.toml").read_text())
    lock = tomllib.loads((_ROOT / "uv.lock").read_text())
    locked_package = next(package for package in lock["package"] if package["name"] == "clin-bed")
    assert project["project"]["version"] == locked_package["version"] == __version__
    assert app.version == app.openapi()["info"]["version"] == software_version() == __version__


def test_runtime_html_templates_are_not_gitignored() -> None:
    templates = sorted(
        (_ROOT / "src/app/templates").glob("*.html")
    ) + sorted((_ROOT / "src/REPORT/template").glob("*.html"))

    result = subprocess.run(
        ["git", "check-ignore", *map(str, templates)],
        cwd=_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert result.stdout == ""


def test_config_load_uses_working_directory_for_installed_package(
    tmp_path: Path, monkeypatch
) -> None:
    project = tmp_path / "project"
    installed_module = tmp_path / "site-packages/src/CONFIG/loader.py"
    project.mkdir()
    installed_module.parent.mkdir(parents=True)
    (project / "config.toml").write_text("[app]\nport = 9999\n")
    monkeypatch.chdir(project)
    monkeypatch.setattr(loader, "__file__", str(installed_module))

    config = loader.config_load()

    assert config["app"]["port"] == 9999
