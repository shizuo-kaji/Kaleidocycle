"""Check the contents of the HTTP and offline Studio distributions."""

import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_packaged_assets() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assets = config["tool"]["setuptools"]["package-data"]["kaleidocycle.web"]
    page = (ROOT / "web/index.html").read_text(encoding="utf-8")
    required = set(re.findall(r'(?:src|href)="([^"]+\.(?:js|css))"', page))
    required.update({"index.html", "vendor/manifold-classic.js"})
    required.update(
        f"vendor/{lib}.LICENSE.txt" for lib in ("katex", "manifold", "three")
    )
    assert set(assets) == required
    assert all((ROOT / "web" / name).is_file() for name in assets)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """Exercise the release command with extra files in the source tree."""
    if (ROOT / "PKG-INFO").is_file() and not (
        ROOT / "scripts/build_studio.py"
    ).exists():
        pytest.skip("The site builder is only available in a repository checkout")
    root = tmp_path / "python"
    for name in ("web", "data/kaleidocycles"):
        shutil.copytree(ROOT / name, root / name)
    (root / "scripts").mkdir()
    shutil.copy(ROOT / "scripts/build_studio.py", root / "scripts")
    shutil.copy(ROOT / "pyproject.toml", root)
    shutil.copy(ROOT.parent / "LICENSE", tmp_path)
    for extra in (
        "web/extra.md",
        "web/studio-extra.js",
        "data/kaleidocycles/extra.json",
    ):
        (root / extra).write_text("extra", encoding="utf-8")
    return root


def build(root: Path, option: str, target: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, root / "scripts/build_studio.py", option, target],
        capture_output=True,
        text=True,
    )


def test_studio_distributions(project: Path, tmp_path: Path) -> None:
    config = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    assets = config["tool"]["setuptools"]["package-data"]["kaleidocycle.web"]
    expected = {*assets, "LICENSE.txt"}
    assert "sample-fallback.js" in expected
    assert not any(
        name.startswith("test_") or name.endswith((".md", ".py")) for name in expected
    )

    archive = tmp_path / "studio.zip"
    build(project, "--zip", archive).check_returncode()
    site = tmp_path / "site"
    build(project, "--site", site).check_returncode()
    with ZipFile(archive) as zipped:
        assert set(zipped.namelist()) == {
            f"Kaleidocycle-Studio/{name}" for name in expected
        }
        for name in expected:
            assert (
                zipped.read(f"Kaleidocycle-Studio/{name}") == (site / name).read_bytes()
            )

    catalogue = "data/kaleidocycles/catalog.json"
    samples = json.loads((project / catalogue).read_text(encoding="utf-8"))["samples"]
    expected.update({".nojekyll", catalogue})
    expected.update(f"data/kaleidocycles/{sample['file']}" for sample in samples)
    assert {
        p.relative_to(site).as_posix() for p in site.rglob("*") if p.is_file()
    } == expected
    assert build(project, "--site", site).returncode != 0


def test_unreferenced_web_asset(project: Path, tmp_path: Path) -> None:
    config = project / "pyproject.toml"
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            '"studio.css",', '"studio.css", "studio-extra.js",'
        ),
        encoding="utf-8",
    )
    result = build(project, "--zip", tmp_path / "studio.zip")
    assert result.returncode != 0
    assert "studio-extra.js" in result.stderr


def test_sample_outside_catalogue_directory(project: Path, tmp_path: Path) -> None:
    catalogue = project / "data/kaleidocycles/catalog.json"
    catalogue.write_text('{"samples":[{"file":"../other.json"}]}', encoding="utf-8")
    result = build(project, "--site", tmp_path / "site")
    assert result.returncode != 0
    assert "Invalid sample filename" in result.stderr
