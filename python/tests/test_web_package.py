"""The packaged Studio must contain every script and stylesheet its page loads."""

import fnmatch
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_package_data_covers_studio_assets() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = project["tool"]["setuptools"]["package-data"]["kaleidocycle.web"]
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    scripts = re.findall(r'<script src="([^"]+)"', page)
    stylesheets = re.findall(r'<link rel="stylesheet" href="([^"]+)"', page)

    assert scripts and stylesheets
    for asset in scripts + stylesheets:
        assert (ROOT / "web" / asset).is_file(), asset
        assert any(fnmatch.fnmatch(asset, pattern) for pattern in patterns), asset
