"""The packaged Studio must contain every script that its page loads."""

import fnmatch
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_package_data_covers_studio_scripts() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = project["tool"]["setuptools"]["package-data"]["kaleidocycle.web"]
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    scripts = re.findall(r'<script src="([^"]+)"', page)

    assert scripts
    for script in scripts:
        assert (ROOT / "web" / script).is_file(), script
        assert any(fnmatch.fnmatch(script, pattern) for pattern in patterns), script
