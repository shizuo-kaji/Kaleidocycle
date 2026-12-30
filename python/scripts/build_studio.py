"""Build the static Studio site or the standalone offline ZIP from source."""

import argparse
import json
import re
import tomllib
from pathlib import Path
from shutil import copyfile
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = Path("data/kaleidocycles")


def source(path: Path) -> Path:
    """Only copy regular files at their declared locations."""
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Missing file or symbolic link: {path}")
    return path


def studio_files() -> dict[Path, Path]:
    """Use the same explicit asset list as the Python package."""
    with (ROOT / "pyproject.toml").open("rb") as stream:
        packages = tomllib.load(stream)["tool"]["setuptools"]["package-data"]
    page = source(ROOT / "web/index.html").read_text(encoding="utf-8")
    required = {
        "index.html",
        *re.findall(r'<script src="([^"]+)"', page),
        *re.findall(r'<link rel="stylesheet" href="([^"]+)"', page),
        "vendor/manifold-classic.js",  # Loaded on demand by the 3D print panel.
        "vendor/katex.LICENSE.txt",
        "vendor/manifold.LICENSE.txt",
        "vendor/three.LICENSE.txt",
    }
    mismatch = required.symmetric_difference(packages["kaleidocycle.web"])
    if mismatch:
        raise ValueError(
            f"Studio assets differ from pyproject.toml: {sorted(mismatch)}"
        )

    files = {Path("LICENSE.txt"): source(ROOT.parent / "LICENSE")}
    for name in sorted(required):
        if name != "index.html" and not re.fullmatch(
            r"(?:vendor/)?[a-z][a-z0-9.-]*\.(?:js|css|LICENSE\.txt)", name
        ):
            raise ValueError(f"Invalid Studio asset: {name}")
        files[Path(name)] = source(ROOT / "web" / name)
    return files


def sample_files() -> dict[Path, Path]:
    """An HTTP deployment also serves the samples in the catalogue."""
    catalogue = SAMPLES / "catalog.json"
    files = {catalogue: source(ROOT / catalogue)}
    for entry in json.loads(files[catalogue].read_text(encoding="utf-8"))["samples"]:
        name = entry["file"]
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*\.json", name):
            raise ValueError(f"Invalid sample filename: {name}")
        files[SAMPLES / name] = source(ROOT / SAMPLES / name)
    return files


def build_site(directory: Path) -> None:
    """Build into a new directory so an earlier deployment cannot leave files."""
    files = studio_files() | sample_files()
    directory.mkdir(parents=True, exist_ok=False)
    for relative, path in files.items():
        target = directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(path, target)
    (directory / ".nojekyll").touch()


def build_zip(destination: Path) -> None:
    """The offline app reads its embedded catalogue from sample-fallback.js."""
    files = studio_files()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "x", compression=ZIP_DEFLATED) as archive:
        for relative, path in files.items():
            archive.writestr(
                f"Kaleidocycle-Studio/{relative.as_posix()}", path.read_bytes()
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--site", type=Path, help="new directory for HTTP hosting")
    target.add_argument("--zip", type=Path, help="new ZIP file for offline use")
    args = parser.parse_args()
    if args.site:
        build_site(args.site)
    else:
        build_zip(args.zip)
