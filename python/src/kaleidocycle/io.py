"""Reading and writing kaleidocycles as JSON and CSV.

A JSON file holds the top-level ``name``, ``comment``, ``metadata`` and ``n``
and the binormals ``B[0], ..., B[N]`` under ``hinges``; the metadata records
``n`` and ``oriented`` (``sign == 1``).  The fields ``cos_mean``, ``cos_std``,
``tangents`` and ``curve`` (unit tangents and the centre line) are written for
other programs and ignored on reading.  The format is shared with Kaleidocycle
Studio.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .constraints import monodromy_sign
from .geometry import Kaleidocycle, torsion_cosines

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["export_csv", "export_json", "import_csv", "import_json"]

# Written for readers of the file and recomputed from the binormals.
_DERIVED_FIELDS = frozenset({"cos_mean", "cos_std", "tangents", "curve", "penalties"})
# Recorded from the ring itself on export.
_STRUCTURAL_FIELDS = frozenset({"name", "n", "oriented"})


def _plain(value: Any) -> Any:
    """``value`` with arrays, dataclasses and mappings made JSON-serialisable."""

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if is_dataclass(value) and not isinstance(value, type):
        return _plain(asdict(value))
    if isinstance(value, dict) or hasattr(value, "items"):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _payload(kaleidocycle: Kaleidocycle, name: str, include_derived: bool) -> dict:
    binormals = kaleidocycle.binormals
    metadata = {
        key: value
        for key, value in kaleidocycle.metadata.items()
        if key not in _DERIVED_FIELDS | _STRUCTURAL_FIELDS
    }
    data: dict[str, Any] = {
        "name": name,
        "hinges": binormals.tolist(),
        "n": kaleidocycle.n,
        "comment": kaleidocycle.comment,
        "metadata": _plain(
            {
                **metadata,
                "name": name,
                "n": kaleidocycle.n,
                "oriented": kaleidocycle.sign == 1,
            }
        ),
    }
    if include_derived:
        cosines = torsion_cosines(binormals)
        data["cos_mean"] = float(np.mean(cosines))
        data["cos_std"] = float(np.std(cosines))
        data["tangents"] = kaleidocycle.tangents.tolist()
        data["curve"] = kaleidocycle.vertices.tolist()
    return data


def export_json(
    kaleidocycle: Kaleidocycle,
    path: str | Path,
    *,
    include_derived: bool = True,
) -> None:
    """Write ``kaleidocycle`` to ``path``; the name defaults to the file stem."""

    path = Path(path)
    name = (kaleidocycle.name or path.stem).strip()
    if not name:
        raise ValueError("a kaleidocycle needs a non-empty name to be exported")
    # Serialise before the file is touched, so a failure leaves no partial file.
    text = json.dumps(_payload(kaleidocycle, name, include_derived), indent=2)
    path.write_text(text, encoding="utf-8")


def _sign(metadata: Mapping[str, Any], binormals: np.ndarray) -> int:
    oriented = metadata.get("oriented")
    if isinstance(oriented, str):
        oriented = oriented.lower() == "true"
    if oriented is None:
        return monodromy_sign(binormals)
    return 1 if oriented else -1


def import_json(path: str | Path) -> Kaleidocycle:
    """Read a ring written by :func:`export_json` or by Kaleidocycle Studio."""

    path = Path(path)
    with path.open(encoding="utf-8-sig") as handle:
        data = json.load(handle)
    binormals = np.array(data["hinges"], dtype=float)
    metadata = dict(data.get("metadata") or {})
    sign = _sign(metadata, binormals)
    name = data.get("name") or metadata.get("name") or path.stem
    kept = {
        key: value
        for key, value in metadata.items()
        if key not in _DERIVED_FIELDS | _STRUCTURAL_FIELDS
    }
    return Kaleidocycle(
        binormals, sign, name=str(name), comment=data.get("comment", ""), metadata=kept
    )


def export_csv(kaleidocycle: Kaleidocycle, path: str | Path) -> None:
    """Write the binormals ``B[0], ..., B[N]``, one per row, under ``x, y, z``."""

    with Path(path).open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["x", "y", "z"])
        for row in kaleidocycle.binormals:
            writer.writerow([f"{value:.17g}" for value in row])


def import_csv(path: str | Path, *, sign: int | None = None) -> Kaleidocycle:
    """Read binormals written by :func:`export_csv`; the sign is inferred if omitted."""

    with Path(path).open(newline="") as handle:
        rows = list(csv.reader(handle))
    if rows and not _is_number(rows[0][0]):
        rows = rows[1:]
    binormals = np.array([[float(value) for value in row] for row in rows])
    if binormals.ndim != 2 or binormals.shape[1] != 3:
        raise ValueError("a CSV file of binormals has three columns")
    return Kaleidocycle.from_binormals(binormals, sign=sign, name=Path(path).stem)


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True
