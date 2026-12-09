"""Reading and writing kaleidocycles as JSON and CSV."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from kaleidocycle.geometry import Kaleidocycle
from kaleidocycle.io import export_csv, export_json, import_csv, import_json
from kaleidocycle.samples import load_sample


@pytest.fixture(params=[1, -1], ids=["oriented", "anti-oriented"])
def ring(request: pytest.FixtureRequest) -> Kaleidocycle:
    return Kaleidocycle.random(
        9,
        sign=request.param,
        seed=5,
        name="ring",
        comment="a random closed ring",
        metadata={"source": "test", "weights": np.arange(3.0)},
    )


def test_json_round_trip(ring: Kaleidocycle, tmp_path: Path) -> None:
    path = tmp_path / "ring.json"
    export_json(ring, path)
    loaded = import_json(path)

    np.testing.assert_array_equal(loaded.binormals, ring.binormals)
    assert (loaded.sign, loaded.name, loaded.comment) == (
        ring.sign,
        "ring",
        "a random closed ring",
    )
    assert dict(loaded.metadata) == {"source": "test", "weights": [0.0, 1.0, 2.0]}

    export_json(loaded, path)
    assert import_json(path).binormals.tolist() == ring.binormals.tolist()


def test_json_records_the_sign_and_derived_fields(
    ring: Kaleidocycle, tmp_path: Path
) -> None:
    path = tmp_path / "ring.json"
    export_json(ring, path)
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["n"] == data["metadata"]["n"] == 9
    assert data["metadata"]["oriented"] is (ring.sign == 1)
    assert data["cos_mean"] == pytest.approx(np.cos(ring.torsion_angle))
    assert data["cos_std"] < 1e-9
    np.testing.assert_allclose(data["curve"], ring.vertices)
    np.testing.assert_allclose(data["tangents"], ring.tangents)

    export_json(ring, path, include_derived=False)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert not {"cos_mean", "cos_std", "tangents", "curve"} & data.keys()


def test_json_name_defaults_to_the_file_stem(tmp_path: Path) -> None:
    ring = Kaleidocycle.random(7, sign=1, seed=1)
    export_json(ring, tmp_path / "seven.json")
    assert import_json(tmp_path / "seven.json").name == "seven"


def test_json_without_orientation_infers_the_sign(tmp_path: Path) -> None:
    ring = Kaleidocycle.random(8, sign=-1, seed=2)
    path = tmp_path / "bare.json"
    path.write_text(json.dumps({"hinges": ring.binormals.tolist()}))
    assert import_json(path).sign == -1


def test_json_rejects_open_rings(tmp_path: Path) -> None:
    path = tmp_path / "open.json"
    rng = np.random.default_rng(0)
    binormals = rng.standard_normal((8, 3))
    binormals[-1] = binormals[0]
    path.write_text(json.dumps({"hinges": binormals.tolist()}))
    with pytest.raises(ValueError, match="closed"):
        import_json(path)


def test_comments_round_trip(tmp_path: Path) -> None:
    sample = load_sample("generic_k8_nonoriented")
    export_json(sample, tmp_path / "sample.json")
    assert import_json(tmp_path / "sample.json").comment == sample.comment


def test_csv_round_trip_is_exact(ring: Kaleidocycle, tmp_path: Path) -> None:
    path = tmp_path / "ring.csv"
    export_csv(ring, path)
    assert path.read_text().splitlines()[0] == "x,y,z"
    loaded = import_csv(path)
    np.testing.assert_array_equal(loaded.binormals, ring.binormals)
    assert (loaded.sign, loaded.name) == (ring.sign, "ring")


def test_csv_without_header(tmp_path: Path) -> None:
    ring = Kaleidocycle.random(7, sign=-1, seed=3)
    path = tmp_path / "plain.csv"
    np.savetxt(path, ring.binormals, delimiter=",", fmt="%.17g")
    np.testing.assert_array_equal(import_csv(path, sign=-1).binormals, ring.binormals)


def test_csv_needs_three_columns(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("x,y\n1,0\n0,1\n")
    with pytest.raises(ValueError, match="three columns"):
        import_csv(path)


def test_json_and_csv_agree(ring: Kaleidocycle, tmp_path: Path) -> None:
    export_json(ring, tmp_path / "ring.json")
    export_csv(ring, tmp_path / "ring.csv")
    np.testing.assert_array_equal(
        import_json(tmp_path / "ring.json").binormals,
        import_csv(tmp_path / "ring.csv").binormals,
    )
