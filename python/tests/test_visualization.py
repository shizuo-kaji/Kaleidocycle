"""Pictures of rings and motions: plot, animate, save and the paper net."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.animation import FuncAnimation
from PIL import Image

from kaleidocycle.geometry import Kaleidocycle
from kaleidocycle.visualization import KINDS, animate, paper_model, plot

matplotlib.use("Agg")

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "kaleidocycles"


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def ring() -> Kaleidocycle:
    data = json.loads((SAMPLES / "principal_k9_minimum.json").read_text())
    binormals = data.get("binormals", data.get("hinges"))
    return Kaleidocycle.from_binormals(binormals, name="K9")


def limits(ax) -> np.ndarray:
    return np.array([ax.get_xlim(), ax.get_ylim(), ax.get_zlim()])


def centred(ring: Kaleidocycle) -> np.ndarray:
    return ring.vertices - ring.vertices[:-1].mean(axis=0)


@pytest.mark.parametrize("kind", KINDS)
def test_every_kind_fits_the_ring_in_a_cube(ring, kind) -> None:
    ax = plot(ring, kind=kind)
    box = limits(ax)
    assert ax.has_data()
    assert np.ptp(np.diff(box, axis=1)) < 1e-12
    points = centred(ring)
    assert np.all(points >= box[:, 0]) and np.all(points <= box[:, 1])


def test_band_and_tetrahedra_have_their_faces(ring) -> None:
    band = plot(ring, kind="band").collections[0]
    tetrahedra = plot(ring, kind="tetrahedra").collections[0]
    for collection in (band, tetrahedra):
        collection.axes.figure.canvas.draw()
    assert len(band.get_paths()) == ring.n
    assert len(tetrahedra.get_paths()) == 4 * ring.n


def test_the_centre_line_is_centred(ring) -> None:
    (line,) = ring.plot(kind="centre_line").lines
    np.testing.assert_allclose(np.array(line.get_data_3d()).T, centred(ring))


def test_binormal_arrays_and_style(ring) -> None:
    ax = plot(np.asarray(ring.binormals), facecolor="red", width=0.4)
    np.testing.assert_allclose(ax.collections[0].get_facecolor()[0][:3], (1, 0, 0))
    with pytest.raises(ValueError, match="kind must be one of"):
        plot(ring, kind="hinges")


def test_drawing_on_full_axes_enlarges_the_box(ring) -> None:
    ax = plot(ring, kind="centre_line")
    before = limits(ax)
    plot(ring, kind="band", ax=ax, width=1.0)
    after = limits(ax)
    assert np.all(after[:, 0] <= before[:, 0]) and np.all(after[:, 1] >= before[:, 1])
    assert np.any(after != before)


def test_a_motion_is_drawn_with_its_vertex_paths(ring) -> None:
    motion = ring.flow(1, np.linspace(0.0, 0.5, 6))
    ax = motion.aligned().plot(kind="centre_line")
    assert len(ax.lines) == ring.n + 1


def test_animate_and_save(ring, tmp_path) -> None:
    motion = ring.flow(1, np.linspace(0.0, 0.3, 4))
    for kind in KINDS:
        ax = plt.figure().add_subplot(projection="3d")
        movie = animate(motion, kind=kind, ax=ax)
        assert isinstance(movie, FuncAnimation)
        ax.figure.canvas.draw()
        assert ax.has_data() and ax.get_title() == "K9: t = 0"
    path = tmp_path / "motion.gif"
    motion.save(path, kind="tetrahedra")
    with Image.open(path) as image:
        assert image.n_frames == len(motion)


def test_paper_model_unfolds_the_tetrahedra(ring) -> None:
    width = 0.3
    ax = paper_model(ring, width=width)
    triangles = [path.vertices[:3] for path in ax.collections[0].get_paths()]
    assert len(triangles) == 5 * (ring.n - 1) + 2

    def sides(points) -> np.ndarray:
        return np.sort([np.linalg.norm(p - q) for p, q in combinations(points, 2)])

    top = ring.vertices + width * ring.binormals
    bottom = ring.vertices - width * ring.binormals
    faces = [
        sides(corners)
        for n in range(ring.n)
        for corners in combinations((top[n], bottom[n], top[n + 1], bottom[n + 1]), 3)
    ]
    for triangle in triangles:
        assert min(np.max(np.abs(sides(triangle) - face)) for face in faces) < 1e-12
