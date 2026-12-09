"""Pictures of kaleidocycles: rings, motions and printable nets.

:func:`plot` draws a ring, or a motion as the paths of its vertices;
:func:`animate` plays a motion; :func:`paper_model` lays out the net of the
tetrahedra for printing.  The centre line is drawn centred at the barycentre
of its vertices.  The kinds of drawing are

- ``"band"``: the quadrilaterals spanned by consecutive hinges, the segments
  ``gamma[n] +- width * B[n]``;
- ``"tetrahedra"``: the tetrahedra spanned by consecutive hinges;
- ``"centre_line"``: the polygon ``gamma[0], ..., gamma[N]``;
- ``"binormals"``: the centre line with the hinges drawn as arrows along
  ``B[n]``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from numpy.typing import NDArray

from .animation import Motion
from .geometry import binormals_to_vertices

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from mpl_toolkits.mplot3d.axes3d import Axes3D

FloatArray = NDArray[np.float64]

__all__ = ["KINDS", "animate", "paper_model", "plot"]

KINDS = ("band", "tetrahedra", "centre_line", "binormals")

_STYLES: dict[str, dict[str, Any]] = {
    "band": {
        "facecolor": "lightblue",
        "edgecolor": "darkblue",
        "linewidth": 0.5,
        "alpha": 0.7,
    },
    "tetrahedra": {
        "facecolor": "lightblue",
        "edgecolor": "darkblue",
        "linewidth": 0.5,
        "alpha": 0.7,
    },
    "centre_line": {
        "color": "steelblue",
        "linewidth": 2.0,
        "marker": "o",
        "markersize": 4.0,
    },
    "binormals": {"color": "crimson", "linewidth": 1.5},
}


def _binormals(ring: Any) -> FloatArray:
    """The ``(N + 1, 3)`` binormals of a ring, or of a binormal array."""

    return np.asarray(getattr(ring, "binormals", ring), dtype=float)


def _centred(vertices: FloatArray) -> FloatArray:
    """Centre lines moved to the barycentre of their ``N`` distinct vertices."""

    return vertices - vertices[..., :-1, :].mean(axis=-2, keepdims=True)


def _ends(vertices: FloatArray, binormals: FloatArray, width: float) -> FloatArray:
    """The hinge ends ``gamma[n] + width * B[n]`` and ``gamma[n] - width * B[n]``."""

    return np.stack((vertices + width * binormals, vertices - width * binormals))


def _faces(kind: str, ends: FloatArray) -> FloatArray:
    """Quadrilaterals of the band, or triangles of the tetrahedra."""

    top, bottom = ends
    a, b, c, d = top[:-1], bottom[:-1], top[1:], bottom[1:]
    if kind == "band":
        return np.stack((a, b, d, c), axis=1)
    faces = [(a, c, b), (b, c, d), (a, b, d), (a, d, c)]
    return np.stack([np.stack(face, axis=1) for face in faces], axis=1).reshape(
        -1, 3, 3
    )


def _draw(
    ax: Axes3D,
    kind: str,
    vertices: FloatArray,
    binormals: FloatArray,
    width: float,
    style: dict[str, Any],
) -> list[Artist]:
    """Draw one ring and return its artists."""

    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    options = _STYLES[kind] | style
    ends = _ends(vertices, binormals, width)
    if kind in ("band", "tetrahedra"):
        faces = Poly3DCollection(_faces(kind, ends), **options)
        ax.add_collection3d(faces)
        return [faces]
    if kind == "centre_line":
        return ax.plot(*vertices.T, **options)
    line = ax.plot(*vertices.T, color="0.5", linewidth=1.0)
    start, direction = ends[1, :-1], binormals[:-1]
    arrows = ax.quiver(*start.T, *direction.T, length=2.0 * width, **options)
    return [*line, arrows]


def _axes(ax: Axes3D | None) -> Axes3D:
    return plt.figure().add_subplot(projection="3d") if ax is None else ax


def _fit(ax: Axes3D, points: FloatArray, keep: bool) -> None:
    """Fit a cube to ``points``, enlarging the current one when ``keep``."""

    lower, upper = points.min(axis=0), points.max(axis=0)
    if keep:
        limits = np.array([ax.get_xlim(), ax.get_ylim(), ax.get_zlim()])
        lower, upper = np.minimum(lower, limits[:, 0]), np.maximum(upper, limits[:, 1])
    centre, half = (lower + upper) / 2.0, np.max(upper - lower) / 2.0
    ax.set(
        xlim=(centre[0] - half, centre[0] + half),
        ylim=(centre[1] - half, centre[1] + half),
        zlim=(centre[2] - half, centre[2] + half),
    )
    ax.set_box_aspect((1.0, 1.0, 1.0))


def plot(
    subject: Any,
    *,
    kind: str = "band",
    ax: Axes3D | None = None,
    width: float = 0.25,
    **style: Any,
) -> Axes3D:
    """Draw a ring, or a motion as the paths of its vertices.

    ``subject`` is a ``Kaleidocycle`` (or anything with ``binormals``, or a
    binormal array of shape ``(N + 1, 3)``) or a ``Motion``, which is drawn as
    its first frame together with the paths of its vertices; pass
    ``motion.aligned()`` to remove the rotation between frames.  ``kind`` is
    one of :data:`KINDS` and ``width`` the half-length of the hinges.
    ``style`` goes to matplotlib: to the
    ``Poly3DCollection`` of the band and the tetrahedra, to ``plot`` for the
    centre line and to ``quiver`` for the binormals.  Drawing on axes that
    already hold data enlarges their box to fit both.
    """

    ax = _axes(ax)
    keep = ax.has_data()
    if isinstance(subject, Motion):
        paths = _centred(subject.vertices)
        colours = plt.get_cmap("viridis")(np.linspace(0.0, 1.0, subject.n))
        for n, colour in enumerate(colours):
            ax.plot(*paths[:, n].T, color=colour, linewidth=1.0)
        vertices, binormals = paths[0], subject.binormals[0]
        points = paths.reshape(-1, 3)
    else:
        binormals = _binormals(subject)
        vertices = _centred(binormals_to_vertices(binormals))
        points = vertices
    _draw(ax, kind, vertices, binormals, width, style)
    _fit(ax, np.vstack((points, *_ends(vertices, binormals, width))), keep)
    return ax


def animate(
    motion: Motion,
    *,
    kind: str = "band",
    ax: Axes3D | None = None,
    width: float = 0.25,
    interval: int = 50,
    **style: Any,
) -> FuncAnimation:
    """A matplotlib animation of ``motion``, one frame per ring.

    The options are those of :func:`plot`; ``interval`` is the delay between
    frames in milliseconds.  Each ring is centred, the box fits all of them
    and the title shows the time.  Keep a reference to the returned animation
    while it plays; ``Motion.save`` writes it to a file.
    """

    ax = _axes(ax)
    frames = _centred(motion.vertices)
    ends = _ends(frames, motion.binormals, width)
    _fit(ax, np.vstack((frames, *ends)).reshape(-1, 3), ax.has_data())
    label = f"{motion.name}: " if motion.name else ""
    artists: list[Artist] = []

    def update(index: int) -> list[Artist]:
        for artist in artists:
            artist.remove()
        artists[:] = _draw(
            ax, kind, frames[index], motion.binormals[index], width, style
        )
        ax.set_title(f"{label}t = {motion.times[index]:.4g}")
        return artists

    return FuncAnimation(ax.figure, update, frames=len(motion), interval=interval)


# -- the printable net ------------------------------------------------------


def _apex(u: FloatArray, v: FloatArray, a: float, b: float) -> FloatArray:
    """The point ``w`` left of ``u -> v`` with ``|w - u| = a``, ``|w - v| = b``."""

    c = np.linalg.norm(v - u)
    cosine = np.clip((a * a + c * c - b * b) / (2.0 * a * c), -1.0, 1.0)
    along = (v - u) / c
    left = np.array([-along[1], along[0]])
    return u + a * cosine * along + a * np.sqrt(1.0 - cosine * cosine) * left


def _unfold(corners: FloatArray, u0: FloatArray, u1: FloatArray) -> list[FloatArray]:
    """Seven points of the unfolded tetrahedron ``corners`` from ``u0``, ``u1``.

    ``corners`` are the ends of two consecutive hinges, ``(top, bottom)`` of
    each; ``u0``, ``u1`` are the images of the first hinge.
    """

    def distance(i: int, j: int) -> float:
        return float(np.linalg.norm(corners[i] - corners[j]))

    a, b, c = distance(0, 1), distance(0, 2), distance(0, 3)
    d, e = distance(1, 2), distance(1, 3)
    u2 = _apex(u0, u1, b, d)
    u3 = _apex(u2, u1, a, e)
    u4 = _apex(u3, u1, c, a)
    u6 = _apex(u3, u4, a, b)
    u5 = _apex(u6, u4, d, a)
    return [u0, u1, u2, u3, u4, u5, u6]


def paper_model(
    ring: Any,
    *,
    ax: Axes | None = None,
    width: float = 0.25,
    facecolors: tuple[str, ...] = ("lightblue", "lightcoral", "lightgreen"),
    **style: Any,
) -> Axes:
    """The net of the tetrahedra of ``ring``, to print, cut and fold.

    The tetrahedra are those of ``plot(ring, kind="tetrahedra", width=width)``;
    each is unfolded into a strip of triangles glued to the previous one along
    their common hinge, coloured in turn by ``facecolors``.  ``style`` goes to
    the ``PolyCollection`` of the triangles.
    """

    binormals = _binormals(ring)
    top, bottom = _ends(binormals_to_vertices(binormals), binormals, width)
    n = len(binormals) - 1
    u0, u1 = np.zeros(2), np.array([2.0 * width, 0.0])
    triangles, colours = [], []
    for index in range(n):
        corners = np.array(
            [top[index], bottom[index], top[index + 1], bottom[index + 1]]
        )
        u = _unfold(corners, u0, u1)
        faces = [(0, 1, 2), (3, 1, 4)]
        if index < n - 1:
            faces += [(2, 1, 3), (3, 4, 6), (6, 4, 5)]
        triangles += [[u[i] for i in face] for face in faces]
        colours += [facecolors[index % len(facecolors)]] * len(faces)
        u0, u1 = u[2], u[3]
    if ax is None:
        ax = plt.figure().add_subplot()
    options = {"edgecolor": "black", "linewidth": 1.0, "alpha": 0.5} | style
    ax.add_collection(PolyCollection(triangles, facecolors=colours, **options))
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.set_axis_off()
    return ax
