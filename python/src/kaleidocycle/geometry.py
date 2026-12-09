"""Closed kaleidocycles and the geometry of their centre lines.

A kaleidocycle with ``N`` hinges is given by its binormals
``B[0], ..., B[N]`` with ``B[N] = sign * B[0]``: ``sign = 1`` for an oriented
ring and ``-1`` for an anti-oriented one, whose strip is a Moebius band.  The
unit tangent ``T[n]`` is ``B[n] x B[n+1]`` normalised, and the centre line has
the vertices ``gamma[n+1] = gamma[n] + T[n]`` with ``gamma[0] = 0``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .constraints import Constraints, is_regular, monodromy_sign

if TYPE_CHECKING:
    from .animation import Motion
    from .integrable import FramedPolygon
    from .rigidity import Mobility
    from .stationary import Stationary

FloatArray = NDArray[np.float64]

__all__ = [
    "Kaleidocycle",
    "binormals_to_tangents",
    "binormals_to_vertices",
    "self_linking",
    "tangents_to_vertices",
    "torsion_cosines",
    "twist",
    "vertices_to_binormals",
    "writhe",
]


def _rows(array: ArrayLike, name: str, minimum: int) -> FloatArray:
    values = np.asarray(array, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3 or values.shape[0] < minimum:
        raise ValueError(f"{name} must have shape (m, 3) with m >= {minimum}")
    return values


def _unit(rows: FloatArray, what: str) -> FloatArray:
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError(f"{what} must not vanish")
    return rows / norms


def binormals_to_tangents(binormals: ArrayLike) -> FloatArray:
    """Unit tangents ``T[n] = B[n] x B[n+1] / |B[n] x B[n+1]|``, shape ``(N, 3)``."""

    vectors = _rows(binormals, "binormals", 2)
    return _unit(np.cross(vectors[:-1], vectors[1:]), "adjacent binormal products")


def tangents_to_vertices(tangents: ArrayLike) -> FloatArray:
    """Vertices ``gamma[0] = 0``, ``gamma[n+1] = gamma[n] + T[n]``."""

    edges = _rows(tangents, "tangents", 1)
    return np.vstack((np.zeros(3), np.cumsum(edges, axis=0)))


def binormals_to_vertices(binormals: ArrayLike) -> FloatArray:
    """Vertices of the centre line, shape ``(N + 1, 3)``."""

    return tangents_to_vertices(binormals_to_tangents(binormals))


def vertices_to_binormals(vertices: ArrayLike) -> FloatArray:
    """Binormals of a closed equilateral centre line, up to a common sign.

    ``B[n]`` is the unit normal ``T[n-1] x T[n]`` of the corner at
    ``gamma[n]``, oriented so that ``T[n] = B[n] x B[n+1] / sin(mu)``; the
    first one points into the upper half-space.  The terminal binormal comes
    out as ``+B[0]`` or ``-B[0]`` and so determines the monodromy sign.  A
    straight corner does not determine its binormal and is rejected.
    """

    points = _rows(vertices, "vertices", 4)
    if np.linalg.norm(points[-1] - points[0]) > 1e-8 * max(1.0, np.ptp(points)):
        raise ValueError("the centre line is not closed")
    tangents = _unit(np.diff(points, axis=0), "edges")
    previous = np.roll(tangents, 1, axis=0)
    corners = np.cross(previous, tangents)
    binormals = _unit(np.vstack((corners, corners[:1])), "corner normals")
    if binormals[0, 2] < 0:
        binormals[0] *= -1.0
    for n in range(1, binormals.shape[0]):
        if np.dot(np.cross(binormals[n - 1], binormals[n]), tangents[n - 1]) < 0:
            binormals[n] *= -1.0
    return binormals


def torsion_cosines(binormals: ArrayLike) -> FloatArray:
    """The cosines ``<B[n], B[n+1]>``, shape ``(N,)``."""

    vectors = _rows(binormals, "binormals", 2)
    return np.einsum("ij,ij->i", vectors[:-1], vectors[1:])


def twist(binormals: ArrayLike) -> float:
    """Total twist ``Tw = sum(mu[n]) / (2 pi)`` of the binormal ribbon."""

    cosines = np.clip(torsion_cosines(binormals), -1.0, 1.0)
    return float(np.sum(np.arccos(cosines)) / (2.0 * np.pi))


def _solid_angle(
    a0: FloatArray, a1: FloatArray, b0: FloatArray, b1: FloatArray
) -> float:
    """Signed solid angle of the segments ``a0 a1`` and ``b0 b1`` (Levitt)."""

    r13, r14, r23, r24 = b0 - a0, b1 - a0, b0 - a1, b1 - a1
    faces = [
        np.cross(r13, r14),
        np.cross(r14, r24),
        np.cross(r24, r23),
        np.cross(r23, r13),
    ]
    normals = []
    for face in faces:
        size = np.linalg.norm(face)
        normals.append(face / size if size > 1e-12 else np.zeros(3))
    total = sum(
        np.arcsin(np.clip(np.dot(normals[k], normals[(k + 1) % 4]), -1.0, 1.0))
        for k in range(4)
    )
    orientation = np.dot(np.cross(b1 - b0, a1 - a0), r13)
    return float(total if orientation >= 0 else -total)


def writhe(vertices: ArrayLike) -> float:
    """Gauss writhe ``Wr`` of the closed polygon through ``vertices``.

    ``vertices`` has the terminal vertex repeated, shape ``(N + 1, 3)``; the
    writhe is the sum of the solid angles of the pairs of non-adjacent edges
    divided by ``2 pi``.
    """

    points = _rows(vertices, "vertices", 4)
    edges = points.shape[0] - 1
    total = 0.0
    for j in range(edges - 2):
        for i in range(j + 2, edges):
            if i == edges - 1 and j == 0:
                continue
            total += _solid_angle(points[i], points[i + 1], points[j], points[j + 1])
    return float(total / (2.0 * np.pi))


def self_linking(binormals: ArrayLike) -> float:
    """Normalised self-linking ``SL = Tw + Wr`` of the binormal ribbon.

    It is a half-integer on anti-oriented rings, whose single boundary has
    linking number ``2 SL`` with the centre line, and ``2 SL`` counts the
    half-twists of the strip in both cases.
    """

    return twist(binormals) + writhe(binormals_to_vertices(binormals))


@dataclass(frozen=True, eq=False)
class Kaleidocycle:
    """A closed kaleidocycle: binormals ``(N + 1, 3)`` and the monodromy sign.

    The ring must be closed (unit binormals with constant torsion and a closed
    centre line, to ``1e-6``) and regular (``0 < mu < pi`` and every bending
    angle in ``(-pi, pi)``).  ``Constraints(sign).project`` moves nearby data
    onto the closed rings.
    """

    binormals: FloatArray
    sign: int
    name: str = ""
    comment: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        constraints = Constraints(self.sign)
        array = np.array(_rows(self.binormals, "binormals", 4), dtype=float)
        constraints.vectors(array)
        residual = constraints.residual(array)
        if residual > 1e-6:
            raise ValueError(
                f"the binormals do not form a closed ring (residual {residual:.1e})"
            )
        array[-1] = self.sign * array[0]
        if not is_regular(array):
            raise ValueError("the ring has parallel binormals or a cusp")
        array.setflags(write=False)
        object.__setattr__(self, "binormals", array)
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    # -- construction -------------------------------------------------------

    @classmethod
    def from_binormals(
        cls, binormals: ArrayLike, *, sign: int | None = None, **fields: Any
    ) -> Kaleidocycle:
        """The ring of ``binormals``; the sign is read from the terminal row."""

        vectors = np.asarray(binormals, dtype=float)
        return cls(vectors, monodromy_sign(vectors) if sign is None else sign, **fields)

    @classmethod
    def from_vertices(cls, vertices: ArrayLike, **fields: Any) -> Kaleidocycle:
        """The ring with a given closed equilateral centre line."""

        return cls.from_binormals(vertices_to_binormals(vertices), **fields)

    @classmethod
    def from_curvatures(
        cls,
        curvatures: ArrayLike,
        torsion_angle: float,
        *,
        sign: int,
        initial_frame: ArrayLike | None = None,
        **fields: Any,
    ) -> Kaleidocycle:
        """The ring reconstructed from ``kappa``, ``mu`` and ``sign``."""

        from .integrable import reconstruct_framed_polygon

        polygon = reconstruct_framed_polygon(
            curvatures, torsion_angle, sign=sign, initial_frame=initial_frame
        )
        return cls(polygon.binormals, sign, **fields)

    @classmethod
    def random(
        cls,
        n: int,
        *,
        sign: int,
        torsion_angle: float | None = None,
        half_twists: int | None = None,
        seed: int | None = None,
        **fields: Any,
    ) -> Kaleidocycle:
        """A generic closed ring, projected from a perturbed twisted circle.

        See :meth:`Constraints.random`: the ring keeps away from cusps and
        usually has ``2 SL = half_twists``.
        """

        binormals = Constraints(sign, torsion_angle).random(
            n, half_twists=half_twists, seed=seed
        )
        return cls(binormals, sign, **fields)

    @classmethod
    def minimise(
        cls,
        n: int,
        *,
        sign: int,
        objective: Any = None,
        maximise: bool = False,
        seed: int | None = None,
        **options: Any,
    ) -> Kaleidocycle:
        """A ring with ``n`` hinges minimising (or maximising) an objective.

        Starts from :meth:`random` (with ``seed`` and, if given among the
        options, the ``torsion_angle``) and raises ``RuntimeError`` unless a
        stationary ring is reached.  See :func:`kaleidocycle.solvers.minimise`
        for the objectives and options; the default objective depends on ``n``
        and ``sign``.
        """

        from .solvers import minimise

        start = cls.random(
            n, sign=sign, torsion_angle=options.get("torsion_angle"), seed=seed
        )
        result = minimise(
            start.binormals,
            sign=sign,
            objective=objective,
            maximise=maximise,
            **options,
        )
        if not result.success:
            raise RuntimeError(f"no stationary ring was reached: {result.message}")
        return result.kaleidocycle

    @classmethod
    def sample(cls, name: str) -> Kaleidocycle:
        """A ring of the bundled sample catalogue."""

        from .samples import load_sample

        return load_sample(name)

    @classmethod
    def load(cls, path: Any) -> Kaleidocycle:
        """A ring read from a JSON file."""

        from .io import import_json

        return import_json(path)

    def save(self, path: Any) -> None:
        """Write the ring to a JSON file."""

        from .io import export_json

        export_json(self, path)

    def with_binormals(self, binormals: ArrayLike) -> Kaleidocycle:
        """The same ring data (name, comment, metadata) at other binormals."""

        return replace(self, binormals=np.asarray(binormals, dtype=float))

    # -- geometry -----------------------------------------------------------

    @property
    def n(self) -> int:
        """Number of hinges ``N``."""

        return self.binormals.shape[0] - 1

    @property
    def constraints(self) -> Constraints:
        """The constraints of closed rings with this sign and free torsion."""

        return Constraints(self.sign)

    @cached_property
    def framed_polygon(self) -> FramedPolygon:
        """Curvatures, torsion angle and moving frames (the integrable data)."""

        from .integrable import framed_polygon_from_binormals

        return framed_polygon_from_binormals(self.binormals, sign=self.sign)

    @property
    def curvatures(self) -> FloatArray:
        """Cayley curvatures ``kappa[n] = 2 tan(phi[n] / 2)``, shape ``(N,)``."""

        return self.framed_polygon.curvatures

    @property
    def angles(self) -> FloatArray:
        """Bending angles ``phi[n]``, shape ``(N,)``."""

        return self.framed_polygon.angles

    @property
    def torsion_angle(self) -> float:
        """The common angle ``mu`` between adjacent binormals."""

        return self.framed_polygon.torsion_angle

    @property
    def tangents(self) -> FloatArray:
        """Unit edge tangents, shape ``(N, 3)``."""

        return self.framed_polygon.tangents

    @property
    def normals(self) -> FloatArray:
        """Normals ``B[n] x T[n]``, shape ``(N, 3)``."""

        return self.framed_polygon.normals[:-1]

    @property
    def vertices(self) -> FloatArray:
        """Vertices of the centre line with ``gamma[0] = 0``, shape ``(N + 1, 3)``."""

        return self.framed_polygon.vertices

    @property
    def twist(self) -> float:
        """Total twist ``Tw = N mu / (2 pi)``."""

        return twist(self.binormals)

    @cached_property
    def writhe(self) -> float:
        """Gauss writhe of the centre line."""

        return writhe(self.vertices)

    @property
    def self_linking(self) -> float:
        """Normalised self-linking ``SL = Tw + Wr``."""

        return self.twist + self.writhe

    @cached_property
    def stationary(self) -> Stationary:
        """The curvatures as a sequence of the stationary recurrence.

        ``D[n] (kappa[n-1] + kappa[n+1]) = lambda kappa[n]`` with the
        least-squares multiplier ``lambda``.  A critical ring solves it, with
        ``stationary.torsion_angle`` equal to its torsion angle; ``residual``
        measures how far a generic ring is from one.
        """

        from .stationary import Stationary

        return Stationary.from_curvatures(self.curvatures, sign=self.sign)

    # -- motions and analysis -----------------------------------------------

    def flow(
        self, j: int, times: ArrayLike, *, rtol: float = 1e-10, atol: float = 1e-12
    ) -> Motion:
        """The motion of the ring under the flow ``X^(j)``, sampled at ``times``.

        ``times[0]`` is the time of this pose; the frame of ``B[0]`` stays fixed.
        """

        from .animation import Motion
        from .integrable import integrate_curvature_flow

        polygon = self.framed_polygon
        evolution = integrate_curvature_flow(
            polygon.curvatures,
            polygon.torsion_angle,
            times,
            flow=j,
            sign=self.sign,
            initial_frame=polygon.frames[0],
            rtol=rtol,
            atol=atol,
        )
        frames = [
            configuration.binormals for configuration in evolution.configurations()
        ]
        return Motion(
            np.stack(frames), self.sign, times=evolution.times, flow=j, name=self.name
        )

    def mobility(self, *, fixed_torsion: bool = False) -> Mobility:
        """Infinitesimal motions and self-stresses (see ``rigidity.mobility``)."""

        from .rigidity import mobility

        angle = self.torsion_angle if fixed_torsion else None
        return mobility(self.binormals, sign=self.sign, torsion_angle=angle)

    def report(self) -> str:
        """A human-readable summary of the ring."""

        from .report import format_report

        return format_report(self)

    def plot(self, **options: Any) -> Any:
        """Draw the ring (see ``visualization.plot``)."""

        from .visualization import plot

        return plot(self, **options)

    def __repr__(self) -> str:
        label = f"{self.name!r}, " if self.name else ""
        return (
            f"Kaleidocycle({label}n={self.n}, sign={self.sign}, "
            f"torsion_angle={self.torsion_angle:.6g})"
        )
