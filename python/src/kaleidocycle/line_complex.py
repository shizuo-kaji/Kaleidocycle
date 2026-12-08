"""Line geometry of the hinges and the height vector of a critical ring.

A regular closed configuration is critical for the torsion exactly when its
curvature is a height function on the hinge directions,

    kappa[n] = <V, B[n]>   for one vector V,

and exactly when its ``N`` hinge lines belong to one linear line complex,
that is, when the ``N x 6`` matrix of their Pluecker vectors
``(B[n], gamma[n] x B[n])`` has rank five instead of six.  The annihilating
vector is a wrench carried around the ring in equilibrium (a state of
self-stress).  Its force is ``s V`` and its moment is ``W - c V``, where

    W = 2 s T[n] + kappa[n] B[n+1] + s gamma[n] x V

does not depend on ``n``.  On the stationary recurrence with multiplier
``lambda`` the same vector is the angular velocity of the stationary
combination of the first two mKdV flows:

    F[n] (w2[n] - lambda w1[n]) = -s^2 V.

All functions take a :class:`~kaleidocycle.integrable.FramedPolygon` with
unit edges, as returned by ``EllipticFamily.configuration`` or
``framed_polygon_from_binormals``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .integrable import FramedPolygon, lift_coefficients

FloatArray = NDArray[np.float64]

__all__ = [
    "LineComplex",
    "critical_wrench",
    "height_vector",
    "hinge_line_complex",
    "hinge_plucker_matrix",
    "kinematic_residuals",
    "kirchhoff_constant",
    "stationary_angular_velocity",
]


def _torsion(configuration: FramedPolygon) -> tuple[float, float]:
    mu = float(configuration.torsion_angle)
    return float(np.cos(mu)), float(np.sin(mu))


def kinematic_residuals(
    configuration: FramedPolygon,
) -> tuple[FloatArray, FloatArray]:
    """Residuals of the two kinematic identities at the vertices ``1..N-1``.

    The identities are

        T[n] - T[n-1] = -(kappa[n] / 2s) (B[n+1] - B[n-1]),
        B[n+1] + B[n-1] - 2c B[n] = (s kappa[n] / 2) (T[n] + T[n-1]).

    They hold at every regular vertex, with or without closure.  Each
    returned array has shape ``(N - 1, 3)``.
    """

    c, s = _torsion(configuration)
    kappa = configuration.curvatures[1:, None]
    tangent = configuration.tangents
    binormal = configuration.binormals
    t_now, t_prev = tangent[1:], tangent[:-1]
    b_next, b_now, b_prev = binormal[2:], binormal[1:-1], binormal[:-2]
    first = t_now - t_prev + kappa / (2.0 * s) * (b_next - b_prev)
    second = b_next + b_prev - 2.0 * c * b_now - s * kappa / 2.0 * (t_now + t_prev)
    return first, second


def height_vector(configuration: FramedPolygon) -> tuple[FloatArray, float]:
    """Least-squares vector ``V`` with ``<V, B[n]> = kappa[n]`` and its residual.

    The residual is ``max_n |<V, B[n]> - kappa[n]|``.  It vanishes exactly at
    the torsion-critical configurations; there ``-V / (2N)`` is the Lagrange
    multiplier of the closing constraint.
    """

    binormal = configuration.binormals[:-1]
    kappa = configuration.curvatures
    vector, *_ = np.linalg.lstsq(binormal, kappa, rcond=None)
    residual = float(np.max(np.abs(binormal @ vector - kappa)))
    return vector, residual


def hinge_plucker_matrix(configuration: FramedPolygon) -> FloatArray:
    """Pluecker vectors ``(B[n], gamma[n] x B[n])`` of the hinge lines.

    The result has shape ``(N, 6)``.  Its rank does not depend on the choice
    of origin or on the orientation of the individual hinges.
    """

    binormal = configuration.binormals[:-1]
    vertex = configuration.vertices[:-1]
    return np.hstack((binormal, np.cross(vertex, binormal)))


@dataclass(frozen=True, slots=True)
class LineComplex:
    """Singular value data of the hinge Pluecker matrix.

    ``moment`` and ``force`` form the unit right singular vector for the
    smallest singular value, ordered as the Pluecker vectors are:
    ``<moment, B[n]> + <force, gamma[n] x B[n]>`` is the reciprocal product
    with the ``n``-th hinge, and ``residual`` is its largest absolute value.
    """

    singular_values: FloatArray
    moment: FloatArray
    force: FloatArray
    residual: float
    rank: int

    @property
    def is_critical(self) -> bool:
        """Whether the hinge lines lie in a linear line complex."""

        return self.rank < 6


def hinge_line_complex(
    configuration: FramedPolygon, *, tolerance: float = 1e-9
) -> LineComplex:
    """Best linear line complex through the hinge lines.

    ``rank`` counts the singular values above ``tolerance`` times the largest
    one.  It is five at a regular closed torsion-critical configuration and
    six at every other regular closed configuration.
    """

    plucker = hinge_plucker_matrix(configuration)
    _, singular_values, rows = np.linalg.svd(plucker)
    null = rows[-1]
    residual = float(np.max(np.abs(plucker @ null)))
    rank = int(np.sum(singular_values > tolerance * singular_values[0]))
    return LineComplex(
        singular_values, null[:3].copy(), null[3:].copy(), residual, rank
    )


def kirchhoff_constant(
    configuration: FramedPolygon, vector: FloatArray | None = None
) -> FloatArray:
    """The vectors ``2 s T[n] + kappa[n] B[n+1] + s gamma[n] x V``.

    ``vector`` defaults to :func:`height_vector`.  At a torsion-critical
    configuration all ``N`` rows agree; their common value is the constant of
    the discrete Kirchhoff equation.
    """

    c, s = _torsion(configuration)
    if vector is None:
        vector, _ = height_vector(configuration)
    kappa = configuration.curvatures[:, None]
    tangent = configuration.tangents
    b_next = configuration.binormals[1:]
    vertex = configuration.vertices[:-1]
    return 2.0 * s * tangent + kappa * b_next + s * np.cross(vertex, vector)


def critical_wrench(configuration: FramedPolygon) -> tuple[FloatArray, FloatArray]:
    """Moment ``W - c V`` and force ``s V`` of the self-stress.

    These are the closed formulas for the line complex of a torsion-critical
    configuration; ``W`` is averaged over the vertices.  The pair is not
    normalised and is meaningful only when :func:`height_vector` has a small
    residual.
    """

    c, s = _torsion(configuration)
    vector, _ = height_vector(configuration)
    constant = kirchhoff_constant(configuration, vector).mean(axis=0)
    return constant - c * vector, s * vector


def stationary_angular_velocity(
    configuration: FramedPolygon, multiplier: float
) -> FloatArray:
    """World-frame angular velocities ``F[n] (w2[n] - multiplier * w1[n])``.

    ``w1`` and ``w2`` are the angular lifts of the first two mKdV flows.  On
    the stationary recurrence with this multiplier the ``N`` rows agree and
    equal ``-s^2 V``.
    """

    lifts = [
        lift_coefficients(
            configuration.curvatures,
            configuration.torsion_angle,
            flow=flow,
            sign=configuration.sign,
        ).angular
        for flow in ("mkdv1", "mkdv2")
    ]
    local = lifts[1] - float(multiplier) * lifts[0]
    return np.einsum("nij,nj->ni", configuration.frames[:-1], local)
