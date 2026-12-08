"""Closure of a ring as a spectral condition.

For a twisted-periodic curvature sequence and a spectral angle ``nu``, let
``F[N](nu)`` be the frame transported once around the chain with the same
curvature and torsion angle ``nu``, starting from the identity.  The twisted
holonomy and the closing defect are

    Hol(nu) = F[N](nu) H_sigma,        D(nu) = 3 - tr Hol(nu).

The defect equals ``|F[N](nu) - H_sigma|^2 / 2`` and, on the unit circle
``zeta = exp(i nu / 2)``, the discriminant ``4 - sigma Delta_sigma(zeta)^2``
of the twisted Ablowitz--Ladik monodromy.  It is a trigonometric polynomial
in ``nu`` and it is conserved by every flow of the hierarchy.

At a torsion angle ``mu``:

* ``D(mu) = 0`` exactly when the chain has frame monodromy, and then
  ``D(nu) = |gamma[N] - gamma[0]|^2 (nu - mu)^2 + ...``;
* the ring is closed exactly when ``D`` vanishes to order four, and then
  ``D(nu) = |A|^2 (nu - mu)^4 + ...`` with ``A`` the vector area of the
  centre line.

The order of vanishing is always even.

The axis of the holonomy generates the flows.  Let ``a(R)`` be the axial
vector of the skew part of a rotation ``R`` (``sin(theta)`` times the unit
axis), and carry ``a(Hol(eta))`` into the moving frames of the chain with
torsion angle ``eta``:

    a[n] = F[n](eta)^T a(Hol(eta)),      a[n+1] = L[n+1](eta)^T a[n].

Then ``dD(eta)/dphi[n] = 2 a[n,3]``, and

    X[n] = a[n,2] + kappa[n] a[n,1] / 2

is the Hamiltonian vector field of ``-D(eta) / (4 sin(eta))``.  It preserves
``D(nu)`` for every ``nu``, so the closing defects at different angles are
in involution, and its angular lift at a torsion angle ``mu`` is

    (sin(mu) (a[n,1], a[n,2], 0) + sin(eta) (0, 0, a[n,3]))
        / (2 (cos(eta) - cos(mu)))  +  (0, 0, a[n,2] / 2).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .integrable import (
    FramedPolygon,
    LiftCoefficients,
    curvature_angles,
    curvature_weights,
    reconstruct_framed_polygon,
    rotation_1,
    rotation_3,
    twisted_shift,
    twisted_trace_polynomial,
)

FloatArray = NDArray[np.float64]

__all__ = [
    "closing_defect",
    "closing_defect_derivatives",
    "closing_defect_field",
    "closing_defect_gradient",
    "closing_order",
    "generating_lax_vector",
    "generating_lift",
    "holonomy_axis",
    "twisted_holonomy",
    "vector_area",
    "vector_area_velocity",
]


def _twist(sign: int) -> FloatArray:
    if sign not in (1, -1):
        raise ValueError("sign must be 1 or -1")
    return np.diag([1.0, float(sign), float(sign)])


def twisted_holonomy(
    curvatures: ArrayLike, spectral_angle: float, *, sign: int = 1
) -> FloatArray:
    """The rotation ``F[N](nu) H_sigma`` for the spectral angle ``nu``.

    It is the identity exactly when the chain with these curvatures and
    torsion angle ``nu`` has frame monodromy ``H_sigma``.
    """

    chain = reconstruct_framed_polygon(curvatures, spectral_angle, sign=sign)
    return chain.frames[-1] @ _twist(sign)


def _defect_laurent(curvatures: ArrayLike, sign: int) -> tuple[FloatArray, FloatArray]:
    """Exponents ``k`` and coefficients of ``D(nu) = sum c[k] exp(i k nu)``."""

    _twist(sign)
    trace = twisted_trace_polynomial(curvatures, sign=sign)
    n_sites = trace.size - 1
    # 4 - sigma Delta^2 = lambda^-N (4 lambda^N - sigma P(lambda)^2).
    numerator = -float(sign) * np.polymul(trace, trace)
    numerator[n_sites] += 4.0
    exponents = np.arange(n_sites, -n_sites - 1, -1, dtype=float)
    return exponents, numerator


def closing_defect(
    curvatures: ArrayLike, spectral_angle: ArrayLike, *, sign: int = 1
) -> FloatArray:
    """The closing defect ``D(nu) = 3 - tr Hol(nu)`` at one or several angles.

    It is evaluated from the trace of the twisted Ablowitz--Ladik monodromy,
    as ``4 - sigma Delta_sigma(exp(i nu / 2))^2``, and takes values in
    ``[0, 4]``.  The result has the shape of ``spectral_angle``.
    """

    exponents, coefficients = _defect_laurent(curvatures, sign)
    angles = np.asarray(spectral_angle, dtype=float)
    phases = np.exp(1j * angles[..., None] * exponents)
    return np.asarray((phases @ coefficients).real, dtype=float)


def closing_defect_derivatives(
    curvatures: ArrayLike,
    torsion_angle: float,
    *,
    sign: int = 1,
    order: int = 4,
) -> FloatArray:
    """Derivatives ``D, D', ..., D^(order)`` of the closing defect at an angle.

    At a closed ring the first four entries vanish and the last of the
    default five is ``24 |A|^2``, with ``A`` the vector area of the centre
    line.  With frame monodromy alone, ``D'' = 2 |gamma[N] - gamma[0]|^2``.
    """

    if order < 0:
        raise ValueError("order must be non-negative")
    exponents, coefficients = _defect_laurent(curvatures, sign)
    phases = coefficients * np.exp(1j * exponents * float(torsion_angle))
    powers = (1j * exponents)[None, :] ** np.arange(order + 1)[:, None]
    return np.asarray((powers @ phases).real, dtype=float)


def closing_order(
    curvatures: ArrayLike,
    torsion_angle: float,
    *,
    sign: int = 1,
    tolerance: float = 1e-8,
    max_order: int = 6,
) -> int:
    """Order of vanishing of the closing defect at ``torsion_angle``.

    The value is ``0`` without frame monodromy, ``2`` with frame monodromy
    and an open centre line, and at least ``4`` for a closed ring; ``6``
    means in addition that the vector area vanishes.  A derivative of order
    ``m`` counts as zero when it is below ``tolerance * N**m``, and the
    result is capped at ``max_order``.
    """

    derivatives = closing_defect_derivatives(
        curvatures, torsion_angle, sign=sign, order=max_order - 1
    )
    n_sites = float(np.asarray(curvatures).size)
    scale = float(tolerance) * n_sites ** np.arange(max_order)
    nonzero = np.flatnonzero(np.abs(derivatives) > scale)
    return int(nonzero[0]) if nonzero.size else int(max_order)


def vector_area(configuration: FramedPolygon) -> FloatArray:
    """Vector area ``(1/2) sum gamma[n] x gamma[n+1]`` of the centre line.

    For a closed centre line it does not depend on the origin.
    """

    vertex = configuration.vertices
    return 0.5 * np.sum(np.cross(vertex[:-1], vertex[1:]), axis=0)


def vector_area_velocity(
    configuration: FramedPolygon, vertex_velocity: ArrayLike
) -> FloatArray:
    """Rate of change of the vector area of a closed centre line.

    ``vertex_velocity`` holds the world-frame velocities of the vertices
    ``0..N-1`` (a terminal row repeating the first is ignored).  The result
    is ``(1/2) sum velocity[n] x (T[n] + T[n-1])``.  It vanishes for the
    lifted velocities of every flow of the hierarchy.
    """

    tangent = configuration.tangents
    n_sites = tangent.shape[0]
    velocity = np.asarray(vertex_velocity, dtype=float)[:n_sites]
    if velocity.shape != (n_sites, 3):
        raise ValueError("vertex_velocity must have shape (N, 3) or (N + 1, 3)")
    return 0.5 * np.sum(
        np.cross(velocity, tangent + np.roll(tangent, 1, axis=0)), axis=0
    )


def holonomy_axis(
    curvatures: ArrayLike, source_angle: float, *, sign: int = 1
) -> FloatArray:
    """Axial vector of the twisted holonomy in the moving frames.

    Row ``n`` is ``a[n] = F[n](eta)^T a(Hol(eta))`` for ``n = 0, ..., N-1``,
    where ``F[0]`` is the identity, ``eta`` is ``source_angle`` (any real
    number) and ``a(R)`` is the vector with ``R - R^T = 2 Omega(a(R))``.
    The sequence satisfies ``a[n+1] = L[n+1](eta)^T a[n]`` and
    ``a[n+N] = H_sigma a[n]``, and ``|a[n]|`` is the sine of the rotation
    angle of the holonomy.
    """

    kappa = np.asarray(curvatures, dtype=float)
    twist = _twist(sign)
    angles = curvature_angles(twisted_shift(kappa, 1, sign=sign))
    torsion_rotation = rotation_1(float(source_angle))
    frames = np.empty((kappa.size + 1, 3, 3), dtype=float)
    frames[0] = np.eye(3)
    for index, angle in enumerate(angles):
        frames[index + 1] = frames[index] @ torsion_rotation @ rotation_3(angle)
    skew = frames[-1] @ twist
    skew = 0.5 * (skew - skew.T)
    axis = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
    return np.einsum("nji,j->ni", frames[:-1], axis)


def closing_defect_gradient(
    curvatures: ArrayLike, source_angle: float, *, sign: int = 1
) -> FloatArray:
    """Gradient of the closing defect ``D(eta)`` in the curvatures.

    It equals ``2 a[n,3] / (1 + kappa[n]^2 / 4)`` for the holonomy axis
    ``a``; in the angles ``phi[n]`` the gradient is ``2 a[n,3]``.
    """

    axis = holonomy_axis(curvatures, source_angle, sign=sign)
    return 2.0 * axis[:, 2] / curvature_weights(curvatures)


def closing_defect_field(
    curvatures: ArrayLike, source_angle: float, *, sign: int = 1
) -> FloatArray:
    """The generating flow ``a[n,2] + kappa[n] a[n,1] / 2`` of the holonomy axis.

    It is the Hamiltonian vector field of ``-D(eta) / (4 sin(eta))`` for the
    Poisson operator of the hierarchy.  It preserves the closing defect at
    every angle, hence every closed configuration space, and it commutes
    with all flows of the hierarchy.
    """

    kappa = np.asarray(curvatures, dtype=float)
    axis = holonomy_axis(kappa, source_angle, sign=sign)
    return axis[:, 1] + 0.5 * kappa * axis[:, 0]


def _pole(spectral_angle: float, source_angle: float) -> float:
    gap = 2.0 * (np.cos(source_angle) - np.cos(spectral_angle))
    if gap == 0.0:
        raise ValueError("the spectral and source angles have the same cosine")
    return 1.0 / gap


def generating_lax_vector(
    axis: ArrayLike, spectral_angle: float, source_angle: float
) -> FloatArray:
    """Lax vectors of the generating flow of a transported sequence.

    ``axis`` holds vectors with ``a[n+1] = L[n+1](eta)^T a[n]``.  Row ``n``
    of the result is

        (sin(nu) (a[n,1], a[n,2], 0) + sin(eta) (0, 0, a[n,3]))
            / (2 (cos(eta) - cos(nu)))  +  (0, 0, a[n,2] / 2),

    the angular lift at the spectral angle ``nu`` of the curvature
    evolution ``a[n,2] + kappa[n] a[n,1] / 2``.  It has a simple pole at
    ``cos(nu) = cos(eta)``.
    """

    vectors = np.asarray(axis, dtype=float)
    if vectors.ndim != 2 or vectors.shape[1] != 3:
        raise ValueError("axis must have shape (N, 3)")
    nu, eta = float(spectral_angle), float(source_angle)
    scale = np.array([np.sin(nu), np.sin(nu), np.sin(eta)]) * _pole(nu, eta)
    result = vectors * scale
    result[:, 2] += 0.5 * vectors[:, 1]
    return result


def generating_lift(
    curvatures: ArrayLike,
    torsion_angle: float,
    source_angle: float,
    *,
    sign: int = 1,
) -> LiftCoefficients:
    """Moving-frame lift of the flow of the closing defect ``D(eta)``.

    The angular coefficients are :func:`generating_lax_vector` for the
    holonomy axis at the torsion angle, and the vertex coefficients are
    their derivatives in that angle.  On a closed ring the lifted motion
    keeps the ring closed and its vector area constant.
    """

    mu, eta = float(torsion_angle), float(source_angle)
    axis = holonomy_axis(curvatures, eta, sign=sign)
    pole = _pole(mu, eta)
    planar = np.array([1.0, 1.0, 0.0])
    angular = generating_lax_vector(axis, mu, eta)
    # d/dmu of 1 / (2 (cos(eta) - cos(mu))) is -2 sin(mu) pole^2.
    vertex = np.cos(mu) * pole * planar * axis - 2.0 * np.sin(mu) * pole**2 * (
        np.array([np.sin(mu), np.sin(mu), np.sin(eta)]) * axis
    )
    return LiftCoefficients(vertex=vertex, angular=angular)
