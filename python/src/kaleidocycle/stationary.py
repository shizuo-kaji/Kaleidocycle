"""The stationary recurrence, its Lax vector and the proportional flows.

A real sequence satisfies the stationary recurrence with multiplier
``lambda``,

    D[n] (kappa[n-1] + kappa[n+1]) = lambda kappa[n],
    D[n] = 1 + kappa[n]^2 / 4,

exactly when the *stationary Lax vector*

    a[n](nu) = (lambda - 2 cos(nu) - kappa[n] kappa[n+1] / 2,
                cos(nu) kappa[n] - kappa[n+1],
                sin(nu) kappa[n])

is transported, ``a[n+1](nu) = L[n+1](nu)^T a[n](nu)``, at one angle and
then at every angle ``nu``.  Its squared length is

    (lambda - 2 cos(nu))^2 + 4 (J - 1),
    J = D[n] D[n+1] - lambda kappa[n] kappa[n+1] / 4,

so the invariant ``J`` of the recurrence is the length of a transported
vector, and its generating flow ``a[n,2] + kappa[n] a[n,1] / 2`` is minus
the first mKdV field.

For a twisted-periodic solution the stationary Lax vector spans the axis of
the twisted holonomy at every angle.  The Hamiltonian field of every
spectral function is therefore a multiple of the first mKdV field there:

    X^(j) = beta[j] X^(1),
    sum_j beta[j] t^(j-1)
        = (1 - 2 lambda t + (lambda^2 + 4 (J - 1)) t^2)^(-1/2),

and, for anti-oriented rings,

    X^sG = -(1 - cos(mu)) / chi X^(1),
    a[n](0) = -2 chi (cos u[n], sin u[n], 0).

At the torsion angle ``mu`` of a chain with these curvatures, closed or not,
the Lax vector is fixed in space.  With ``s = sin(mu)`` and ``c = cos(mu)``,

    V = F[n] a[n](mu) / s,
    W = 2 s T[n] + kappa[n] B[n+1] + s gamma[n] x V

do not depend on ``n``: they are the axis and the moment of the chain, with

    <V, B[n]> = kappa[n],    s^2 |V|^2 = (lambda - 2c)^2 + 4 (J - 1),
    <W, V> = 2 (lambda - 2c).

If the chain has frame monodromy, ``gamma[N] - gamma[0]`` is parallel to
``V`` and ``s <gamma[N] - gamma[0], V> = N (lambda - 2c) - E2``, so the chain
closes exactly when ``lambda = 2c + E2 / N``.  On a closed ring, which is
then critical for the torsion angle, the vector area ``A`` of the centre
line satisfies ``<V, A> = N``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .holonomy import holonomy_axis
from .integrable import (
    FramedPolygon,
    curvature_weights,
    second_hamiltonian,
    sine_gordon_potential,
    twisted_shift,
)

FloatArray = NDArray[np.float64]

__all__ = [
    "AxialProjection",
    "StationaryAxis",
    "axial_advance",
    "axial_angles",
    "axial_projection",
    "closing_defect_proportionality",
    "flow_proportionality",
    "sine_gordon_proportionality",
    "stationary_axis",
    "stationary_invariant",
    "stationary_lax_vector",
]


def _curvatures(curvatures: ArrayLike) -> FloatArray:
    kappa = np.asarray(curvatures, dtype=float)
    if kappa.ndim != 1 or kappa.size < 3:
        raise ValueError("curvatures must be one-dimensional with at least 3 entries")
    return kappa


def stationary_lax_vector(
    curvatures: ArrayLike,
    multiplier: float,
    spectral_angle: float,
    *,
    sign: int = 1,
) -> FloatArray:
    """Stationary Lax vectors ``a[0](nu), ..., a[N-1](nu)`` as rows.

    The sequence is transported at the angle ``nu`` exactly when the
    curvatures satisfy the stationary recurrence with this multiplier.  For
    a twisted-periodic solution ``a[n+N] = H_sigma a[n]``, and ``a[0]`` is
    fixed by the twisted holonomy at ``nu``.
    """

    kappa = _curvatures(curvatures)
    following = twisted_shift(kappa, 1, sign=sign)
    cosine, sine = np.cos(float(spectral_angle)), np.sin(float(spectral_angle))
    return np.column_stack(
        (
            float(multiplier) - 2.0 * cosine - 0.5 * kappa * following,
            cosine * kappa - following,
            sine * kappa,
        )
    )


def stationary_invariant(
    curvatures: ArrayLike, multiplier: float, *, sign: int = 1
) -> float:
    """The invariant ``J = D[n] D[n+1] - lambda kappa[n] kappa[n+1] / 4``.

    On the stationary recurrence the ``N`` values agree; their mean is
    returned.  ``qrt_invariant`` gives the individual values.
    """

    kappa = _curvatures(curvatures)
    weights = curvature_weights(kappa)
    following = twisted_shift(kappa, 1, sign=sign)
    values = (
        weights * twisted_shift(weights, 1)
        - 0.25 * float(multiplier) * kappa * following
    )
    return float(np.mean(values))


def flow_proportionality(multiplier: float, invariant: float, count: int) -> FloatArray:
    """Constants ``beta[1], ..., beta[count]`` with ``X^(j) = beta[j] X^(1)``.

    They are the Taylor coefficients of
    ``(1 - 2 lambda t + (lambda^2 + 4 (J - 1)) t^2)^(-1/2)``, that is,
    ``beta[j] = w^(j-1) P[j-1](lambda / w)`` with the Legendre polynomials
    ``P`` and ``w^2 = lambda^2 + 4 (J - 1)``.  Thus ``beta[1] = 1``,
    ``beta[2] = lambda`` and ``beta[3] = lambda^2 - 2 (J - 1)``.  The
    relation holds at every twisted-periodic solution of the stationary
    recurrence with multiplier ``lambda`` and invariant ``J``.
    """

    size = int(count)
    if size < 1:
        raise ValueError("count must be positive")
    lam = float(multiplier)
    squared = lam * lam + 4.0 * (float(invariant) - 1.0)
    beta = np.empty(size, dtype=float)
    beta[0] = 1.0
    if size > 1:
        beta[1] = lam
    for degree in range(1, size - 1):
        beta[degree + 1] = (
            (2 * degree + 1) * lam * beta[degree] - degree * squared * beta[degree - 1]
        ) / (degree + 1)
    return beta


def sine_gordon_proportionality(
    curvatures: ArrayLike, multiplier: float, torsion_angle: float
) -> float:
    """The constant ``r`` with ``X^sG = r X^(1)`` on an anti-periodic solution.

    At the angle zero the stationary Lax vector is
    ``a[n](0) = -2 chi (cos u[n], sin u[n], 0)`` for the sine--Gordon
    potential ``u``, with ``chi^2 = (1 - lambda / 2)^2 + J - 1``, and
    ``r = -(1 - cos(mu)) / chi``.  ``chi`` vanishes only at the zero
    sequence, where both fields vanish.
    """

    kappa = _curvatures(curvatures)
    potential = sine_gordon_potential(kappa, sign=-1)
    lax = stationary_lax_vector(kappa, multiplier, 0.0, sign=-1)
    chi = -0.5 * float(
        np.mean(lax[:, 0] * np.cos(potential) + lax[:, 1] * np.sin(potential))
    )
    if chi == 0.0:
        raise ValueError("the stationary Lax vector vanishes at the angle zero")
    return -(1.0 - float(np.cos(torsion_angle))) / chi


def closing_defect_proportionality(
    curvatures: ArrayLike,
    multiplier: float,
    source_angle: float,
    *,
    sign: int = 1,
) -> float:
    """The constant ``r`` with ``closing_defect_field(eta) = r X^(1)``.

    The axial vector of the twisted holonomy at ``eta`` is ``m a[n](eta)``
    for the stationary Lax vector ``a``, and ``r = -m``.  It vanishes when
    the holonomy at ``eta`` is the identity or a half-turn.
    """

    kappa = _curvatures(curvatures)
    lax = stationary_lax_vector(kappa, multiplier, source_angle, sign=sign)
    squared = float(np.sum(lax * lax))
    if squared == 0.0:
        raise ValueError("the stationary Lax vector vanishes at this angle")
    axis = holonomy_axis(kappa, source_angle, sign=sign)
    return -float(np.sum(axis * lax)) / squared


@dataclass(frozen=True, slots=True)
class StationaryAxis:
    """Axis and moment of a chain whose curvature solves the recurrence.

    ``axis`` is ``V`` and ``moment`` is ``W``, averaged over the vertices;
    ``point`` is the point nearest the origin of the line
    ``{P : s P x V = W - <W, V> V / |V|^2}``, the axis of the chain.
    ``residual`` is the largest deviation of the individual values of ``V``
    and ``W`` from their means.  It vanishes exactly when the curvature
    satisfies the stationary recurrence with the given multiplier.
    """

    axis: FloatArray
    moment: FloatArray
    point: FloatArray
    residual: float

    @property
    def direction(self) -> FloatArray:
        """Unit vector along the axis."""

        return self.axis / np.linalg.norm(self.axis)


def stationary_axis(configuration: FramedPolygon, multiplier: float) -> StationaryAxis:
    """Axis ``V`` and moment ``W`` of a chain, closed or not.

    ``V = F[n] a[n](mu) / s`` for the stationary Lax vector at the torsion
    angle, and ``W = 2 s T[n] + kappa[n] B[n+1] + s gamma[n] x V``.  At a
    torsion-critical closed ring ``V`` is the height vector, ``-V / (2N)``
    the Lagrange multiplier of the closing constraint, and ``(W - c V, s V)``
    the self-stress.
    """

    mu = float(configuration.torsion_angle)
    sine = float(np.sin(mu))
    kappa = configuration.curvatures
    lax = stationary_lax_vector(kappa, multiplier, mu, sign=configuration.sign)
    frames = configuration.frames
    axes = np.einsum("nij,nj->ni", frames[:-1], lax) / sine
    axis = axes.mean(axis=0)
    moments = (
        2.0 * sine * configuration.tangents
        + kappa[:, None] * configuration.binormals[1:]
        + sine * np.cross(configuration.vertices[:-1], axis)
    )
    moment = moments.mean(axis=0)
    residual = float(max(np.max(np.abs(axes - axis)), np.max(np.abs(moments - moment))))
    squared = float(axis @ axis)
    if squared == 0.0:
        raise ValueError("the axis vanishes: the curvature is zero")
    transverse = moment - (moment @ axis) / squared * axis
    point = np.cross(axis, transverse) / (sine * squared)
    return StationaryAxis(axis, moment, point, residual)


def axial_advance(
    curvatures: ArrayLike,
    multiplier: float,
    torsion_angle: float,
    *,
    sign: int = 1,
) -> float:
    """The number ``N (lambda - 2 cos(mu)) - E2``.

    For a twisted-periodic solution of the recurrence whose chain at the
    angle ``mu`` has frame monodromy, it equals
    ``sin(mu) <gamma[N] - gamma[0], V>``, and ``gamma[N] - gamma[0]`` is
    parallel to the axis ``V``.  The chain is closed exactly when it
    vanishes.
    """

    kappa = _curvatures(curvatures)
    xi = float(multiplier) - 2.0 * float(np.cos(torsion_angle))
    return kappa.size * xi - second_hamiltonian(kappa, sign=sign)


def axial_angles(
    curvatures: ArrayLike,
    multiplier: float,
    torsion_cosine: float,
    *,
    sign: int = 1,
    excess: float | None = None,
) -> FloatArray:
    """Angles ``alpha[n]`` swept by the edges about the axis, in closed form.

    With ``I = 4 (J - 1)``, ``xi = lambda - 2c``, ``v = |V|`` and
    ``b[n] = kappa[n] kappa[n+1]``,

        cot(alpha[n]) = (4 I + c v^2 b[n]) / (v (2 I + xi b[n])).

    For ``I > 0``, in particular on the cn families, ``2 I + xi b[n] >= I``
    and every angle lies in ``(0, pi)``: the axial projection of the centre
    line turns monotonically about the axis.  The rotation
    ``F[N] H_sigma^-1`` (with ``F[0]`` the identity) is the rotation about
    ``V`` through ``sum(alpha)``, and the closing angle is ``-sum(alpha)``.

    ``excess`` supplies ``I`` when it is known in closed form.  By default
    it is computed from the curvatures as ``4 (J - 1)``, which loses the
    digits of ``1 / (J - 1)`` when ``J`` is close to 1.
    """

    kappa = _curvatures(curvatures)
    cosine = float(torsion_cosine)
    if not -1.0 < cosine < 1.0:
        raise ValueError("torsion_cosine must lie strictly between -1 and 1")
    lam = float(multiplier)
    product = kappa * twisted_shift(kappa, 1, sign=sign)
    if excess is None:
        invariant = 4.0 * (stationary_invariant(kappa, lam, sign=sign) - 1.0)
    else:
        invariant = float(excess)
    xi = lam - 2.0 * cosine
    length = float(np.sqrt((xi * xi + invariant) / (1.0 - cosine * cosine)))
    return np.arctan2(
        length * (2.0 * invariant + xi * product),
        4.0 * invariant + cosine * length**2 * product,
    )


@dataclass(frozen=True, slots=True)
class AxialProjection:
    """Projection of the centre line to the plane normal to the axis.

    ``radii`` holds the vectors ``h[0], ..., h[N]`` from the axis to the
    vertices, and ``angles`` the signed angles ``alpha[0], ..., alpha[N-1]``
    from ``h[n]`` to ``h[n+1]`` about the direction of ``V``.
    """

    radii: FloatArray
    angles: FloatArray

    @property
    def closing_angle(self) -> float:
        """The closing angle ``Theta = -sum(alpha)``."""

        return -float(np.sum(self.angles))

    @property
    def turns(self) -> float:
        """``sum(alpha) / (2 pi)``; the axial winding number of a closed ring."""

        return float(np.sum(self.angles)) / (2.0 * np.pi)


def axial_projection(
    configuration: FramedPolygon, multiplier: float
) -> AxialProjection:
    """Radius vectors and swept angles of a chain about its axis.

    They satisfy

        |h[n]|^2 = (kappa[n]^2 + 4 I / v^2) / (s^2 v^2),
        V . (h[n] x h[n+1]) / v = (2 I + xi kappa[n] kappa[n+1]) / (s^2 v^3),

    with ``I = 4 (J - 1)``, ``xi = lambda - 2c`` and ``v = |V|``; the angles
    agree with :func:`axial_angles`.
    """

    data = stationary_axis(configuration, multiplier)
    direction = data.direction
    offsets = configuration.vertices - data.point
    radii = offsets - np.outer(offsets @ direction, direction)
    sines = np.cross(radii[:-1], radii[1:]) @ direction
    cosines = np.einsum("ni,ni->n", radii[:-1], radii[1:])
    return AxialProjection(radii, np.arctan2(sines, cosines))
