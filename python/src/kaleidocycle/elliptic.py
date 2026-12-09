"""Jacobi elliptic torsion-critical families of Kaleidocycles.

This module implements the explicit critical configurations studied in
*Integrable deformations of Kaleidocycles* (Sections 6 and 7):

``kappa[n] = A cn(omega + n*delta; k)`` with ``delta = 2 K(k) m / N``,
``A = 2 k sn(delta) / dn(delta)`` and multiplier
``lambda = 2 cn(delta) / dn(delta)**2``.

Every such sequence solves the stationary recurrence
``D[n] (kappa[n-1] + kappa[n+1]) = lambda kappa[n]`` with boundary sign
``sigma = (-1)**m``, and :meth:`EllipticFamily.stationary` returns it as a
:class:`~kaleidocycle.stationary.Stationary` with the closed form of the
excess ``I = 4 (J - 1)``.  Its torsion cosine is the explicit branch
``c_m(k) = cn(delta) + sn(delta)/dn(delta) Z(delta; k)``, and it closes up
exactly when the closing angle ``Theta(k)`` of the frame monodromy reaches
``-2*pi*j`` (Proposition "elliptic closure count").  Here ``-Theta`` is the
sum of the angles that the edges sweep about the axis of the chain; it has
a closed form and decreases strictly from ``0`` to ``-m*pi``.  The principal
family ``m = 3, j = 1`` realises the global minimum ``mu_N`` of the torsion
angle over anti-oriented rings.

The regular critical points of the torsion angle are exactly the circles
``Gamma_{m,j}`` with ``3 <= m <= N - 3`` and ``1 <= j < min(m, N - m) / 2``
(Theorem "the critical circles"); :func:`critical_circles` lists them.  For
six hinges the single circle ``Gamma_{3,1}``, the classical Kaleidocycle, is
the whole anti-oriented configuration space.

The module also provides the second variation of the torsion on the closed
design space, the input of the index theorem together with
:meth:`Stationary.restricted_inertia
<kaleidocycle.stationary.Stationary.restricted_inertia>`, and the continuum
constants ``k_inf`` and ``C_inf`` of the continuum-limit theorem.

Moduli are the elliptic modulus ``k`` (not the parameter ``k**2``).
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise

import numpy as np
from numpy.polynomial import Polynomial
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ellipe, ellipj, ellipk, ellipkinc, elliprd, elliprf, elliprj

from .constraints import Constraints
from .integrable import FramedPolygon, reconstruct_framed_polygon
from .stationary import Stationary, quadratic_inertia

FloatArray = NDArray[np.float64]

__all__ = [
    "CriticalCircle",
    "EllipticFamily",
    "TorsionHessian",
    "branch_continuum_constants",
    "closed_elliptic_family",
    "closing_angle_curve",
    "closing_moduli",
    "continuum_closing_density",
    "continuum_constants",
    "critical_circle",
    "critical_circles",
    "elliptic_family",
    "jacobi_zeta",
    "planar_modulus",
    "principal_family",
    "right_angle_family",
    "torsion_hessian",
    "torsion_limit_modulus",
]

# ---------------------------------------------------------------------------
# Elliptic helpers
# ---------------------------------------------------------------------------


def _check_modulus(modulus: float) -> float:
    k = float(modulus)
    if not np.isfinite(k) or not 0.0 < k < 1.0:
        raise ValueError("modulus must lie strictly between 0 and 1")
    return k


def jacobi_zeta(u: ArrayLike, modulus: float) -> FloatArray | float:
    """Jacobi zeta function ``Z(u; k) = E(am u; k) - E(k) u / K(k)``.

    The incomplete integral is evaluated with Carlson's symmetric forms after
    reducing ``u`` to ``(-K, K]`` (``Z`` is odd with period ``2K``).  This
    avoids sporadic wrong values of ``scipy.special.ellipeinc``.
    """

    k = _check_modulus(modulus)
    parameter = k * k
    quarter = ellipk(parameter)
    values = np.asarray(u, dtype=float)
    reduced = values - 2.0 * quarter * np.round(values / (2.0 * quarter))
    sn, cn, dn, _ = ellipj(reduced, parameter)
    cn2 = cn * cn
    dn2 = dn * dn
    incomplete = sn * elliprf(cn2, dn2, 1.0) - parameter / 3.0 * sn**3 * elliprd(
        cn2, dn2, 1.0
    )
    zeta = incomplete - ellipe(parameter) / quarter * reduced
    if np.ndim(zeta) == 0:
        return float(zeta)
    return np.asarray(zeta, dtype=float)


# ---------------------------------------------------------------------------
# Elliptic families
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EllipticFamily:
    """The cn family ``kappa[n] = A cn(omega + n delta; k)``.

    Attributes follow the paper: ``winding`` is the integer ``m`` with
    ``N delta = 2 K m``, ``sign = (-1)**m`` is the monodromy sign and
    ``torsion_cosine`` is the branch ``c_m(k)``, which may lie outside
    ``(-1, 1)``.  The family is a closed Kaleidocycle only at a closing
    modulus; see :func:`closing_moduli`.
    """

    n_hinges: int
    winding: int
    modulus: float
    sign: int
    quarter_period: float
    step: float
    amplitude: float
    multiplier: float
    torsion_cosine: float

    @property
    def excess(self) -> float:
        """``I = 4 (J - 1) = 4 k^2 (1 - k^2) (sn(delta) / dn(delta))^4``."""

        k = self.modulus
        sn, _, dn, _ = ellipj(self.step, k * k)
        return float(4.0 * k * k * (1.0 - k) * (1.0 + k) * (sn / dn) ** 4)

    @property
    def phase_period(self) -> float:
        """Period ``4K`` of the phase ``omega``."""

        return 4.0 * self.quarter_period

    @property
    def torsion_angle(self) -> float:
        """Torsion angle ``mu = arccos(c)``; requires ``|c| < 1``."""

        if not -1.0 < self.torsion_cosine < 1.0:
            raise ValueError(
                f"torsion cosine {self.torsion_cosine:.6g} is outside (-1, 1)"
            )
        return float(np.arccos(self.torsion_cosine))

    def curvatures(self, phase: float = 0.0) -> FloatArray:
        """Cayley curvatures ``kappa[0..N-1]`` at elliptic phase ``omega``."""

        arguments = float(phase) + self.step * np.arange(self.n_hinges)
        _, cn, _, _ = ellipj(arguments, self.modulus**2)
        return self.amplitude * cn

    def configuration(
        self,
        phase: float = 0.0,
        *,
        initial_frame: ArrayLike | None = None,
    ) -> FramedPolygon:
        """Reconstruct frames and vertices with ``F[0] = initial_frame``."""

        return reconstruct_framed_polygon(
            self.curvatures(phase),
            self.torsion_angle,
            sign=self.sign,
            initial_frame=initial_frame,
        )

    def stationary(self, phase: float = 0.0) -> Stationary:
        """The curvatures at phase ``omega`` as a solution of the recurrence.

        The multiplier and the excess are the closed forms of the family, so
        ``beta``, ``invariant`` and ``excess`` do not depend on the phase.
        """

        return Stationary(
            self.curvatures(phase), self.multiplier, sign=self.sign, excess=self.excess
        )

    def closing_angle(self, phase: float = 0.0) -> float:
        """The closing angle ``Theta = -sum(alpha)``, in closed form.

        The angles ``alpha`` are :meth:`Stationary.axial_angles
        <kaleidocycle.stationary.Stationary.axial_angles>`, evaluated without
        reconstructing the chain.  The frame monodromy defect
        ``F[N] H_sigma^-1`` (with ``F[0]`` the identity) is the rotation
        through ``Theta`` about the multiplier vector ``M = -V / (2N)``, and
        the family closes exactly when ``Theta`` is a multiple of ``2 pi``.
        For ``0 < m < N/2`` it does not depend on the phase and decreases
        strictly from ``0`` to ``-m*pi`` as the modulus increases over the
        admissible interval; the family closes at ``Theta = -2*pi*j``, and
        ``j`` is the number of turns of the centre line about its axis.
        """

        angles = self.stationary(phase).axial_angles(self.torsion_angle)
        return -float(np.sum(angles))

    def edge_coplanarity_polynomial(self, offset: int) -> Polynomial:
        """Numerical numerator of the coplanarity condition for edges 0 and d.

        For d = offset and X = sn(phase + (d+1)*step/2; k)**2, this polynomial
        equals ((T[0] x T[d]) . (vertex[d] - vertex[0])) times the positive
        denominator product(1 - k**2 * sn(b; k)**2 * X), where
        b = (d-1)*step/2 and (d+1)*step/2. Its .coef is in ascending powers
        of X. Coplanarity is necessary for the two finite segments to meet.
        The quadratic reduction applies before imposing rotational closure.
        """
        d = operator.index(offset)
        if not 2 <= d <= self.n_hinges - 2:
            raise ValueError("offset must satisfy 2 <= offset <= n_hinges - 2")
        if 2 * self.winding >= self.n_hinges:
            raise ValueError("the quadratic reduction requires 0 < winding < N/2")
        k2 = self.modulus**2
        shift = (d + 1) * self.step / 2
        poles = np.array([(d - 1) * self.step / 2, shift])
        weights = k2 * ellipj(poles, k2)[0] ** 2
        # Evaluate at X=0, 1/2, 1 to keep the interpolation well conditioned.
        values = []
        for x, v in (
            (0.0, 0.0),
            (0.5, ellipkinc(np.pi / 4, k2)),
            (1.0, self.quarter_period),
        ):
            ring = self.configuration(v - shift)
            triple = np.cross(ring.tangents[0], ring.tangents[d]) @ (
                ring.vertices[d] - ring.vertices[0]
            )
            values.append(triple * np.prod(1 - weights * x))
        left, middle, right = values
        quadratic = 2 * (right + left - 2 * middle)
        return Polynomial([left, right - left - quadratic, quadratic])

    def coplanar_edge_phases(self, offset: int, *, tol: float = 1e-12) -> FloatArray:
        """Candidate coplanar phases in [0, 2K) for edge 0 and edge offset.

        Adding 2K repeats the condition. On each monotone piece of the
        quadratic, sign changes give roots; endpoint or stationary residuals
        within tol are retained as candidates. Nearly multiple roots can
        merge at this tolerance. Raises ValueError if the whole polynomial
        is numerically indistinguishable from zero. Results use floating
        point; the paper establishes the finite examples with rational bounds.
        """
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("tol must be finite and positive")
        polynomial = self.edge_coplanarity_polynomial(offset)
        _, linear, quadratic = polynomial.coef
        cuts = [0.0, 1.0]
        if linear * (linear + 2 * quadratic) < 0:
            cuts.insert(1, -linear / (2 * quadratic))
        values = polynomial(cuts)
        if np.max(np.abs(values)) <= tol:
            raise ValueError("coplanarity polynomial is numerically zero on [0, 1]")
        samples = list(zip(cuts, values, strict=True))
        roots = [x for x, y in samples if abs(y) <= tol]
        for (left, low), (right, high) in pairwise(samples):
            if min(low, high) < -tol and max(low, high) > tol:
                roots.append(brentq(polynomial, left, right))

        period = 2 * self.quarter_period
        shift = (offset + 1) * self.step / 2
        phases = []
        for x in roots:
            v = ellipkinc(np.arcsin(np.sqrt(x)), self.modulus**2)
            phases.append((v - shift) % period)
            if 0.0 < x < 1.0:
                phases.append((-v - shift) % period)
        return np.sort(np.asarray(phases, dtype=float))

    def axial_coordinates(
        self, phase: float = 0.0, *, torsion_angle: float | None = None
    ) -> FloatArray:
        """Return (radius, unwrapped azimuth, height) for vertices 0 through N.

        Use the Jacobi cylindrical vertex formula for 0 < m <= N/2, in
        unit-edge coordinates. Heights use the positive torsion convention
        shared with the Jacobi manuscript. The
        final minus initial azimuth and height give the screw monodromy.
        The default angle enforces axial closure. Supplying another angle
        retains the cn curvature but permits axial drift and rotation.
        """
        if 2 * self.winding > self.n_hinges:
            raise ValueError("axial_coordinates requires winding <= N/2")
        phase = float(phase)
        mu = self.torsion_angle if torsion_angle is None else float(torsion_angle)
        if not np.isfinite(phase) or not 0.0 < mu < np.pi:
            raise ValueError(
                "phase must be finite and torsion_angle must lie in (0, pi)"
            )
        c, s = np.cos(mu), np.sin(mu)
        k2 = self.modulus**2
        sn_step, cn_step, dn_step, _ = ellipj(self.step, k2)
        eta = dn_step / sn_step
        invariant = self.excess
        xi = self.multiplier - 2.0 * c
        force = np.hypot(xi, np.sqrt(invariant)) / s
        axis_term = 4.0 * invariant / force**2
        denominator = self.amplitude**2 + axis_term
        characteristic = self.amplitude**2 / denominator
        complementary = axis_term / denominator
        quarter = self.quarter_period
        complete = (
            quarter + characteristic * elliprj(0.0, 1.0 - k2, 1.0, complementary) / 3.0
        )

        def azimuth_phase(x: ArrayLike) -> FloatArray:
            # Continue the incomplete third integral in Jacobi's argument x.
            # Reducing modulo 2K avoids discontinuities at amplitude pi/2.
            periods = np.floor((np.asarray(x) + quarter) / (2.0 * quarter))
            reduced = x - 2.0 * quarter * periods
            sn, cn, dn, _ = ellipj(reduced, k2)
            third = (
                reduced
                + characteristic
                * sn**3
                * elliprj(cn**2, dn**2, 1.0, cn**2 + complementary * sn**2)
                / 3.0
            )
            primitive = (2.0 * periods * complete + third) / denominator
            return (
                -eta
                / force
                * (xi * x + (2.0 * c * invariant - xi * axis_term) * primitive)
            )

        product = self.amplitude**2 * cn_step
        initial_step = np.arctan2(
            -force * (2.0 * invariant + xi * product),
            4.0 * invariant + c * force**2 * product,
        )
        advance = initial_step - azimuth_phase(self.step)
        indices = np.arange(self.n_hinges + 1)
        arguments = phase + self.step * indices
        cn = ellipj(arguments, k2)[1]
        radius = np.sqrt((self.amplitude * cn) ** 2 + axis_term) / (s * force)
        azimuth = indices * advance + azimuth_phase(arguments)
        height = (
            2.0
            / (s * force)
            * (
                jacobi_zeta(arguments, self.modulus) / eta
                - indices * (self.torsion_cosine - c)
            )
        )
        return np.column_stack((radius, azimuth, height))


def elliptic_family(n_hinges: int, winding: int, modulus: float) -> EllipticFamily:
    """Construct the cn family with ``N`` hinges, winding ``m`` and modulus ``k``."""

    n = int(n_hinges)
    m = int(winding)
    if n < 3:
        raise ValueError("n_hinges must be at least 3")
    if not 0 < m < n:
        raise ValueError("winding must satisfy 0 < m < n_hinges")
    k = _check_modulus(modulus)
    parameter = k * k
    quarter = float(ellipk(parameter))
    step = 2.0 * quarter * m / n
    sn, cn, dn, _ = ellipj(step, parameter)
    amplitude = 2.0 * k * sn / dn
    multiplier = 2.0 * cn / dn**2
    cosine = cn + sn / dn * jacobi_zeta(step, k)
    return EllipticFamily(
        n_hinges=n,
        winding=m,
        modulus=k,
        sign=1 if m % 2 == 0 else -1,
        quarter_period=quarter,
        step=float(step),
        amplitude=float(amplitude),
        multiplier=float(multiplier),
        torsion_cosine=float(cosine),
    )


def _branch_modulus(n_hinges: int, winding: int, cosine: float) -> float:
    """A root of ``c_m(k) = cosine`` in ``(0, 1)``, for ``0 < m < N/2``."""

    if not 0 < 2 * int(winding) < int(n_hinges):
        raise ValueError("the torsion branch is bracketed only for 0 < m < N/2")

    def gap(k: float) -> float:
        return elliptic_family(n_hinges, winding, k).torsion_cosine - cosine

    return float(brentq(gap, 1e-12, 1.0 - 1e-15, xtol=1e-15, rtol=1e-15))


def torsion_limit_modulus(
    n_hinges: int, winding: int, *, torsion_angle: float = 0.0
) -> float:
    """A modulus at which the torsion branch ``c_m`` equals ``cos(torsion_angle)``.

    For ``0 < m < N/2`` the branch tends to ``cos(pi m / N)`` as the modulus
    tends to ``0`` and to infinity as it tends to ``1``, and the moduli with
    ``c_m < 1`` form one interval.  The default returns the endpoint of this
    admissible interval (``c_m = 1``).  No monotonicity of ``c_m`` is used:
    for another angle the result is a root of ``c_m = cos(mu)`` in ``(0, 1)``.
    """

    return _branch_modulus(n_hinges, winding, float(np.cos(torsion_angle)))


def closing_angle_curve(
    n_hinges: int,
    winding: int,
    moduli: ArrayLike | None = None,
    *,
    samples: int = 240,
    phase: float = 0.0,
) -> tuple[FloatArray, FloatArray]:
    """Return moduli and the closing angle ``Theta`` on them.

    The default grid covers ``(0, q_m^*)`` up to ``c_m = 1 - 1e-8``.  The
    angle is :meth:`EllipticFamily.closing_angle`; by the paper it decreases
    strictly from ``0`` to ``-m*pi``.
    """

    if moduli is None:
        upper = _branch_modulus(n_hinges, winding, 1.0 - 1e-8)
        grid = np.linspace(1e-4, upper, int(samples))
    else:
        grid = np.asarray(moduli, dtype=float)
        if grid.ndim != 1 or grid.size < 2 or np.any(np.diff(grid) <= 0.0):
            raise ValueError("moduli must be a strictly increasing 1-D array")
    theta = np.array(
        [elliptic_family(n_hinges, winding, k).closing_angle(phase) for k in grid]
    )
    return grid, theta


@lru_cache(maxsize=256)
def closing_moduli(n_hinges: int, winding: int) -> tuple[float, ...]:
    """Closing moduli ``k_{N,m,j}``, ``j = 1, ..., floor((m-1)/2)``.

    Each is the unique solution of ``Theta(k) = -2*pi*j``.  Even ``m`` gives
    oriented rings, odd ``m`` anti-oriented rings.
    """

    n = int(n_hinges)
    m = int(winding)
    if not 0 < 2 * m < n:
        raise ValueError("closing_moduli requires 0 < m < N/2")
    levels = range(1, (m - 1) // 2 + 1)
    if not levels:
        return ()
    upper = _branch_modulus(n, m, 1.0 - 1e-8)

    def excess(k: float, target: float) -> float:
        return elliptic_family(n, m, k).closing_angle() - target

    return tuple(
        float(
            brentq(
                excess,
                1e-4,
                upper,
                args=(-2.0 * np.pi * level,),
                xtol=1e-15,
                rtol=1e-15,
            )
        )
        for level in levels
    )


def closed_elliptic_family(
    n_hinges: int, winding: int = 3, level: int = 1
) -> EllipticFamily:
    """Closed cn family at closing level ``Theta = -2*pi*level``."""

    roots = closing_moduli(int(n_hinges), int(winding))
    if not 1 <= int(level) <= len(roots):
        raise ValueError(
            f"level must lie in 1..{len(roots)} for N={n_hinges}, m={winding}"
        )
    return elliptic_family(n_hinges, winding, roots[int(level) - 1])


def principal_family(n_hinges: int) -> EllipticFamily:
    """The principal anti-oriented family (``m = 3``), defined for ``N >= 7``.

    Its torsion angle is the global minimum ``mu_N`` of the torsion angle of
    anti-oriented rings with ``N`` hinges.
    """

    if int(n_hinges) < 7:
        raise ValueError("the principal family exists for N >= 7")
    return closed_elliptic_family(n_hinges, 3, 1)


def right_angle_family(n_hinges: int, level: int = 1) -> EllipticFamily:
    """Right-angle critical circle (``c = 0``) with closing index ``level``.

    These are the resonant circles of the paper: the cn family with
    ``m = N/2`` and ``k = sin(2 pi j / N)``, so ``kappa[n+2] = -kappa[n]`` and
    ``(1 + kappa[0]**2/4)(1 + kappa[1]**2/4) = sec(2 pi j / N)**2``.  They exist
    for even ``N`` with ``1 <= j < N/4`` and have ``sigma = (-1)**(N/2)``.
    ``N = 6, j = 1`` is the classical hexagonal Kaleidocycle.
    """

    n = int(n_hinges)
    j = int(level)
    if n < 6 or n % 2:
        raise ValueError("right-angle circles need an even n_hinges >= 6")
    if not 1 <= j < n / 4:
        raise ValueError(f"level must satisfy 1 <= level < N/4 for N={n}")
    return elliptic_family(n, n // 2, float(np.sin(2.0 * np.pi * j / n)))


# ---------------------------------------------------------------------------
# The critical circles
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CriticalCircle:
    """The critical circle ``Gamma_{m,j}`` of the torsion angle.

    ``winding`` is ``m`` and ``level`` is ``j``.  The circle is the phase
    orbit of the closed cn family ``family``: for ``m < N/2`` the one at the
    ``j``-th closing modulus, for ``m = N/2`` the right-angle circle, and
    for ``m > N/2`` the mirror image of ``Gamma_{N-m,j}``, which is the cn
    family with winding ``m`` at the same modulus.
    """

    n_hinges: int
    winding: int
    level: int
    family: EllipticFamily

    @property
    def sign(self) -> int:
        """Monodromy sign ``(-1)**m``."""

        return self.family.sign

    @property
    def torsion_angle(self) -> float:
        """Torsion angle of the rings on the circle."""

        return self.family.torsion_angle

    @property
    def kind(self) -> str:
        """``"acute"``, ``"right"`` or ``"obtuse"``: ``m`` against ``N/2``."""

        if 2 * self.winding < self.n_hinges:
            return "acute"
        return "right" if 2 * self.winding == self.n_hinges else "obtuse"

    @property
    def inertia(self) -> tuple[int, int, int]:
        """Inertia ``(N - m - 3, m - 3, 1)`` of the torsion Hessian.

        The order is (positive, negative, zero), modulo rotations; the zero
        direction is the circle itself.
        """

        return (self.n_hinges - self.winding - 3, self.winding - 3, 1)

    @property
    def is_local_minimum(self) -> bool:
        """Whether the circle consists of local minima (``m = 3``)."""

        return self.winding == 3

    @property
    def is_local_maximum(self) -> bool:
        """Whether the circle consists of local maxima (``m = N - 3``)."""

        return self.winding == self.n_hinges - 3

    @property
    def mirror(self) -> tuple[int, int]:
        """Indices ``(N - m, j)`` of the mirror circle."""

        return (self.n_hinges - self.winding, self.level)

    def configuration(self, phase: float = 0.0) -> FramedPolygon:
        """The closed ring at elliptic phase ``omega``."""

        return self.family.configuration(phase)

    def stationary(self, phase: float = 0.0) -> Stationary:
        """Its curvatures at phase ``omega`` as a solution of the recurrence."""

        return self.family.stationary(phase)


def _census_levels(n_hinges: int, winding: int) -> range:
    """Closing indices ``1 <= j < min(m, N - m) / 2``."""

    smaller = min(winding, n_hinges - winding)
    return range(1, (smaller - 1) // 2 + 1)


def critical_circle(n_hinges: int, winding: int, level: int = 1) -> CriticalCircle:
    """The critical circle ``Gamma_{m,j}`` with ``N`` hinges.

    The indices must satisfy ``3 <= m <= N - 3`` and
    ``1 <= j < min(m, N - m) / 2``.
    """

    n = int(n_hinges)
    m = int(winding)
    j = int(level)
    if not 3 <= m <= n - 3:
        raise ValueError(f"winding must satisfy 3 <= m <= N - 3 for N={n}")
    levels = _census_levels(n, m)
    if j not in levels:
        raise ValueError(f"level must lie in 1..{len(levels)} for N={n}, m={m}")
    if 2 * m == n:
        family = right_angle_family(n, j)
    else:
        modulus = closing_moduli(n, min(m, n - m))[j - 1]
        family = elliptic_family(n, m, modulus)
    return CriticalCircle(n, m, j, family)


def critical_circles(
    n_hinges: int, *, sign: int | None = None
) -> tuple[CriticalCircle, ...]:
    """All critical circles of the torsion angle on rings with ``N`` hinges.

    Modulo rotations, the regular closed torsion-critical configurations
    with monodromy sign ``sigma`` are exactly the circles ``Gamma_{m,j}`` with

        3 <= m <= N - 3,   (-1)**m = sigma,   1 <= j < min(m, N - m) / 2.

    ``sign=None`` lists both signs.  The result is ordered by ``(m, j)`` and
    is empty for ``N <= 5``.  For ``N >= 7`` the only regular local minima
    form ``Gamma_{3,1}`` and the only regular local maxima ``Gamma_{N-3,1}``.
    For ``N = 6`` the list is the classical Kaleidocycle ``Gamma_{3,1}``
    alone, which is the whole anti-oriented configuration space; there is
    no regular oriented ring with six hinges.
    """

    n = int(n_hinges)
    if sign not in (None, 1, -1):
        raise ValueError("sign must be 1, -1 or None")
    return tuple(
        critical_circle(n, m, j)
        for m in range(3, n - 2)
        if sign is None or (-1) ** m == sign
        for j in _census_levels(n, m)
    )


# ---------------------------------------------------------------------------
# Second variation of the torsion on the design space
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TorsionHessian:
    """Second variation of the torsion on the closed design space.

    ``inertia`` is that of ``Hess(mu)`` modulo rotations, ordered as
    (positive, negative, zero); the index theorem predicts
    ``(N - m - 3, m - 3, 1)`` on the cn family of winding ``m``.
    ``design_inertia`` is the inertia on the full tangent space of the closed
    design space before removing the three rotations.  ``eigenvectors`` holds
    the corresponding orthonormal tangent directions in the ambient
    coordinates ``(B_0, ..., B_{N-1}, c)``, one column per eigenvalue (in
    increasing order); positive eigenvalues are directions in which the
    torsion angle increases.
    """

    inertia: tuple[int, int, int]
    design_inertia: tuple[int, int, int]
    eigenvalues: FloatArray
    eigenvectors: FloatArray
    stationarity_residual: float
    constraint_residual: float
    design_dimension: int
    torsion_multipliers: FloatArray
    unit_multipliers: FloatArray
    closure_multiplier: FloatArray


def torsion_hessian(
    binormals: ArrayLike, *, sign: int, tol: float | None = None
) -> TorsionHessian:
    """Hessian of the torsion angle at a torsion-critical closed configuration.

    The Lagrange multipliers of ``S = -c + sum a_n (B_n.B_{n+1} - c) +
    sum b_n (|B_n|^2 - 1) + <M, C(B)>`` are obtained by least squares.  A
    small ``stationarity_residual`` certifies that the configuration is
    torsion critical; then ``Hess(mu) = G / sin(mu)`` on the tangent space,
    where ``G`` is the Hessian of ``S``.
    """

    constraints = Constraints(sign)
    x = constraints.pack(binormals)
    n = (x.size - 1) // 3
    jac = constraints.jacobian(x)
    # The torsion angle is stationary when d(-c) lies in the row space of J.
    target = np.zeros(x.size)
    target[-1] = 1.0
    multipliers, *_ = np.linalg.lstsq(jac.T, target, rcond=None)
    stationarity = float(np.linalg.norm(jac.T @ multipliers - target))
    hessian = constraints.hessian(multipliers)

    _, singular, vt = np.linalg.svd(jac)
    rank = int(np.sum(singular > 1e-9 * max(singular[0], 1.0)))
    tangent = vt[rank:].T
    reduced = tangent.T @ hessian @ tangent
    design = quadratic_inertia(reduced, tol=tol)
    eigenvalues, eigenbasis = np.linalg.eigh(0.5 * (reduced + reduced.T))
    positive, negative, zero = design
    return TorsionHessian(
        inertia=(positive, negative, max(zero - 3, 0)),
        design_inertia=design,
        eigenvalues=eigenvalues,
        eigenvectors=tangent @ eigenbasis,
        stationarity_residual=stationarity,
        constraint_residual=float(np.linalg.norm(constraints.equations(x))),
        design_dimension=int(tangent.shape[1]),
        torsion_multipliers=multipliers[n : 2 * n],
        unit_multipliers=multipliers[:n],
        closure_multiplier=multipliers[2 * n :],
    )


# ---------------------------------------------------------------------------
# Continuum limit
# ---------------------------------------------------------------------------


def _continuum_parts(k: float) -> tuple[float, float, float, float]:
    parameter = k * k
    quarter = float(ellipk(parameter))
    a = 1.0 - float(ellipe(parameter)) / quarter
    t = float(np.sqrt(max(1.0 - 2.0 * a, 0.0)))
    d = float(np.sqrt(a * a + parameter * t * t))
    return quarter, a, t, d


def continuum_closing_density(modulus: float) -> float:
    """Limiting closing-angle density ``g(k) = 6 K t d / (k (1 - k^2))``.

    ``g(0) = 3*pi``; for winding ``m`` the density is ``(m/3) g``.
    """

    k = float(modulus)
    if k == 0.0:
        return 3.0 * np.pi
    quarter, _, t, d = _continuum_parts(k)
    return 6.0 * quarter * t * d / (k * (1.0 - k * k))


def planar_modulus() -> float:
    """The modulus ``k_p`` with ``2 E(k_p) = K(k_p)``."""

    return float(
        brentq(lambda k: 2.0 * ellipe(k * k) - ellipk(k * k), 0.5, 0.999999, xtol=1e-15)
    )


def _closing_integral(k: float) -> float:
    return float(quad(continuum_closing_density, 0.0, k, epsabs=1e-13, epsrel=1e-13)[0])


@lru_cache(maxsize=64)
def branch_continuum_constants(winding: int = 3, level: int = 1) -> tuple[float, float]:
    """Limits ``(k_{m,r}, C_{m,r})`` of the branch with winding ``m``.

    ``k_{m,r}`` solves ``(m/3) L(k) = 2*pi*r`` with ``L(k) = int_0^k g``, and
    ``mu_{N,m,r} = C_{m,r}/N + O(N^-3)`` with ``C_{m,r} = 2 m K t``.
    """

    m = int(winding)
    r = int(level)
    if m < 3 or not 1 <= r < m / 2:
        raise ValueError("requires m >= 3 and 1 <= level < m/2")
    upper = planar_modulus()
    target = 2.0 * np.pi * r * 3.0 / m
    k_limit = float(
        brentq(lambda k: _closing_integral(k) - target, 1e-6, upper - 1e-12, xtol=1e-14)
    )
    quarter, _, t, _ = _continuum_parts(k_limit)
    return k_limit, 2.0 * m * quarter * t


def continuum_constants() -> tuple[float, float]:
    """Limits ``(k_inf, C_inf)`` of the principal family.

    ``k_N -> k_inf`` and ``N mu_N -> C_inf``; the paper reports
    ``k_inf = 0.6309247559...`` and ``C_inf = 8.0934956856...``.
    """

    return branch_continuum_constants(3, 1)
