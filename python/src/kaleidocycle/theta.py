"""The explicit construction of kaleidocycles by Jacobi theta functions.

A port of the Mathematica and Maple formulas of S. Kaji, K. Kajiwara and
S. Shigetomi, *An explicit construction of Kaleidocycles by elliptic theta
functions* (arXiv:2308.04977).  Parameters ``(v, r, y)`` solving the closure
conditions for ``N`` hinges and winding ``m`` (with ``y = N v / m``) give the
binormals ``B[n](t)`` and the centre line ``gamma[n](t)`` of a moving ring;
``z`` is a further phase, usually ``0``.

This is the historical construction.  The exact construction used throughout
the package is :class:`kaleidocycle.elliptic.EllipticFamily`: the cn
curvatures ``kappa[n] = A cn(omega + n delta; k)`` with explicit closing
moduli, which after a modular transformation describe the same rings.  Here
the closure conditions are solved numerically, and the binormal formula has
removable singularities at vertices with zero curvature.  This module is not
exported from the package root.

The theta functions follow Maple: ``th_k(x, y) = JacobiTheta_k(pi x,
exp(-pi y))``.  They and their derivatives are evaluated with mpmath to
:data:`DPS` digits, which resolves the near cancellations of the binormal
formula; with the closure conditions solved to rounding, the rings close to
about ``1e-15`` and have the torsion angles of the closed cn families.  (The
earlier double-precision port, with finite-difference derivatives, closed
only to about ``1e-6``.)
"""

from __future__ import annotations

from collections.abc import Sequence

import mpmath as mp
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares

from .animation import Motion
from .constraints import monodromy_sign

FloatArray = NDArray[np.float64]

__all__ = [
    "DPS",
    "closure_conditions",
    "solve_closure_conditions",
    "theta_binormals",
    "theta_motion",
    "theta_torsion_angle",
    "theta_vertices",
]

DPS = 30
"""Decimal digits of the theta-function arithmetic."""


def _theta(kind: int, x: mp.mpc, y: mp.mpf, derivative: int = 0) -> mp.mpc:
    """``th_kind(x, y)`` or its derivative in ``x``."""

    nome = mp.exp(-mp.pi * y)
    return mp.pi**derivative * mp.jtheta(kind, mp.pi * x, nome, derivative)


def _log_derivative(kind: int, x: mp.mpc, y: mp.mpf) -> mp.mpc:
    return _theta(kind, x, y, 1) / _theta(kind, x, y)


class _Construction:
    """The theta data of the parameters ``(v, z, r, y)``; use inside ``workdps``.

    ``n`` is the hinge index and ``t`` the time; the names follow Mathematica.
    """

    def __init__(self, v: float, z: float, r: float, y: float) -> None:
        self.v, self.z, self.r, self.y = (mp.mpf(value) for value in (v, z, r, y))
        half = mp.mpc(0, self.v / 2)
        ends = (self.r - half, self.r + half)
        self.th1 = [_theta(1, x, self.y) for x in ends]
        self.th3 = [_theta(3, x, self.y) for x in ends]
        self.r1 = self.th1[0] / self.th1[1]
        self.r3 = self.th3[0] / self.th3[1]
        self.delta1, self.delta3 = (
            _log_derivative(k, ends[0], self.y) - _log_derivative(k, ends[1], self.y)
            for k in (1, 3)
        )
        self.spread = self.delta3 - self.delta1
        self.speed = 4j * mp.pi / (self.y * self.spread)
        self.gamma = -mp.pi / self.y * (4 * self.r - 1)
        self.th3_zero = _theta(3, 0, self.y)
        self.alpha = mp.sqrt(_theta(3, 2 * self.r, self.y) * self.th3_zero)
        self.th1_iv = _theta(1, 2 * half, self.y)
        self.th3_iv = _theta(3, 2 * half, self.y)

    def _argument(self, n: mp.mpf, t: mp.mpf) -> mp.mpc:
        return mp.mpc(0, self.v * (n - mp.mpf(0.5)) + t) + self.z / self.spread

    def _growth(self, n: mp.mpf, t: mp.mpf) -> mp.mpc:
        exponent = n * self.delta3 / self.spread + self.speed * t / 2
        return mp.exp(exponent * self.z)

    def wave_f(self, n: int, t: mp.mpf) -> mp.mpc:
        half = n + mp.mpf(0.5)
        return (
            self.th3[0]
            * self.r3**n
            * self._growth(half, t)
            * mp.exp(mp.mpc(0, -self.gamma * t / 2))
            * _theta(2, self._argument(half, t) + self.r, self.y)
        )

    def wave_g(self, n: int, t: mp.mpf) -> mp.mpc:
        half = n + mp.mpf(0.5)
        return (
            self.th1[1]
            * self.r1 ** (-n)
            * self._growth(half, t)
            * mp.exp(mp.mpc(0, self.gamma * t / 2))
            * _theta(4, self._argument(half, t) - self.r, self.y)
        )

    def big_f(self, n: int, t: mp.mpf) -> mp.mpc:
        argument = self._argument(n, t)
        return self.alpha * self._growth(n, t) * _theta(2, argument, self.y)

    def big_g(self, n: int, t: mp.mpf) -> mp.mpc:
        return (
            self.alpha
            * self.th1_iv
            / self.th3_zero
            * self._growth(n, t)
            * (self.r3 / self.r1) ** n
            * _theta(4, self._argument(n, t), self.y)
        )

    def curvature_sign(self, n: int, t: mp.mpf) -> int:
        """The sign of the bending angle ``2 arctan(-i th1 th4 / (th3 th2))``."""

        argument = self._argument(n, t)
        ratio = (
            -1j
            * self.th1_iv
            * _theta(4, argument, self.y)
            / (self.th3_iv * _theta(2, argument, self.y))
        )
        return -1 if mp.re(mp.atan(ratio)) < 0 else 1

    def binormals(self, last: int, t: float) -> FloatArray:
        """The rows ``B[0..last]`` of the Mathematica formulas ``Bx, By, Bz``."""

        time = mp.mpf(t)
        f = {n: self.wave_f(n, time) for n in range(-1, last + 1)}
        g = {n: self.wave_g(n, time) for n in range(-1, last + 1)}
        rows = []
        for n in range(last + 1):
            p = mp.conj(g[n]) * f[n - 1] - mp.conj(g[n - 1]) * f[n]
            q = mp.conj(f[n]) * f[n - 1] - mp.conj(g[n]) * g[n - 1]
            scale = self.curvature_sign(n, time) / (
                2 * self.big_f(n, time) * abs(self.big_g(n, time))
            )
            rows.append(
                [
                    mp.re((p - mp.conj(p)) * scale / 1j),
                    mp.re((p + mp.conj(p)) * scale),
                    mp.re((q - mp.conj(q)) * scale / 1j),
                ]
            )
        return np.array(rows, dtype=float)

    def vertex(self, n: int, t: float) -> list[float]:
        """The Maple formula ``XYZ``: ``X + iY = 2 H / F``, ``Z = n - 2 dlog F/dz``."""

        time = mp.mpf(t)
        argument = self._argument(n, time)
        h = (
            self.th1[0]
            * self.th3[0]
            * self.th1[1]
            * self.th3[1]
            * self._growth(n, time)
            * self.r1 ** (-n)
            * self.r3 ** (-n)
            * _theta(4, argument - 2 * self.r, self.y)
            / (self.alpha * _theta(3, 2 * self.r, self.y) * self.th1_iv)
        )
        f = mp.re(self.big_f(n, time))
        slope = (
            n * self.delta3 / self.spread
            + self.speed * time / 2
            + _log_derivative(2, argument, self.y) / self.spread
        )
        return [
            float(2 * mp.re(h) / f),
            float(2 * mp.im(h) / f),
            float(n - 2 * mp.re(slope)),
        ]


def theta_binormals(
    v: float, z: float, r: float, y: float, n: int, t: float = 0.0
) -> FloatArray:
    """The binormals ``B[0..N]`` at time ``t``, shape ``(N + 1, 3)``.

    The terminal row is the formula's own ``B[N]``, which equals
    ``sign * B[0]`` up to the closure error of the parameters.  Where a
    denominator of the formula vanishes at a hinge (a vertex with zero
    curvature), the removable singularity is resolved by the symmetric limit
    in ``t``.
    """

    with mp.workdps(DPS):
        construction = _Construction(v, z, r, y)

        def rows(time: float) -> FloatArray | None:
            try:
                values = construction.binormals(n, time)
            except ZeroDivisionError:
                return None
            norms = np.linalg.norm(values, axis=1)
            return values if np.max(np.abs(norms - 1.0)) < 1e-8 else None

        binormals = rows(t)
        if binormals is None:
            step = 1e-12
            binormals = 0.5 * (
                construction.binormals(n, t + step)
                + construction.binormals(n, t - step)
            )
    return binormals / np.linalg.norm(binormals, axis=1, keepdims=True)


def theta_vertices(
    v: float, z: float, r: float, y: float, n: int, t: float = 0.0
) -> FloatArray:
    """The centre line ``gamma[0..N]`` at time ``t``, shape ``(N + 1, 3)``.

    These are the vertices of the theta formula in its own position and
    handedness: they agree with ``binormals_to_vertices(theta_binormals(...))``
    up to an isometry of space, a reflection when ``Re(-i log(R1 / R3)) > 0``.
    """

    with mp.workdps(DPS):
        construction = _Construction(v, z, r, y)
        return np.array([construction.vertex(k, t) for k in range(n + 1)])


def theta_motion(
    v: float, z: float, r: float, y: float, n: int, times: ArrayLike
) -> Motion:
    """The rings ``theta_binormals(v, z, r, y, n, t)`` for ``t`` in ``times``."""

    samples = np.asarray(times, dtype=float)
    frames = np.stack([theta_binormals(v, z, r, y, n, t) for t in samples])
    return Motion(frames, monodromy_sign(frames[0]), times=samples, name=f"theta N={n}")


def theta_torsion_angle(v: float, r: float, y: float) -> float:
    """The torsion angle ``|Re(-i log(R1 / R3))|`` of the parameters."""

    with mp.workdps(DPS):
        construction = _Construction(v, 0.0, r, y)
        return abs(float(mp.re(-1j * mp.log(construction.r1 / construction.r3))))


def closure_conditions(v: float, r: float, n: int, m: int) -> tuple[complex, complex]:
    """The two closure conditions at ``y = N v / m``; both vanish on a ring.

    ``close1 = i y (delta3 + delta1) + 4 pi v`` and
    ``close2 = 1 - exp(i pi m (4 r + 1)) (R1 R3)^(-N)``.
    """

    with mp.workdps(DPS):
        construction = _Construction(v, 0.0, r, n * v / m)
        first = (
            1j * construction.y * (construction.delta3 + construction.delta1)
            + 4 * mp.pi * construction.v
        )
        second = 1 - mp.exp(1j * mp.pi * m * (4 * construction.r + 1)) * (
            construction.r1 * construction.r3
        ) ** (-n)
        return complex(first), complex(second)


def solve_closure_conditions(
    n: int, m: int, *, initial_guess: Sequence[float] = (0.5, 0.3)
) -> tuple[float, float, float]:
    """Parameters ``(v, r, y)`` with ``y = N v / m`` solving the closure conditions.

    The two complex conditions are solved by least squares in ``(v, r)`` from
    ``initial_guess``; a guess near the wanted ring is needed.  Raises
    ``RuntimeError`` when no solution is found.
    """

    def residuals(x: FloatArray) -> FloatArray:
        first, second = closure_conditions(x[0], x[1], n, m)
        return np.array([first.real, first.imag, second.real, second.imag])

    solution = least_squares(
        residuals,
        np.asarray(initial_guess, dtype=float),
        bounds=([1e-3, 1e-3], [2.0, 1.0]),
        xtol=1e-15,
        ftol=1e-15,
        gtol=1e-15,
    )
    if np.linalg.norm(solution.fun) > 1e-9:
        raise RuntimeError(f"no closure parameters near {tuple(initial_guess)}")
    v, r = (float(value) for value in solution.x)
    return v, r, n * v / m
