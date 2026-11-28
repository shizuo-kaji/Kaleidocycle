"""Algebraic constructions of reflection-symmetric binormal polygons."""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

FloatArray = NDArray[np.float64]


def _close_reflected_chain(
    fixed: FloatArray,
    second_hinge: Callable[[float], FloatArray],
    cosine: float,
    sign: int,
    bracket: tuple[float, float],
) -> FloatArray:
    """Complete a half-chain B[2](t), B[3], ... and reflect across its middle."""
    reflection = np.array([1.0, 1.0, -1.0])
    tail_sum = np.cross(fixed[:-1], fixed[1:]).sum(axis=0)
    tail_sum += np.cross(fixed[-1], sign * fixed[-1] * reflection) / 2

    def front_half(t: float) -> FloatArray:
        hinge2 = second_hinge(t)
        b, z = hinge2[:2], hinge2[2]
        tail = np.cross(hinge2, fixed[0]) + tail_sum
        k = np.array([tail[1], -tail[0]])
        h = 2 * cosine * z - k @ b
        k_squared = k @ k
        perpendicular = np.array([-k[1], k[0]])
        # Both constructions choose this branch of |a| = 1 and a·k = h.
        a = (h * k + sign * np.sqrt(k_squared - h * h) * perpendicular) / k_squared
        x = (cosine * z - k @ b) / (1 - a @ b)
        v = (k + x * (b - a)) / z
        return np.vstack(([*a, 0.0], [*v, x], hinge2, fixed))

    def unit_residual(t: float) -> float:
        hinge1 = front_half(t)[1]
        return float(hinge1 @ hinge1 - 1)

    root = brentq(unit_residual, *bracket, xtol=1e-15)
    half = front_half(root)
    return np.vstack((half, sign * half[::-1] * reflection))


def analytic_acute_eleven_binormals() -> FloatArray:
    """Return 11 anti-oriented hinges plus their signed terminal copy.

    The torsion cosine is 7/25. The six initial triple determinants are
    positive and the other five negative. Reflection and the scalar
    closing equation give the acute example with one twisted sign change.
    """
    cosine = 7 / 25
    hinge5 = np.array([3, 0, 4]) / 5
    hinge4 = np.array([21, -120, 28]) / 125
    hinge3 = np.array([-35529, -15120, 12628]) / 40625

    def second_hinge(t: float) -> FloatArray:
        return cosine * hinge3 + (
            (t * t - 1) * (hinge4 - cosine * hinge3)
            + 2 * t * np.cross(hinge3, hinge4)
        ) / (1 + t * t)

    return _close_reflected_chain(
        np.array([hinge3, hinge4, hinge5]),
        second_hinge,
        cosine,
        sign=-1,
        bracket=(9776 / 100000, 9777 / 100000),
    )
