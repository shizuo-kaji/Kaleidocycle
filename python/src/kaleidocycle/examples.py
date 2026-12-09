"""Explicit rings: torus knots and algebraic reflection-symmetric examples.

Each function returns ``N + 1`` binormals, the last row being
``sign * B[0]``.

- :func:`torus_knot_binormals`: the oriented rings of the
  quadratic-linking proposition, whose centre lines are torus knots.
- :func:`nine_hinge_binormals`: the nine-hinge examples of Kaji and
  Shigetomi with one and two half-twists.
- :func:`acute_eleven_binormals`: an anti-oriented eleven-hinge example
  with torsion cosine ``7/25``.

The last two are reflection-symmetric: half of the chain is fixed by
radicals, one binormal depends on a parameter ``t``, and the closing
equation in ``t`` is solved in double precision within a bracket taken
from the paper.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

FloatArray = NDArray[np.float64]

__all__ = ["acute_eleven_binormals", "nine_hinge_binormals", "torus_knot_binormals"]


def torus_knot_binormals(cells: int, turns: int) -> FloatArray:
    """Explicit rotationally symmetric ring with ``N = 3 * cells`` hinges.

    This is the construction of the quadratic-linking proposition: with
    ``alpha = 2 pi turns / cells`` the binormal triple ``(u, v, w)`` is
    repeated by rotations through ``alpha``.  The ring is oriented, has
    torsion cosine ``-h / (1 + 3h)`` with ``h = cos((pi - alpha)/3)``, all
    curvatures positive and self-linking ``cells * turns``.  Its centre
    line is the ``(turns, cells)`` torus knot.  The mirror image
    ``B[n] -> (-1)**n B[n]`` has monodromy sign ``(-1)**cells`` and
    self-linking ``3 cells / 2 - cells * turns``.
    """

    m = int(cells)
    k = int(turns)
    if m < 3 or not 1 <= k < m / 2 or np.gcd(m, k) != 1:
        raise ValueError("requires cells >= 3, 1 <= turns < cells/2, gcd = 1")
    alpha = 2.0 * np.pi * k / m
    beta = (np.pi - alpha) / 3.0
    h = np.cos(beta)
    d = (1.0 + h) * (1.0 + 3.0 * h)
    r = np.sqrt((1.0 + 4.0 * h) / d)
    z = -np.sqrt(3.0) * h / np.sqrt(d)
    t = np.sqrt(3.0) * (1.0 + 2.0 * h) / (2.0 * np.sqrt(d))
    triple = np.array(
        [
            [r * h, r * np.sin(beta), z],
            [r / 2.0, 0.0, t],
            [r * h, -r * np.sin(beta), z],
        ]
    )
    blocks = []
    for index in range(m):
        cosine, sine = np.cos(index * alpha), np.sin(index * alpha)
        rotation = np.array(
            [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]]
        )
        blocks.append(triple @ rotation.T)
    return np.vstack([*blocks, triple[:1]])


def _close_reflected_chain(
    fixed: FloatArray,
    second_binormal: Callable[[float], FloatArray],
    cosine: float,
    sign: int,
    bracket: tuple[float, float],
) -> FloatArray:
    """Complete a half-chain ``B[2](t), B[3], ...`` and reflect it.

    The reflection ``diag(1, 1, -1)`` maps the half-chain onto the other
    half; ``B[0]`` and ``B[1]`` are determined by the closure, and ``t`` by
    the condition ``|B[1]| = 1``.
    """

    reflection = np.array([1.0, 1.0, -1.0])
    tail_sum = np.cross(fixed[:-1], fixed[1:]).sum(axis=0)
    tail_sum += np.cross(fixed[-1], sign * fixed[-1] * reflection) / 2

    def front_half(t: float) -> FloatArray:
        b2 = second_binormal(t)
        b, z = b2[:2], b2[2]
        tail = np.cross(b2, fixed[0]) + tail_sum
        k = np.array([tail[1], -tail[0]])
        h = 2 * cosine * z - k @ b
        k_squared = k @ k
        perpendicular = np.array([-k[1], k[0]])
        # Both constructions choose this branch of |a| = 1 and a.k = h.
        a = (h * k + sign * np.sqrt(k_squared - h * h) * perpendicular) / k_squared
        x = (cosine * z - k @ b) / (1 - a @ b)
        v = (k + x * (b - a)) / z
        return np.vstack(([*a, 0.0], [*v, x], b2, fixed))

    def unit_residual(t: float) -> float:
        b1 = front_half(t)[1]
        return float(b1 @ b1 - 1)

    root = brentq(unit_residual, *bracket, xtol=1e-15)
    half = front_half(root)
    return np.vstack((half, sign * half[::-1] * reflection))


def nine_hinge_binormals(*, sign: int) -> FloatArray:
    """The reflection-symmetric nine-hinge example of Kaji and Shigetomi.

    The oriented ring (``sign=1``) has torsion cosine ``1/2`` and two
    half-twists; the anti-oriented ring (``sign=-1``) has torsion cosine
    ``-3/4`` and one half-twist.  Both centre lines are unknots, with
    self-linking ``1`` and ``1/2`` respectively.  The radical formulas and
    the brackets for the closing equation are those of the paper.
    """

    if sign == 1:
        cosine, bracket = 0.5, (0.0214472319, 0.0214472320)
    elif sign == -1:
        cosine, bracket = -0.75, (-0.3637339579, -0.3637339578)
    else:
        raise ValueError("sign must be 1 or -1")

    sine = np.sqrt(1.0 - cosine**2)
    b4 = np.array(
        [np.sqrt((1 + sign * cosine) / 2), 0, np.sqrt((1 - sign * cosine) / 2)]
    )
    direction = np.array([0.0, 1.0, 0.0])
    if sign == -1:
        direction = (direction - np.cross(b4, direction)) / np.sqrt(2.0)
    b3 = cosine * b4 + sine * direction
    basis = (np.array([1.0, 0.0, 0.0]) - b3[0] * b3) / np.sqrt(1.0 - b3[0] ** 2)
    second_basis = np.cross(b3, basis)

    def second_binormal(t: float) -> FloatArray:
        return cosine * b3 + sine * ((1 - t * t) * basis + 2 * t * second_basis) / (
            1 + t * t
        )

    return _close_reflected_chain(
        np.array([b3, b4]), second_binormal, cosine, sign, bracket
    )


def acute_eleven_binormals() -> FloatArray:
    """An anti-oriented ring with eleven hinges and torsion cosine ``7/25``.

    The six initial triple determinants are positive and the other five
    negative.  Reflection and the closing equation give the acute example
    with one twisted sign change.
    """

    cosine = 7 / 25
    b5 = np.array([3, 0, 4]) / 5
    b4 = np.array([21, -120, 28]) / 125
    b3 = np.array([-35529, -15120, 12628]) / 40625

    def second_binormal(t: float) -> FloatArray:
        return cosine * b3 + (
            (t * t - 1) * (b4 - cosine * b3) + 2 * t * np.cross(b3, b4)
        ) / (1 + t * t)

    return _close_reflected_chain(
        np.array([b3, b4, b5]),
        second_binormal,
        cosine,
        sign=-1,
        bracket=(9776 / 100000, 9777 / 100000),
    )
