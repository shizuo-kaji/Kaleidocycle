"""Algebraic nine-hinge examples with one and two half-twists."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .reflected import _close_reflected_chain


def analytic_nine_binormals(oriented: bool) -> NDArray[np.float64]:
    """Construct the reflection-symmetric nine-hinge example of Kaji and Shigetomi.

    The ten rows include the signed terminal copy of the first binormal.
    The oriented ring has torsion cosine 1/2 and two half-twists. The
    anti-oriented ring has torsion cosine -3/4 and one half-twist. Both
    centre lines are unknots. With the package tangent B[n] x B[n+1],
    normalised self-linking is +1 or +1/2 respectively. The Japanese
    paper reflects the centre line and obtains -1 or -1/2.

    The radical formulas and the brackets for the scalar closing equation
    are those of the nine-hinge example in the paper. The returned vectors
    approximate its algebraic solution in double precision.
    """
    if oriented:
        sign, cosine = 1, 0.5
        bracket = (0.0214472319, 0.0214472320)
    else:
        sign, cosine = -1, -0.75
        bracket = (-0.3637339579, -0.3637339578)

    sine = np.sqrt(1.0 - cosine**2)
    hinge4 = np.array(
        [np.sqrt((1 + sign * cosine) / 2), 0, np.sqrt((1 - sign * cosine) / 2)]
    )
    direction = np.array([0.0, 1.0, 0.0])
    if not oriented:
        direction = (direction - np.cross(hinge4, direction)) / np.sqrt(2.0)
    hinge3 = cosine * hinge4 + sine * direction
    basis = (np.array([1.0, 0.0, 0.0]) - hinge3[0] * hinge3) / np.sqrt(
        1.0 - hinge3[0] ** 2
    )
    second_basis = np.cross(hinge3, basis)

    def second_hinge(t: float) -> NDArray[np.float64]:
        return cosine * hinge3 + sine * (
            (1 - t * t) * basis + 2 * t * second_basis
        ) / (1 + t * t)

    return _close_reflected_chain(
        np.array([hinge3, hinge4]), second_hinge, cosine, sign, bracket
    )
