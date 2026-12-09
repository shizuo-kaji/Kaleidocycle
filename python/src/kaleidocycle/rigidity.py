"""Infinitesimal motions, self-stresses and finite motions of closed rings.

At a closed ring the Jacobian ``J`` of the constraint map
(:meth:`Constraints.jacobian <kaleidocycle.constraints.Constraints.jacobian>`)
is the rigidity matrix: its kernel consists of the infinitesimal motions,
which contain the three rotations, and the kernel of ``J^T`` of the
self-stresses.  Their dimensions satisfy the Maxwell--Calladine count

    motions + 3 - self-stresses = unknowns - equations.

A generic ring has ``N - 5`` degrees of freedom modulo rotations with free
torsion (``3N + 1`` unknowns, ``2N + 3`` equations) and ``N - 6`` at fixed
torsion, and no self-stress.  At a ring critical for the torsion the
fixed-torsion Jacobian loses one rank: one self-stress appears, and with it
one more motion.

A motion ``v`` extends to second order exactly when
``<w, Phi''(v, v)> = 0`` for every self-stress ``w``.  The equations are
quadratic, so ``Phi''`` is the constant matrix ``Constraints.hessian(w)``:
the stress forms of :meth:`Mobility.stress_forms` decide the second-order
(Connelly) test without finite differences.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .constraints import Constraints

FloatArray = NDArray[np.float64]

__all__ = ["Mobility", "follow", "mobility"]


@dataclass(frozen=True)
class Mobility:
    """The infinitesimal motions and self-stresses of a closed ring.

    ``motions`` has orthonormal columns spanning the infinitesimal motions
    orthogonal to the rotations, in the unknowns of ``constraints``;
    ``stresses`` has orthonormal columns spanning the self-stresses, one
    weight per equation, each oriented to pair non-negatively with
    ``dPhi/dc``, which is ``-1`` on the torsion equations.  ``singular_values``
    are those of the Jacobian; the ones at most ``tolerance`` count as zero.
    """

    constraints: Constraints
    motions: FloatArray
    stresses: FloatArray
    singular_values: FloatArray
    tolerance: float

    @property
    def degrees_of_freedom(self) -> int:
        """Dimension of the infinitesimal motions modulo rotations."""

        return int(self.motions.shape[1])

    @property
    def self_stresses(self) -> int:
        """Dimension of the self-stresses."""

        return int(self.stresses.shape[1])

    def stress_forms(self) -> FloatArray:
        """The forms ``M^T Hess<w, Phi> M`` of the self-stresses ``w``.

        One symmetric ``(d, d)`` matrix per self-stress, on the motions ``M``
        modulo rotations.  The motions that extend to second order are the
        common zeros of these forms; if some combination of them is definite,
        the ring is prestress stable, hence rigid modulo rotations.
        """

        d = self.degrees_of_freedom
        return np.array(
            [
                self.motions.T @ self.constraints.hessian(stress) @ self.motions
                for stress in self.stresses.T
            ]
        ).reshape(self.self_stresses, d, d)


def mobility(
    binormals: ArrayLike,
    *,
    sign: int,
    torsion_angle: float | None = None,
    tol: float | None = None,
) -> Mobility:
    """The infinitesimal motions and self-stresses of a closed ring.

    The torsion is free unless ``torsion_angle`` is given.  Singular values
    of the Jacobian at most ``tol`` count as zero; the default ``1e-6`` times
    the largest one suits rings known to about ``1e-8``.
    """

    constraints = Constraints(sign, torsion_angle)
    x = constraints.pack(binormals)
    left, singular, right = np.linalg.svd(constraints.jacobian(x))
    tolerance = 1e-6 * singular[0] if tol is None else float(tol)
    rank = int(np.sum(singular > tolerance))
    kernel = right[rank:].T
    rotations = np.linalg.qr(constraints.rotations(x))[0]
    # The rotations lie in the kernel: keep the combinations of the kernel
    # basis orthogonal to them, which stay in the kernel exactly.
    complement = np.linalg.svd(kernel.T @ rotations)[0][:, rotations.shape[1] :]
    stresses = left[:, rank:]
    n = (stresses.shape[0] - 3) // 2
    stresses *= np.where(stresses[n : 2 * n].sum(axis=0) > 0, -1.0, 1.0)
    return Mobility(
        constraints,
        motions=kernel @ complement,
        stresses=stresses,
        singular_values=singular,
        tolerance=tolerance,
    )


def follow(
    binormals: ArrayLike,
    direction: ArrayLike,
    *,
    sign: int,
    torsion_angle: float | None = None,
    step: float = 1e-2,
    steps: int = 100,
) -> FloatArray:
    """A finite motion traced from a closed ring along an infinitesimal one.

    Predictor--corrector continuation: each step moves ``step`` along the
    current motion (a vector in the unknowns, such as a column of
    ``Mobility.motions``), returns to the closed rings with
    ``Constraints.project``, and carries the motion over to the new ring by
    orthogonal projection onto its motions modulo rotations.  The tracing
    stops early when the projection fails or the motion is lost.  Returns the
    binormals of the rings, shape ``(frames, N + 1, 3)``, starting with the
    given one.
    """

    constraints = Constraints(sign, torsion_angle)
    ring = np.asarray(binormals, dtype=float)
    velocity = np.asarray(direction, dtype=float)
    velocity = velocity / np.linalg.norm(velocity)
    frames = [ring]
    for _ in range(int(steps)):
        predicted = constraints.pack(ring) + step * velocity
        try:
            ring = constraints.project(constraints.unpack(predicted)[0])
        except RuntimeError:
            break
        frames.append(ring)
        motions = mobility(ring, sign=sign, torsion_angle=torsion_angle).motions
        velocity = motions @ (motions.T @ velocity)
        size = np.linalg.norm(velocity)
        if size < 1e-8:
            break
        velocity /= size
    return np.stack(frames)
