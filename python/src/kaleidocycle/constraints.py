"""The constraints of a closed kaleidocycle.

A ring with ``N`` hinges is given by its binormals ``B[0], ..., B[N-1]``; the
terminal binormal ``B[N] = sign * B[0]`` is not an unknown.  The closed rings
with torsion angle ``mu`` (``c = cos(mu)``) are the solutions of the
``2N + 3`` equations

    |B[n]|^2 = 1,    <B[n], B[n+1]> = c,    sum B[n] x B[n+1] = 0.

When the torsion is free, ``c`` is an unknown as well.  Every equation is
quadratic in ``(B, c)``: the Jacobian is linear in the unknowns, and the Hessian
of any combination of the equations is a constant matrix, so second-order
tests need no finite differences.

The unknowns are packed as ``x = (B[0], ..., B[N-1], c)``, the last entry only
when the torsion is free.  The equations are ordered as above: ``N`` norms,
``N`` torsion equations and the three components of the closure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

__all__ = ["Constraints", "is_regular", "monodromy_sign"]


def monodromy_sign(binormals: ArrayLike) -> int:
    """The sign ``s`` with ``B[N]`` closer to ``s * B[0]``."""

    vectors = np.asarray(binormals, dtype=float)
    same = np.linalg.norm(vectors[-1] - vectors[0])
    opposite = np.linalg.norm(vectors[-1] + vectors[0])
    return 1 if same <= opposite else -1


def is_regular(binormals: ArrayLike, *, margin: float = 1e-9) -> bool:
    """Whether every torsion angle and every bending angle is defined.

    Adjacent binormals must not be parallel (``0 < mu < pi``) and adjacent
    tangents not opposite (``-pi < phi < pi``): a ring with a cusp has no
    curvature coordinates.
    """

    vectors = np.asarray(binormals, dtype=float)
    products = np.cross(vectors[:-1], vectors[1:])
    sizes = np.linalg.norm(products, axis=1)
    if np.any(sizes < margin):
        return False
    tangents = products / sizes[:, None]
    turning = np.einsum("ij,ij->i", tangents, np.roll(tangents, 1, axis=0))
    return bool(np.all(turning > -1.0 + margin))


def _skew(vector: FloatArray) -> FloatArray:
    """The matrix of ``v -> vector x v``."""

    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


@dataclass(frozen=True)
class Constraints:
    """The closure, unit-norm and constant-torsion equations.

    ``torsion_angle=None`` leaves the torsion free; otherwise ``c`` is fixed
    to ``cos(torsion_angle)``.
    """

    sign: int
    torsion_angle: float | None = None

    def __post_init__(self) -> None:
        if self.sign not in (1, -1):
            raise ValueError("sign must be 1 (oriented) or -1 (anti-oriented)")
        if self.torsion_angle is not None and not 0.0 < self.torsion_angle < np.pi:
            raise ValueError("the torsion angle must lie strictly between 0 and pi")

    @property
    def free(self) -> bool:
        """Whether the torsion cosine is an unknown."""

        return self.torsion_angle is None

    # -- binormals and unknowns ---------------------------------------------

    def vectors(self, binormals: ArrayLike) -> FloatArray:
        """The free binormals ``B[0], ..., B[N-1]`` of an ``(N + 1, 3)`` array.

        The terminal row must be ``sign * B[0]`` up to ``1e-6``.
        """

        array = np.asarray(binormals, dtype=float)
        if array.ndim != 2 or array.shape[1] != 3 or array.shape[0] < 4:
            raise ValueError("binormals must have shape (N + 1, 3) with N >= 3")
        if np.linalg.norm(array[-1] - self.sign * array[0]) > 1e-6:
            raise ValueError("the terminal binormal is not sign * B[0]")
        return array[:-1]

    def complete(self, vectors: ArrayLike) -> FloatArray:
        """Append the terminal binormal ``sign * B[0]`` to ``N`` binormals."""

        rows = np.asarray(vectors, dtype=float).reshape(-1, 3)
        return np.vstack((rows, self.sign * rows[:1]))

    def cosine(self, binormals: ArrayLike) -> float:
        """The fixed torsion cosine, or the mean one when the torsion is free."""

        if self.torsion_angle is not None:
            return float(np.cos(self.torsion_angle))
        vectors = self.vectors(binormals)
        return float(np.mean(np.einsum("ij,ij->i", vectors, self._following(vectors))))

    def pack(self, binormals: ArrayLike, cosine: float | None = None) -> FloatArray:
        """The unknowns ``x`` of an ``(N + 1, 3)`` binormal array."""

        x = self.vectors(binormals).ravel()
        if self.free:
            value = self.cosine(binormals) if cosine is None else float(cosine)
            x = np.append(x, value)
        return x

    def unpack(self, x: ArrayLike) -> tuple[FloatArray, float]:
        """The binormals ``(N + 1, 3)`` and the torsion cosine of ``x``."""

        values = np.asarray(x, dtype=float)
        if self.free:
            return self.complete(values[:-1]), float(values[-1])
        return self.complete(values), float(np.cos(self.torsion_angle))

    def _following(self, vectors: FloatArray) -> FloatArray:
        following = np.roll(vectors, -1, axis=0)
        following[-1] *= self.sign
        return following

    # -- the map and its derivatives ----------------------------------------

    def equations(self, x: ArrayLike) -> FloatArray:
        """The ``2N + 3`` equations at the unknowns ``x``."""

        binormals, cosine = self.unpack(x)
        vectors = binormals[:-1]
        following = self._following(vectors)
        return np.concatenate(
            (
                np.einsum("ij,ij->i", vectors, vectors) - 1.0,
                np.einsum("ij,ij->i", vectors, following) - cosine,
                np.cross(vectors, following).sum(axis=0),
            )
        )

    def jacobian(self, x: ArrayLike) -> FloatArray:
        """Jacobian of the equations with respect to the unknowns ``x``."""

        binormals, _ = self.unpack(x)
        vectors = binormals[:-1]
        n = vectors.shape[0]
        following = self._following(vectors)
        jac = np.zeros((2 * n + 3, 3 * n + int(self.free)))
        for i in range(n):
            j = (i + 1) % n
            factor = self.sign if i == n - 1 else 1.0
            columns, next_columns = slice(3 * i, 3 * i + 3), slice(3 * j, 3 * j + 3)
            jac[i, columns] = 2.0 * vectors[i]
            jac[n + i, columns] += following[i]
            jac[n + i, next_columns] += factor * vectors[i]
            # d(B[i] x B[i+1]) = -[B[i+1]]x dB[i] + [B[i]]x dB[i+1]
            jac[2 * n :, columns] -= _skew(following[i])
            jac[2 * n :, next_columns] += factor * _skew(vectors[i])
        if self.free:
            jac[n : 2 * n, -1] = -1.0
        return jac

    def hessian(self, stress: ArrayLike) -> FloatArray:
        """The constant Hessian of ``<stress, equations>`` in the unknowns.

        ``stress`` has one weight per equation, ``2N + 3`` in all.
        """

        weights = np.asarray(stress, dtype=float)
        n = (weights.size - 3) // 2
        if weights.size != 2 * n + 3 or n < 3:
            raise ValueError("stress must have 2N + 3 entries with N >= 3")
        closure = -_skew(weights[2 * n :])
        hess = np.zeros((3 * n + int(self.free),) * 2)
        for i in range(n):
            j = (i + 1) % n
            factor = self.sign if i == n - 1 else 1.0
            rows, next_rows = slice(3 * i, 3 * i + 3), slice(3 * j, 3 * j + 3)
            hess[rows, rows] += 2.0 * weights[i] * np.eye(3)
            # <B[i], B[i+1]> and e.(B[i] x B[i+1]) are bilinear in (B[i], B[i+1]).
            block = factor * (weights[n + i] * np.eye(3) + closure)
            hess[rows, next_rows] += block
            hess[next_rows, rows] += block.T
        return hess

    def rotations(self, x: ArrayLike) -> FloatArray:
        """The infinitesimal rotations ``dB[n] = w x B[n]`` as three columns."""

        binormals, _ = self.unpack(x)
        vectors = binormals[:-1]
        columns = np.zeros((vectors.size + int(self.free), 3))
        for axis in range(3):
            columns[: vectors.size, axis] = np.cross(np.eye(3)[axis], vectors).ravel()
        return columns

    def residual(self, binormals: ArrayLike) -> float:
        """Norm of the equations: zero exactly on closed rings."""

        return float(np.linalg.norm(self.equations(self.pack(binormals))))

    # -- points on the constraint set ---------------------------------------

    def project(
        self, binormals: ArrayLike, *, tol: float = 1e-13, max_iter: int = 50
    ) -> FloatArray:
        """The closed ring reached from ``binormals`` by Gauss–Newton steps.

        Each step is the minimum-norm solution of the linearised equations, so
        a ring close to the constraint set moves to a nearby closed ring.
        Raises ``RuntimeError`` when the iteration does not converge.
        """

        array = np.asarray(binormals, dtype=float).copy()
        array[-1] = self.sign * array[0]
        x = self.pack(array)
        for _ in range(int(max_iter)):
            residual = self.equations(x)
            if np.linalg.norm(residual) < tol:
                return self.unpack(x)[0]
            step = np.linalg.lstsq(self.jacobian(x), -residual, rcond=None)[0]
            x = x + step
        if np.linalg.norm(self.equations(x)) < tol:
            return self.unpack(x)[0]
        raise RuntimeError("the projection onto the closed rings did not converge")

    def twisted_circle(self, n: int, half_twists: int) -> FloatArray:
        """Binormals turning ``half_twists * pi`` about a circle of ``n`` edges.

        ``B[n]`` lies in the normal plane of a round circle and turns by
        ``mu = half_twists * pi / n`` per edge, so ``(-1)^half_twists`` must
        be the sign.  This is not a closed ring, only a smooth start for
        :meth:`project`: closed rings near it have ``2 SL = half_twists``.
        """

        if (-1) ** int(half_twists) != self.sign:
            raise ValueError("(-1)^half_twists must equal the sign")
        steps = np.arange(int(n))
        mu = int(half_twists) * np.pi / int(n)
        angles = 2.0 * np.pi * (steps + 0.5) / int(n)
        radial = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(int(n))))
        vectors = np.cos(steps * mu)[:, None] * radial
        vectors[:, 2] = np.sin(steps * mu)
        return self.complete(vectors)

    def random(
        self,
        n: int,
        *,
        half_twists: int | None = None,
        seed: int | None = None,
        attempts: int = 8,
        noise: float = 0.2,
    ) -> FloatArray:
        """A regular closed ring with ``n`` hinges, at random.

        It is the projection of a :meth:`twisted_circle` with ``half_twists``
        half-twists (``3 <= half_twists <= n - 3`` of the parity of the sign,
        chosen at random when omitted, nearest to ``n mu / pi`` when the
        torsion is fixed) whose binormals are moved by Gaussian noise of size
        ``noise``.  Such rings keep away from cusps; the projected ring
        usually keeps ``2 SL = half_twists``.
        """

        n = int(n)
        choices = [k for k in range(3, n - 2) if (-1) ** k == self.sign]
        if not choices:
            raise ValueError(f"no regular closed ring has {n} hinges and this sign")
        rng = np.random.default_rng(seed)
        if half_twists is None:
            if self.torsion_angle is None:
                half_twists = int(rng.choice(choices))
            else:
                target = n * self.torsion_angle / np.pi
                half_twists = min(choices, key=lambda k: abs(k - target))
        start = self.twisted_circle(n, half_twists)[:-1]
        for _ in range(int(attempts)):
            vectors = start + noise * rng.standard_normal(start.shape)
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            try:
                binormals = self.project(
                    self.complete(vectors), tol=1e-12, max_iter=200
                )
            except RuntimeError:
                continue
            if is_regular(binormals, margin=1e-6):
                return binormals
        raise RuntimeError(f"no closed ring with {n} hinges after {attempts} attempts")
