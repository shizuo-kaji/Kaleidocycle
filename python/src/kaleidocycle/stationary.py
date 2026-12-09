"""The stationary recurrence, its Lax vector and the axis of the chain.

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
the first mKdV field.  The twisted-periodic solutions are the critical
points of ``E2 - lambda E1``.

For a twisted-periodic solution the stationary Lax vector spans the axis of
the twisted holonomy at every angle.  The Hamiltonian field of every
spectral function is therefore a multiple of the first mKdV field there:

    X^(j) = beta[j] X^(1),
    sum_j beta[j] t^(j-1)
        = (1 - 2 lambda t + (lambda^2 + 4 (J - 1)) t^2)^(-1/2),

and, for anti-oriented rings,

    X^(-1) = -(1 - cos(mu)) / chi X^(1),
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

:class:`Stationary` collects these facts for one sequence and multiplier;
:meth:`Stationary.axis` returns the axis of a chain as a :class:`ChainAxis`.
"""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .holonomy import holonomy_axis
from .integrable import (
    FramedPolygon,
    _curvatures,
    _negative_flow_scale,
    _potential,
    _sign,
    lift_coefficients,
    second_hamiltonian,
    twisted_shift,
)
from .line_complex import kirchhoff_constant

FloatArray = NDArray[np.float64]

__all__ = ["ChainAxis", "Stationary", "quadratic_inertia"]


def quadratic_inertia(
    matrix: ArrayLike, *, tol: float | None = None
) -> tuple[int, int, int]:
    """Inertia ``(positive, negative, zero)`` of a symmetric matrix.

    Eigenvalues below ``tol`` in absolute value count as zero; the default is
    ``1e-8`` times the largest absolute eigenvalue (at least ``1e-8``).
    """

    sym = np.asarray(matrix, dtype=float)
    eigenvalues = np.linalg.eigvalsh(0.5 * (sym + sym.T))
    if eigenvalues.size == 0:
        return (0, 0, 0)
    scale = max(float(np.max(np.abs(eigenvalues))), 1.0)
    cutoff = 1e-8 * scale if tol is None else float(tol)
    positive = int(np.sum(eigenvalues > cutoff))
    negative = int(np.sum(eigenvalues < -cutoff))
    return (positive, negative, int(eigenvalues.size - positive - negative))


@dataclass(frozen=True, slots=True, eq=False)
class ChainAxis:
    """Axis and moment of a chain whose curvature solves the recurrence.

    ``vector`` is ``V`` and ``moment`` is ``W``, averaged over the vertices;
    ``point`` is the point nearest the origin of the line
    ``{P : s P x V = W - <W, V> V / |V|^2}``, the axis of the chain.
    ``residual`` is the largest deviation of the individual values of ``V``
    and ``W`` from their means.  It vanishes exactly when the curvature
    satisfies the stationary recurrence with the given multiplier.

    ``radii`` holds the vectors ``h[0], ..., h[N]`` from the axis to the
    vertices, and ``angles`` the signed angles ``alpha[0], ..., alpha[N-1]``
    from ``h[n]`` to ``h[n+1]`` about the direction of ``V``.  With
    ``I = 4 (J - 1)``, ``xi = lambda - 2c`` and ``v = |V|``,

        |h[n]|^2 = (kappa[n]^2 + 4 I / v^2) / (s^2 v^2),
        V . (h[n] x h[n+1]) / v = (2 I + xi kappa[n] kappa[n+1]) / (s^2 v^3),

    and the angles agree with :meth:`Stationary.axial_angles`.
    """

    vector: FloatArray
    moment: FloatArray
    point: FloatArray
    residual: float
    radii: FloatArray
    angles: FloatArray

    @property
    def direction(self) -> FloatArray:
        """Unit vector along the axis."""

        return self.vector / np.linalg.norm(self.vector)

    @property
    def closing_angle(self) -> float:
        """The closing angle ``Theta = -sum(alpha)``."""

        return -float(np.sum(self.angles))

    @property
    def turns(self) -> float:
        """``sum(alpha) / (2 pi)``; the axial winding number of a closed ring."""

        return float(np.sum(self.angles)) / (2.0 * np.pi)


@dataclass(frozen=True, slots=True, eq=False)
class Stationary:
    """A sequence ``kappa`` with the multiplier ``lambda`` of the recurrence

        D[n] (kappa[n-1] + kappa[n+1]) = lambda kappa[n],

    with the boundary condition ``kappa[n+N] = sign * kappa[n]``.  Nothing
    is assumed about closure, and ``residual`` measures how far the sequence
    is from a solution; the other quantities are exact on solutions.

    ``excess`` is ``I = 4 (J - 1)``.  It is computed from the curvatures
    unless a closed form is supplied, as :class:`EllipticFamily
    <kaleidocycle.elliptic.EllipticFamily>` does; on long rings ``J - 1`` is
    small and its digits matter for the closing angle.
    """

    curvatures: FloatArray
    multiplier: float
    _: KW_ONLY
    sign: int
    excess: float | None = None

    def __post_init__(self) -> None:
        kappa = _curvatures(self.curvatures)
        object.__setattr__(self, "curvatures", kappa)
        object.__setattr__(self, "multiplier", float(self.multiplier))
        object.__setattr__(self, "sign", _sign(self.sign))
        if self.excess is None:
            # D[n] D[n+1] - 1 = (kappa[n]^2 + kappa[n+1]^2) / 4 + b[n]^2 / 16
            # with b[n] = kappa[n] kappa[n+1]; subtracting 1 from J instead
            # loses the digits of 1 / (J - 1).
            following = self._following
            product = kappa * following
            values = (
                (kappa - following) ** 2
                + (2.0 - self.multiplier) * product
                + 0.25 * product * product
            )
            object.__setattr__(self, "excess", float(np.mean(values)))
        else:
            object.__setattr__(self, "excess", float(self.excess))

    @classmethod
    def from_curvatures(cls, curvatures: ArrayLike, *, sign: int) -> Stationary:
        """The sequence with its least-squares multiplier.

        ``lambda = <kappa, D (kappa[n-1] + kappa[n+1])> / <kappa, kappa>``; on a
        solution of the recurrence it is the multiplier.
        """

        kappa = _curvatures(curvatures)
        squared = float(kappa @ kappa)
        if squared == 0.0:
            raise ValueError("the zero sequence has no unique multiplier")
        neighbours = twisted_shift(kappa, -1, sign=sign) + twisted_shift(
            kappa, 1, sign=sign
        )
        multiplier = float(kappa @ ((1.0 + kappa**2 / 4.0) * neighbours)) / squared
        return cls(kappa, multiplier, sign=sign)

    @property
    def _following(self) -> FloatArray:
        return twisted_shift(self.curvatures, 1, sign=self.sign)

    # -- the recurrence and its invariant ------------------------------------

    @property
    def residual(self) -> FloatArray:
        """``D[n] (kappa[n-1] + kappa[n+1]) - lambda kappa[n]``."""

        kappa = self.curvatures
        neighbours = twisted_shift(kappa, -1, sign=self.sign) + self._following
        return (1.0 + kappa**2 / 4.0) * neighbours - self.multiplier * kappa

    @property
    def invariants(self) -> FloatArray:
        """The ``N`` values ``D[n] D[n+1] - lambda kappa[n] kappa[n+1] / 4``.

        They agree on a solution; this is the biquadratic invariant of the
        QRT map ``(kappa[n-1], kappa[n]) -> (kappa[n], kappa[n+1])``.
        """

        kappa = self.curvatures
        weights = 1.0 + kappa**2 / 4.0
        return (
            weights * twisted_shift(weights, 1, sign=1)
            - 0.25 * self.multiplier * kappa * self._following
        )

    @property
    def invariant(self) -> float:
        """The invariant ``J = 1 + I / 4``."""

        return 1.0 + 0.25 * self.excess

    @property
    def torsion_angle(self) -> float:
        """The torsion angle ``mu`` with ``lambda = 2 cos(mu) + E2 / N``.

        At this angle the axial advance vanishes: a chain with these
        curvatures and frame monodromy is closed, and on a closed ring this
        is its torsion angle.  On the cn families it is the branch ``c_m(k)``
        at every modulus.
        """

        kappa = self.curvatures
        cosine = 0.5 * (
            self.multiplier - second_hamiltonian(kappa, sign=self.sign) / kappa.size
        )
        if not -1.0 < cosine < 1.0:
            raise ValueError(
                f"the closing torsion cosine {cosine:.6g} is not in (-1, 1)"
            )
        return float(np.arccos(cosine))

    # -- the Lax vector and the proportional flows --------------------------

    def lax_vector(self, spectral_angle: float) -> FloatArray:
        """Stationary Lax vectors ``a[0](nu), ..., a[N-1](nu)`` as rows.

        The sequence is transported at the angle ``nu`` exactly when the
        curvatures satisfy the recurrence.  For a twisted-periodic solution
        ``a[n+N] = H_sigma a[n]``, and ``a[0]`` is fixed by the twisted
        holonomy at ``nu``.
        """

        kappa, following = self.curvatures, self._following
        cosine, sine = np.cos(float(spectral_angle)), np.sin(float(spectral_angle))
        return np.column_stack(
            (
                self.multiplier - 2.0 * cosine - 0.5 * kappa * following,
                cosine * kappa - following,
                sine * kappa,
            )
        )

    def beta(self, count: int) -> FloatArray:
        """Constants ``beta[1], ..., beta[count]`` with ``X^(j) = beta[j] X^(1)``.

        They are the Taylor coefficients of
        ``(1 - 2 lambda t + (lambda^2 + 4 (J - 1)) t^2)^(-1/2)``, that is,
        ``beta[j] = w^(j-1) P[j-1](lambda / w)`` with the Legendre polynomials
        ``P`` and ``w^2 = lambda^2 + 4 (J - 1)``.  Thus ``beta[1] = 1``,
        ``beta[2] = lambda`` and ``beta[3] = lambda^2 - 2 (J - 1)``.  They
        depend only on ``lambda`` and ``J``, so they are constant along a
        critical circle.
        """

        size = int(count)
        if size < 1:
            raise ValueError("count must be positive")
        lam = self.multiplier
        squared = lam * lam + self.excess
        beta = np.empty(size, dtype=float)
        beta[0] = 1.0
        if size > 1:
            beta[1] = lam
        for degree in range(1, size - 1):
            beta[degree + 1] = (
                (2 * degree + 1) * lam * beta[degree]
                - degree * squared * beta[degree - 1]
            ) / (degree + 1)
        return beta

    def sine_gordon_ratio(self, torsion_angle: float) -> float:
        """The constant ``r`` with ``X^(-1) = r X^(1)``; requires ``sign=-1``.

        At the angle zero the stationary Lax vector is
        ``a[n](0) = -2 chi (cos u[n], sin u[n], 0)`` for the sine--Gordon
        potential ``u``, with ``chi^2 = (1 - lambda / 2)^2 + J - 1``, and
        ``r = -(1 - cos(mu)) / chi``.  ``chi`` vanishes only at the zero
        sequence, where both fields vanish.
        """

        if self.sign != -1:
            raise ValueError("the sine-Gordon flow requires sign=-1")
        potential = _potential(self.curvatures)
        lax = self.lax_vector(0.0)
        chi = -0.5 * float(
            np.mean(lax[:, 0] * np.cos(potential) + lax[:, 1] * np.sin(potential))
        )
        if chi == 0.0:
            raise ValueError("the stationary Lax vector vanishes at the angle zero")
        return -_negative_flow_scale(float(torsion_angle)) / chi

    def closing_defect_ratio(self, source_angle: float) -> float:
        """The constant ``r`` with ``closing_defect_field(eta) = r X^(1)``.

        The axial vector of the twisted holonomy at ``eta`` is ``m a[n](eta)``
        for the stationary Lax vector ``a``, and ``r = -m``.  It vanishes when
        the holonomy at ``eta`` is the identity or a half-turn.
        """

        lax = self.lax_vector(source_angle)
        squared = float(np.sum(lax * lax))
        if squared == 0.0:
            raise ValueError("the stationary Lax vector vanishes at this angle")
        axis = holonomy_axis(self.curvatures, source_angle, sign=self.sign)
        return -float(np.sum(axis * lax)) / squared

    # -- closure along the axis ---------------------------------------------

    def axial_advance(self, torsion_angle: float) -> float:
        """The number ``N (lambda - 2 cos(mu)) - E2``.

        For a twisted-periodic solution of the recurrence whose chain at the
        angle ``mu`` has frame monodromy, it equals
        ``sin(mu) <gamma[N] - gamma[0], V>``, and ``gamma[N] - gamma[0]`` is
        parallel to the axis ``V``.  The chain is closed exactly when it
        vanishes.
        """

        kappa = self.curvatures
        xi = self.multiplier - 2.0 * float(np.cos(torsion_angle))
        return kappa.size * xi - second_hamiltonian(kappa, sign=self.sign)

    def axial_angles(self, torsion_angle: float) -> FloatArray:
        """Angles ``alpha[n]`` swept by the edges about the axis, in closed form.

        With ``I = 4 (J - 1)``, ``xi = lambda - 2c``, ``v = |V|`` and
        ``b[n] = kappa[n] kappa[n+1]``,

            cot(alpha[n]) = (4 I + c v^2 b[n]) / (v (2 I + xi b[n])).

        For ``I > 0``, in particular on the cn families, ``2 I + xi b[n] >= I``
        and every angle lies in ``(0, pi)``: the axial projection of the
        centre line turns monotonically about the axis.  The rotation
        ``F[N] H_sigma^-1`` (with ``F[0]`` the identity) is the rotation about
        ``V`` through ``sum(alpha)``, and the closing angle is ``-sum(alpha)``.
        """

        mu = float(torsion_angle)
        if not 0.0 < mu < np.pi:
            raise ValueError("torsion_angle must lie strictly between 0 and pi")
        cosine, sine = np.cos(mu), np.sin(mu)
        product = self.curvatures * self._following
        invariant = self.excess
        xi = self.multiplier - 2.0 * cosine
        length = float(np.sqrt(xi * xi + invariant)) / sine
        return np.arctan2(
            length * (2.0 * invariant + xi * product),
            4.0 * invariant + cosine * length**2 * product,
        )

    # -- the second variation -----------------------------------------------

    def jacobi_operator(self) -> FloatArray:
        """Jacobi operator ``Hess(E2 - lambda E1)`` on twisted sequences.

        ``(S + S^-1) / 2 - lambda diag((1 - kappa^2 / 4) / (2 D^2))`` with the
        twisted shift ``S``.  On a solution its kernel contains ``X^(1)``.
        """

        kappa = self.curvatures
        shift = twisted_shift(np.eye(kappa.size), 1, sign=self.sign)
        weights = 1.0 + kappa**2 / 4.0
        diagonal = self.multiplier * (1.0 - kappa**2 / 4.0) / (2.0 * weights**2)
        return 0.5 * (shift + shift.T) - np.diag(diagonal)

    def restricted_inertia(self, *, tol: float | None = None) -> tuple[int, int, int]:
        """Inertia of the Jacobi operator on the complement of ``grad E1``.

        On the cn family with ``0 < m < N/2`` it is ``(m - 1, N - m - 1, 1)``
        at every modulus, closing or not, and the radical is spanned by the
        first mKdV field.  This is the algebraic input of the index theorem.
        """

        kappa = self.curvatures
        gradient = kappa / (2.0 * (1.0 + kappa**2 / 4.0))
        if not np.any(gradient):
            raise ValueError("the gradient of E1 vanishes at the zero sequence")
        basis, _ = np.linalg.qr(
            np.column_stack((gradient, np.eye(kappa.size))), mode="reduced"
        )
        complement = basis[:, 1 : kappa.size]
        return quadratic_inertia(
            complement.T @ self.jacobi_operator() @ complement, tol=tol
        )

    # -- a chain with these curvatures --------------------------------------

    def _chain(self, chain: FramedPolygon) -> FramedPolygon:
        same = chain.curvatures.shape == self.curvatures.shape and np.allclose(
            chain.curvatures, self.curvatures
        )
        if chain.sign != self.sign or not same:
            raise ValueError("the chain does not have these curvatures and sign")
        return chain

    def axis(self, chain: FramedPolygon) -> ChainAxis:
        """Axis ``V``, moment ``W`` and axial projection of a chain, closed or not.

        ``V = F[n] a[n](mu) / s`` for the stationary Lax vector at the torsion
        angle of the chain, and ``W = 2 s T[n] + kappa[n] B[n+1] + s gamma[n] x
        V`` (:func:`~kaleidocycle.line_complex.kirchhoff_constant`).  At a
        torsion-critical closed ring ``V`` is the height vector, ``-V / (2N)``
        the Lagrange multiplier of the closing constraint, and
        ``(W - c V, s V)`` the self-stress.
        """

        self._chain(chain)
        sine = float(np.sin(chain.torsion_angle))
        lax = self.lax_vector(chain.torsion_angle)
        vectors = np.einsum("nij,nj->ni", chain.frames[:-1], lax) / sine
        vector = vectors.mean(axis=0)
        moments = kirchhoff_constant(chain, vector)
        moment = moments.mean(axis=0)
        residual = float(
            max(np.max(np.abs(vectors - vector)), np.max(np.abs(moments - moment)))
        )
        squared = float(vector @ vector)
        if squared == 0.0:
            raise ValueError("the axis vanishes: the curvature is zero")
        transverse = moment - (moment @ vector) / squared * vector
        point = np.cross(vector, transverse) / (sine * squared)
        direction = vector / np.sqrt(squared)
        offsets = chain.vertices - point
        radii = offsets - np.outer(offsets @ direction, direction)
        angles = np.arctan2(
            np.cross(radii[:-1], radii[1:]) @ direction,
            np.einsum("ni,ni->n", radii[:-1], radii[1:]),
        )
        return ChainAxis(vector, moment, point, residual, radii, angles)

    def angular_velocity(self, chain: FramedPolygon) -> FloatArray:
        """World-frame angular velocities ``F[n] (w2[n] - lambda w1[n])``.

        ``w1`` and ``w2`` are the angular lifts of ``X^(1)`` and ``X^(2)``.
        On a solution the ``N`` rows agree and equal ``-s^2 V``: the
        stationary combination of the two flows moves all frames by one
        infinitesimal rotation.
        """

        self._chain(chain)
        first, second = (
            lift_coefficients(
                chain.curvatures, chain.torsion_angle, flow=flow, sign=self.sign
            ).angular
            for flow in (1, 2)
        )
        local = second - self.multiplier * first
        return np.einsum("nij,nj->ni", chain.frames[:-1], local)
