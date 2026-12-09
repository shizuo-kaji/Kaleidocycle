"""Minimisers and critical points of objectives on the closed kaleidocycles.

The closed rings are the zeros of the constraint map of
:class:`~kaleidocycle.constraints.Constraints` in the unknowns
``x = (B[0], ..., B[N-1], c)``, where ``c = cos(mu)`` is an unknown only when
the torsion is free.  The objectives, in the notation of the paper, are

``"torsion"``
    the torsion angle ``mu``.  With free torsion its cosine is the last
    unknown, so minimising ``mu`` is maximising a linear function.
``"e1"``
    the bending energy ``E1 = sum log(1 + kappa[n]**2 / 4)``.
``"e2"``
    ``E2 = 1/2 sum kappa[n] kappa[n+1]`` with ``kappa[N] = sign * kappa[0]``.
    It is unbounded below and above (near cusps): use it for critical points
    rather than for minimisation.

or a callable of the binormals ``(N + 1, 3)``.  On a closed ring
``sin(phi[n]) = det(B[n-1], B[n], B[n+1]) / sin(mu)**2`` and
``1 + cos(phi[n]) = (1 - <B[n-1], B[n+1]>) / sin(mu)**2``, so the Cayley
curvature is the rational function

    kappa[n] = 2 det(B[n-1], B[n], B[n+1]) / (1 - <B[n-1], B[n+1]>)

of the binormals, with ``B[-1] = sign * B[N-1]`` and ``B[N] = sign * B[0]``.
The energies use this expression, so their gradients are short and exact.

:func:`minimise` runs SciPy's trust-region SQP method with the analytic
Jacobian of the constraints and their constant Hessian, then projects the
result onto the closed rings.  :func:`stationarity` returns the Lagrange
multipliers of the first-order condition ``grad f = J^T multiplier``, and
:func:`critical_point` solves that condition by Newton's method, so it also
reaches saddles.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import BFGS, NonlinearConstraint, minimize

from .constraints import Constraints, is_regular
from .geometry import Kaleidocycle

FloatArray = NDArray[np.float64]
Objective = str | Callable[[FloatArray], float]

__all__ = [
    "OBJECTIVES",
    "Minimum",
    "Stationarity",
    "critical_point",
    "default_objective",
    "minimise",
    "search",
    "stationarity",
]

OBJECTIVES = ("torsion", "e1", "e2")

_SAME_VALUE = 1e-6


def default_objective(n: int, *, sign: int) -> tuple[str, bool]:
    """The objective and direction ``(name, maximise)`` used by default.

    The torsion degenerates to ``mu = 0`` (all binormals equal) on oriented
    rings and to ``mu = pi`` (alternating binormals) when
    ``(-1)**N == sign``.  The default avoids both: the minimum torsion on
    anti-oriented rings with odd ``N``, the bending energy ``E1`` on oriented
    rings with even ``N``, and the maximum torsion otherwise.
    """

    if sign == -1 and n % 2 == 1:
        return "torsion", False
    if sign == 1 and n % 2 == 0:
        return "e1", False
    return "torsion", True


# -- objectives ---------------------------------------------------------------


def _curvatures(
    vectors: FloatArray, sign: int
) -> tuple[FloatArray, tuple[FloatArray, FloatArray, FloatArray]]:
    """``kappa`` and its gradients in ``B[n-1]``, ``B[n]`` and ``B[n+1]``."""

    previous = np.roll(vectors, 1, axis=0)
    previous[0] *= sign
    following = np.roll(vectors, -1, axis=0)
    following[-1] *= sign
    product = np.cross(vectors, following)
    determinant = np.einsum("ij,ij->i", previous, product)
    gap = 1.0 - np.einsum("ij,ij->i", previous, following)
    kappa = 2.0 * determinant / gap
    half = (kappa / 2.0)[:, None]
    scale = (2.0 / gap)[:, None]
    gradients = (
        scale * (product + half * following),
        scale * np.cross(following, previous),
        scale * (np.cross(previous, vectors) + half * previous),
    )
    return kappa, gradients


def _pull_back(
    weights: FloatArray,
    gradients: tuple[FloatArray, FloatArray, FloatArray],
    sign: int,
) -> FloatArray:
    """``sum weights[n] * grad kappa[n]`` as an ``(N, 3)`` array."""

    to_previous, to_self, to_following = (weights[:, None] * g for g in gradients)
    to_previous[0] *= sign
    to_following[-1] *= sign
    return to_self + np.roll(to_previous, -1, axis=0) + np.roll(to_following, 1, axis=0)


def _twisted(values: FloatArray, offset: int, sign: int) -> FloatArray:
    """``values[n + offset]`` for ``offset = +-1``, extended by the sign."""

    shifted = np.roll(values, -offset)
    shifted[-1 if offset == 1 else 0] *= sign
    return shifted


def _derivative(
    function: Callable[[FloatArray], ArrayLike], x: FloatArray
) -> FloatArray:
    """Central differences: the gradient of a scalar, rows ``d function / d x[k]``."""

    step = 1e-6
    return np.array(
        [
            (function(x + e) - function(x - e)) / (2.0 * step)
            for e in step * np.eye(x.size)
        ]
    )


def _objective(
    objective: Objective, constraints: Constraints
) -> Callable[[FloatArray], tuple[float, FloatArray]]:
    """The value and gradient of an objective in the unknowns ``x``."""

    sign = constraints.sign

    if objective == "torsion":
        if not constraints.free:
            raise ValueError("the torsion objective needs free torsion")

        def torsion(x: FloatArray) -> tuple[float, FloatArray]:
            gradient = np.zeros_like(x)
            gradient[-1] = -1.0 / np.sqrt(1.0 - x[-1] ** 2)
            return float(np.arccos(x[-1])), gradient

        return torsion

    if objective in ("e1", "e2"):

        def energy(x: FloatArray) -> tuple[float, FloatArray]:
            vectors = constraints.unpack(x)[0][:-1]
            kappa, gradients = _curvatures(vectors, sign)
            if objective == "e1":
                weights = 1.0 + kappa**2 / 4.0
                value, derivative = np.sum(np.log(weights)), kappa / (2.0 * weights)
            else:
                following = _twisted(kappa, 1, sign)
                value = 0.5 * np.dot(kappa, following)
                derivative = 0.5 * (following + _twisted(kappa, -1, sign))
            gradient = np.zeros_like(x)
            gradient[: vectors.size] = _pull_back(derivative, gradients, sign).ravel()
            return float(value), gradient

        return energy

    if callable(objective):

        def custom(x: FloatArray) -> tuple[float, FloatArray]:
            def value(y: FloatArray) -> float:
                return float(objective(constraints.unpack(y)[0]))

            return value(x), _derivative(value, x)

        return custom

    raise ValueError(f"unknown objective {objective!r}: use {OBJECTIVES} or a callable")


def _lagrange(gradient: FloatArray, jacobian: FloatArray) -> tuple[FloatArray, float]:
    """The least-squares solution of ``gradient = J^T multiplier`` and its residual."""

    multiplier = np.linalg.lstsq(jacobian.T, gradient, rcond=None)[0]
    return multiplier, float(np.linalg.norm(gradient - jacobian.T @ multiplier))


# -- minimisation -------------------------------------------------------------


@dataclass(frozen=True)
class Minimum:
    """The ring reached by :func:`minimise` and the solver's report.

    ``success`` means that the solver converged and that the ring is a
    critical point (see :func:`minimise`).  ``kaleidocycle.metadata`` records
    ``objective``, ``maximise`` and ``value``.
    """

    kaleidocycle: Kaleidocycle
    value: float
    success: bool
    iterations: int
    message: str


def _resolve(
    objective: Objective | None, maximise: bool, n: int, sign: int
) -> tuple[Objective, bool]:
    if objective is not None:
        return objective, maximise
    if maximise:
        raise ValueError("maximise needs an explicit objective")
    return default_objective(n, sign=sign)


def minimise(
    binormals: ArrayLike,
    *,
    sign: int,
    objective: Objective | None = None,
    maximise: bool = False,
    torsion_angle: float | None = None,
    tol: float = 1e-10,
    max_iter: int = 1000,
) -> Minimum:
    """Minimise (or maximise) an objective over the closed rings.

    The search starts from ``binormals`` (``(N + 1, 3)``, not necessarily
    closed) and keeps the torsion angle fixed when ``torsion_angle`` is
    given.  ``objective=None`` takes :func:`default_objective`.  The result
    is a success when the solver converges and the stationarity residual of
    the closed ring is below ``sqrt(tol)``; starts close to the degenerate
    rings ``|cos(mu)| = 1`` may end at neither.  Raises ``RuntimeError`` when
    the solver ends away from the regular closed rings.
    """

    start = np.asarray(binormals, dtype=float)
    n = start.shape[0] - 1
    objective, maximise = _resolve(objective, maximise, n, sign)
    constraints = Constraints(sign, torsion_angle)
    evaluate = _objective(objective, constraints)
    direction = -1.0 if maximise else 1.0

    if objective == "torsion":
        # mu decreases with its cosine, the last unknown: a linear objective.
        slope = np.zeros(3 * n + 1)
        slope[-1] = -direction

        def fun(x: FloatArray) -> tuple[float, FloatArray]:
            return float(slope @ x), slope

        def hessian(x: FloatArray) -> FloatArray:
            return np.zeros((x.size, x.size))

    else:

        def fun(x: FloatArray) -> tuple[float, FloatArray]:
            value, gradient = evaluate(x)
            return direction * value, direction * gradient

        hessian = BFGS()

    closure = NonlinearConstraint(
        constraints.equations,
        0.0,
        0.0,
        jac=constraints.jacobian,
        hess=lambda x, weights: constraints.hessian(weights),
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="delta_grad == 0.0")
        result = minimize(
            fun,
            constraints.pack(start),
            jac=True,
            hess=hessian,
            method="trust-constr",
            constraints=[closure],
            options={"gtol": tol, "xtol": tol, "maxiter": int(max_iter)},
        )
    try:
        closed = constraints.project(constraints.unpack(result.x)[0])
    except RuntimeError as error:
        raise RuntimeError(f"no closed ring reached: {result.message}") from error
    if not is_regular(closed):
        raise RuntimeError("the solver reached a ring with a cusp or extreme torsion")
    x = constraints.pack(closed)
    value, gradient = evaluate(x)
    _, residual = _lagrange(gradient, constraints.jacobian(x))
    stationary = bool(residual < np.sqrt(tol))
    message = result.message
    if not stationary:
        message += f" Not stationary: residual {residual:.1e}."
    name = objective if isinstance(objective, str) else "callable"
    ring = Kaleidocycle(
        closed,
        sign,
        metadata={"objective": name, "maximise": maximise, "value": value},
    )
    success = bool(result.success) and stationary
    return Minimum(ring, value, success, int(result.nit), message)


def search(
    n: int,
    *,
    sign: int,
    seeds: int | Iterable[int],
    objective: Objective | None = None,
    maximise: bool = False,
    torsion_angle: float | None = None,
    self_linking: float | None = None,
    tol: float = 1e-10,
    max_iter: int = 1000,
) -> list[Minimum]:
    """The distinct minima reached from random closed rings, best first.

    Seed ``s`` starts from ``Constraints(sign).random(n, seed=s)``, as
    :meth:`Kaleidocycle.minimise` does; ``seeds`` is a count or the seeds
    themselves.  Seeds whose start or minimisation fails are skipped.  Two
    minima are the same when their values agree to ``1e-6`` and so do their
    self-linking numbers ``SL``; each minimum records the seeds that reached
    it as ``metadata["seeds"]``.  ``self_linking`` keeps only the minima with
    that ``SL``, a half-integer that is constant on each component of the
    closed rings without self-intersection: the search does not steer
    towards it.
    """

    objective, maximise = _resolve(objective, maximise, n, sign)
    found: list[tuple[Minimum, list[int]]] = []
    for seed in range(seeds) if isinstance(seeds, int) else seeds:
        try:
            minimum = minimise(
                Constraints(sign).random(n, seed=seed),
                sign=sign,
                objective=objective,
                maximise=maximise,
                torsion_angle=torsion_angle,
                tol=tol,
                max_iter=max_iter,
            )
        except RuntimeError:
            continue
        linking = minimum.kaleidocycle.self_linking
        if not minimum.success or (
            self_linking is not None and abs(linking - self_linking) > 0.25
        ):
            continue
        for known, reached in found:
            if (
                abs(known.value - minimum.value)
                <= _SAME_VALUE * max(1.0, abs(minimum.value))
                and abs(known.kaleidocycle.self_linking - linking) < 0.25
            ):
                reached.append(seed)
                break
        else:
            found.append((minimum, [seed]))
    found.sort(key=lambda item: item[0].value, reverse=maximise)
    return [
        replace(
            minimum,
            kaleidocycle=replace(
                minimum.kaleidocycle,
                metadata={**minimum.kaleidocycle.metadata, "seeds": tuple(reached)},
            ),
        )
        for minimum, reached in found
    ]


# -- first-order condition ----------------------------------------------------


@dataclass(frozen=True)
class Stationarity:
    """The Lagrange condition ``grad f = J^T multiplier`` at a ring.

    ``multiplier`` has one entry per equation (``N`` norms, ``N`` torsion
    equations, three closure components) and solves the condition in the
    least-squares sense; ``residual`` is the norm of
    ``grad f - J^T multiplier``, the gradient projected onto the tangent
    space of the closed rings, which vanishes exactly at critical points.
    """

    multiplier: FloatArray
    residual: float


def stationarity(
    binormals: ArrayLike,
    *,
    sign: int,
    objective: Objective | None = None,
    torsion_angle: float | None = None,
) -> Stationarity:
    """The first-order condition of an objective at a closed ring.

    ``objective=None`` takes :func:`default_objective`; the torsion is free
    unless ``torsion_angle`` is given.
    """

    constraints = Constraints(sign, torsion_angle)
    x = constraints.pack(binormals)
    if objective is None:
        objective = default_objective(np.shape(binormals)[0] - 1, sign=sign)[0]
    _, gradient = _objective(objective, constraints)(x)
    return Stationarity(*_lagrange(gradient, constraints.jacobian(x)))


def critical_point(
    binormals: ArrayLike,
    *,
    sign: int,
    objective: Objective | None = None,
    torsion_angle: float | None = None,
    tol: float = 1e-10,
    max_iter: int = 50,
) -> Kaleidocycle:
    """A critical point of an objective near a closed ring: minimum or saddle.

    Newton's method on the Lagrange system ``grad f = J^T multiplier``,
    ``Phi = 0``.  Its Jacobian ``[[f'' - Hess<multiplier, Phi>, -J^T],
    [J, 0]]`` takes the constant Hessian of the constraints and central
    differences of the gradient of ``f``; the minimum-norm steps ignore the
    degenerate directions of the critical set, such as the rotations.  The
    ring's metadata records ``objective`` and ``value``.  Raises
    ``RuntimeError`` when the residual does not fall below ``tol``.
    """

    constraints = Constraints(sign, torsion_angle)
    x = constraints.pack(binormals)
    if objective is None:
        objective = default_objective(np.shape(binormals)[0] - 1, sign=sign)[0]
    evaluate = _objective(objective, constraints)
    gradient = evaluate(x)[1]
    multiplier = _lagrange(gradient, constraints.jacobian(x))[0]
    for _ in range(int(max_iter) + 1):
        jacobian = constraints.jacobian(x)
        residual = np.concatenate(
            (gradient - jacobian.T @ multiplier, constraints.equations(x))
        )
        if np.linalg.norm(residual) < tol:
            break
        hessian = _derivative(lambda y: evaluate(y)[1], x)
        hessian = 0.5 * (hessian + hessian.T) - constraints.hessian(multiplier)
        zeros = np.zeros((jacobian.shape[0],) * 2)
        system = np.block([[hessian, -jacobian.T], [jacobian, zeros]])
        step = np.linalg.lstsq(system, -residual, rcond=None)[0]
        x = x + step[: x.size]
        multiplier = multiplier + step[x.size :]
        gradient = evaluate(x)[1]
    else:
        raise RuntimeError("Newton's method did not reach a critical point")
    closed = constraints.project(constraints.unpack(x)[0])
    name = objective if isinstance(objective, str) else "callable"
    value = evaluate(constraints.pack(closed))[0]
    return Kaleidocycle(closed, sign, metadata={"objective": name, "value": value})
