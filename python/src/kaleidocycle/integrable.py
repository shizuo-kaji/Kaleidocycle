"""Integrable deformations of regular kaleidocycles.

This module implements the curvature-coordinate model and the compatible
semi-discrete flows described in ``Integrable deformations of kaleidocycles``.
The fundamental coordinate is the Cayley curvature

``kappa[n] = 2 * tan(phi[n] / 2)``,

not the bending angle ``phi`` itself.  Boundary values are evaluated with
the twisted convention ``x[n + N] = sign * x[n]``, where ``sign=1`` denotes
an oriented kaleidocycle and ``sign=-1`` an anti-oriented one.

The flows are indexed by a non-zero integer ``j``.  For ``j >= 1``,
``X^(j)`` is the ``j``-th field of the positive semi-discrete mKdV
hierarchy; for ``j <= -1`` it is the ``|j|``-th field of the negative
hierarchy of anti-oriented rings, and ``X^(-1)`` is the semi-discrete
sine--Gordon field.  The negative fields depend on the torsion angle ``mu``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np
from numpy.polynomial import chebyshev
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

FloatArray = NDArray[np.float64]

__all__ = [
    "FramedPolygon",
    "IntegrableEvolution",
    "LiftCoefficients",
    "SpectralCurveDiagnostics",
    "cayley_curvatures",
    "curvature_angles",
    "curvature_weights",
    "first_hamiltonian",
    "framed_polygon_from_binormals",
    "hierarchy_field",
    "hierarchy_hamiltonian_gradients",
    "hierarchy_hamiltonians",
    "hierarchy_orbit_jacobian",
    "hierarchy_scalar_data",
    "integrate_curvature_flow",
    "lift_coefficients",
    "lifted_velocities",
    "negative_hierarchy_hamiltonians",
    "poisson_bracket",
    "poisson_operator",
    "reconstruct_framed_polygon",
    "recursion_operator",
    "rotation_1",
    "rotation_3",
    "scalar_lax_vector",
    "second_hamiltonian",
    "sine_gordon_potential",
    "spectral_curve_diagnostics",
    "spectral_integral_gradients",
    "spectral_integrals",
    "twisted_shift",
    "twisted_trace_polynomial",
]


# ---------------------------------------------------------------------------
# Validation helpers, shared by the modules of the integrable model
# ---------------------------------------------------------------------------


def _curvatures(values: ArrayLike, *, name: str = "curvatures") -> FloatArray:
    """One period of a finite real sequence with at least three entries."""

    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got {array.shape}")
    if array.size < 3:
        raise ValueError(f"{name} must contain at least three entries")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _sign(sign: int) -> int:
    if sign not in (-1, 1):
        raise ValueError("sign must be 1 (oriented) or -1 (anti-oriented)")
    return int(sign)


def _twist(sign: int) -> FloatArray:
    """The monodromy ``H_sigma = diag(1, sigma, sigma)`` of the frames."""

    return np.diag([1.0, float(_sign(sign)), float(_sign(sign))])


def _positive_integer(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a positive integer")
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _torsion_angle(value: float) -> float:
    angle = float(value)
    if not np.isfinite(angle) or not 0.0 < angle < np.pi:
        raise ValueError("torsion_angle must lie strictly between 0 and pi")
    return angle


def _flow(flow: int, sign: int) -> int:
    """The index ``j`` of the flow ``X^(j)``, checked against the sign."""

    if isinstance(flow, bool) or not isinstance(flow, (int, np.integer)):
        raise TypeError("flow must be a non-zero integer j")
    j = int(flow)
    if j == 0:
        raise ValueError("flow must be a non-zero integer: there is no X^(0)")
    if j < 0 and _sign(sign) != -1:
        raise ValueError("the negative flows X^(j), j <= -1, require sign=-1")
    return j


def _frame(value: ArrayLike | None) -> FloatArray:
    if value is None:
        return np.eye(3)
    frame = np.asarray(value, dtype=float)
    if frame.shape != (3, 3):
        raise ValueError("initial_frame must have shape (3, 3)")
    if not np.allclose(frame.T @ frame, np.eye(3), atol=1e-8):
        raise ValueError("initial_frame must be orthogonal")
    if not np.isclose(np.linalg.det(frame), 1.0, atol=1e-8):
        raise ValueError("initial_frame must have determinant 1")
    return frame


# ---------------------------------------------------------------------------
# Twisted sequences and curvature coordinates
# ---------------------------------------------------------------------------


def twisted_shift(values: ArrayLike, offset: int, *, sign: int) -> FloatArray:
    """Shift a finite sequence along its first axis using ``x[n + N] = sign * x[n]``.

    The returned entry at index ``n`` is the extended value ``x[n + offset]``.
    Unlike ``numpy.roll``, this handles anti-periodic wraparound correctly for
    arbitrary positive and negative offsets.  ``D = 1 + kappa**2 / 4`` and the
    tangents are periodic for either sign, so they are shifted with ``sign=1``.
    """

    array = np.asarray(values, dtype=float)
    if array.ndim < 1 or array.shape[0] == 0:
        raise ValueError("values must have a non-empty first axis")
    quotients, remainders = np.divmod(
        np.arange(array.shape[0]) + int(offset), array.shape[0]
    )
    factors = np.where(quotients % 2 == 0, 1.0, float(_sign(sign)))
    return factors.reshape((-1,) + (1,) * (array.ndim - 1)) * array[remainders]


def curvature_angles(curvatures: ArrayLike) -> FloatArray:
    """Convert Cayley curvatures to signed bending angles in ``(-pi, pi)``."""

    return 2.0 * np.arctan(_curvatures(curvatures) / 2.0)


def cayley_curvatures(angles: ArrayLike) -> FloatArray:
    """Convert signed bending angles to Cayley curvatures."""

    phi = _curvatures(angles, name="angles")
    if np.any(np.abs(phi) >= np.pi):
        raise ValueError("bending angles must lie strictly between -pi and pi")
    return 2.0 * np.tan(phi / 2.0)


def curvature_weights(curvatures: ArrayLike) -> FloatArray:
    """Return ``D[n] = 1 + kappa[n]**2 / 4``."""

    return 1.0 + _curvatures(curvatures) ** 2 / 4.0


# ---------------------------------------------------------------------------
# Frames and the based reconstruction
# ---------------------------------------------------------------------------


def rotation_1(angle: float) -> FloatArray:
    """Rotation ``R_1`` about the first coordinate axis."""

    cosine = np.cos(angle)
    sine = np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])


def rotation_3(angle: float) -> FloatArray:
    """Rotation ``R_3`` about the third coordinate axis."""

    cosine = np.cos(angle)
    sine = np.sin(angle)
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def _frames(
    curvatures: FloatArray,
    angle: float,
    sign: int,
    initial_frame: FloatArray | None = None,
) -> FloatArray:
    """Frames ``F[0], ..., F[N]`` with ``F[n+1] = F[n] L[n+1](angle)``.

    ``L[n](nu) = R_1(nu) R_3(phi[n])`` is the transfer matrix; the angle may
    be any real number.  ``F[0]`` is the identity unless given.
    """

    angles = curvature_angles(twisted_shift(curvatures, 1, sign=sign))
    torsion_rotation = rotation_1(float(angle))
    frames = np.empty((curvatures.size + 1, 3, 3), dtype=float)
    frames[0] = np.eye(3) if initial_frame is None else initial_frame
    for index, value in enumerate(angles):
        frames[index + 1] = frames[index] @ torsion_rotation @ rotation_3(value)
    return frames


@dataclass(frozen=True, slots=True)
class FramedPolygon:
    """Based reconstruction of a regular kaleidocycle from curvature data."""

    curvatures: FloatArray
    torsion_angle: float
    sign: int
    frames: FloatArray
    vertices: FloatArray

    @property
    def angles(self) -> FloatArray:
        """Signed bending angles."""

        return curvature_angles(self.curvatures)

    @property
    def tangents(self) -> FloatArray:
        """Unit edge tangents, one per curvature coordinate."""

        return self.frames[:-1, :, 0]

    @property
    def normals(self) -> FloatArray:
        """Frame normals, including the terminal frame."""

        return self.frames[:, :, 1]

    @property
    def binormals(self) -> FloatArray:
        """Unit binormals, including the terminal frame."""

        return self.frames[:, :, 2]

    @property
    def closure_residual(self) -> FloatArray:
        """Displacement after one period."""

        return self.vertices[-1] - self.vertices[0]

    @property
    def monodromy_residual(self) -> FloatArray:
        """Residual of ``F[N] = F[0] H_sigma``."""

        return self.frames[-1] - self.frames[0] @ _twist(self.sign)


def reconstruct_framed_polygon(
    curvatures: ArrayLike,
    torsion_angle: float,
    *,
    sign: int,
    initial_frame: ArrayLike | None = None,
    initial_vertex: ArrayLike | None = None,
) -> FramedPolygon:
    """Reconstruct frames and vertices using the discrete Frenet equation.

    The indexing follows the paper exactly:
    ``F[n+1] = F[n] R1(mu) R3(phi[n+1])``.  Thus the first recursion step
    uses the twisted value at curvature index 1.
    """

    kappa = _curvatures(curvatures)
    boundary_sign = _sign(sign)
    mu = _torsion_angle(torsion_angle)
    if initial_vertex is None:
        vertex_0 = np.zeros(3)
    else:
        vertex_0 = np.asarray(initial_vertex, dtype=float)
        if vertex_0.shape != (3,):
            raise ValueError("initial_vertex must have shape (3,)")

    frames = _frames(kappa, mu, boundary_sign, _frame(initial_frame))
    vertices = np.empty((kappa.size + 1, 3), dtype=float)
    vertices[0] = vertex_0
    vertices[1:] = vertex_0 + np.cumsum(frames[:-1, :, 0], axis=0)
    return FramedPolygon(kappa.copy(), mu, boundary_sign, frames, vertices)


def framed_polygon_from_binormals(
    binormals: ArrayLike,
    *,
    sign: int | None = None,
    torsion_tolerance: float = 1e-6,
) -> FramedPolygon:
    """Extract curvature coordinates and a moving frame from binormals.

    ``binormals`` must contain the terminal value, so its shape is
    ``(N + 1, 3)``.  The sign is read from the terminal row unless given.
    Constant torsion is validated before reconstruction.
    """

    vectors = np.asarray(binormals, dtype=float)
    if vectors.ndim != 2 or vectors.shape[1] != 3 or vectors.shape[0] < 4:
        raise ValueError("binormals must have shape (N + 1, 3), N >= 3")
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms == 0.0):
        raise ValueError("binormals must be nonzero")
    vectors = vectors / norms[:, None]

    if sign is None:
        same = np.linalg.norm(vectors[-1] - vectors[0])
        opposite = np.linalg.norm(vectors[-1] + vectors[0])
        boundary_sign = 1 if same <= opposite else -1
    else:
        boundary_sign = _sign(sign)
    if not np.allclose(vectors[-1], boundary_sign * vectors[0], atol=1e-5):
        raise ValueError("terminal binormal does not match the requested monodromy")

    dots = np.einsum("ij,ij->i", vectors[:-1], vectors[1:])
    if np.ptp(dots) > torsion_tolerance:
        raise ValueError("adjacent binormals do not have constant torsion")
    torsion_cosine = float(np.clip(np.mean(dots), -1.0, 1.0))
    if abs(torsion_cosine) >= 1.0 - 1e-12:
        raise ValueError("torsion angle must lie strictly between 0 and pi")
    mu = float(np.arccos(torsion_cosine))

    cross_products = np.cross(vectors[:-1], vectors[1:])
    cross_norms = np.linalg.norm(cross_products, axis=1)
    if np.any(cross_norms < 1e-12):
        raise ValueError("adjacent binormals must not be parallel")
    tangents = cross_products / cross_norms[:, None]
    normals = np.cross(vectors[:-1], tangents)
    previous_tangents = twisted_shift(tangents, -1, sign=1)
    sine = np.einsum("ij,ij->i", tangents, np.cross(vectors[:-1], previous_tangents))
    cosine = np.einsum("ij,ij->i", previous_tangents, tangents)
    kappa = cayley_curvatures(np.arctan2(sine, cosine))
    vertices = np.empty((kappa.size + 1, 3), dtype=float)
    vertices[0] = 0.0
    vertices[1:] = np.cumsum(tangents, axis=0)

    frames = np.empty((kappa.size + 1, 3, 3), dtype=float)
    frames[:-1, :, 0] = tangents
    frames[:-1, :, 1] = normals
    frames[:-1, :, 2] = vectors[:-1]
    frames[-1] = frames[0] @ _twist(boundary_sign)
    return FramedPolygon(kappa, mu, boundary_sign, frames, vertices)


# ---------------------------------------------------------------------------
# Poisson structure and the first two Hamiltonians
# ---------------------------------------------------------------------------


def _poisson(kappa: FloatArray, covectors: FloatArray, sign: int) -> FloatArray:
    """``P = D (S - S^-1) D`` applied along the first axis."""

    weights = (1.0 + kappa**2 / 4.0).reshape((-1,) + (1,) * (covectors.ndim - 1))
    weighted = weights * covectors
    return weights * (
        twisted_shift(weighted, 1, sign=sign) - twisted_shift(weighted, -1, sign=sign)
    )


def poisson_operator(
    curvatures: ArrayLike, covector: ArrayLike, *, sign: int
) -> FloatArray:
    """Apply ``P = D (S - S^-1) D`` to a covector."""

    kappa = _curvatures(curvatures)
    gradient = _curvatures(covector, name="covector")
    if gradient.shape != kappa.shape:
        raise ValueError("covector must have the same shape as curvatures")
    return _poisson(kappa, gradient, _sign(sign))


def poisson_bracket(
    curvatures: ArrayLike,
    gradient_f: ArrayLike,
    gradient_g: ArrayLike,
    *,
    sign: int,
) -> float:
    """Evaluate the Poisson bracket from two coordinate gradients."""

    grad_f = _curvatures(gradient_f, name="gradient_f")
    return float(np.dot(grad_f, poisson_operator(curvatures, gradient_g, sign=sign)))


def first_hamiltonian(curvatures: ArrayLike) -> float:
    """Return ``E1 = sum(log(1 + kappa[n]**2 / 4))``."""

    return float(np.sum(np.log(curvature_weights(curvatures))))


def second_hamiltonian(curvatures: ArrayLike, *, sign: int) -> float:
    """Return ``E2 = 1/2 sum(kappa[n] * kappa[n+1])``."""

    kappa = _curvatures(curvatures)
    return float(0.5 * np.dot(kappa, twisted_shift(kappa, 1, sign=sign)))


# ---------------------------------------------------------------------------
# The twisted monodromy and its spectral data
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SpectralCurveDiagnostics:
    """Genus data for the twisted-monodromy spectral curve.

    Polynomial coefficients use descending powers of
    ``lambda = zeta**2``.  ``geometric_genus`` is the genus after removing
    the closed-kaleidocycle square factor when a torsion angle is supplied.
    The hierarchy linearises on the Prym part of the reciprocal involution,
    whose dimension is ``prym_dimension``.
    """

    trace_coefficients: FloatArray
    branch_coefficients: FloatArray
    normalised_branch_coefficients: FloatArray
    singular_factor_residual: float | None
    reciprocal_residual: float
    minimum_root_separation: float
    arithmetic_genus: int
    geometric_genus: int
    quotient_genus: int
    prym_dimension: int


def _normalised_twisted_monodromy_series(
    kappa: FloatArray,
    max_degree: int,
    *,
    sign: int,
    base_index: int = 0,
) -> FloatArray:
    """Return coefficients of the normalised twisted monodromy.

    Factoring ``zeta`` from every Ablowitz--Ladik matrix and putting
    ``q = zeta**-2`` turns the monodromy into a matrix polynomial in
    ``q``.  This helper returns the coefficients of ``J_sigma T / zeta**N``.
    """

    coefficients = np.zeros((max_degree + 1, 2, 2), dtype=float)
    coefficients[0] = np.eye(2)
    n_sites = kappa.size

    for index in range(base_index, base_index + n_sites):
        quotient, remainder = divmod(index, n_sites)
        factor_sign = -1.0 if sign == -1 and quotient % 2 else 1.0
        z_value = factor_sign * kappa[remainder] / 2.0
        scale = 1.0 / np.sqrt(1.0 + z_value**2)
        factor_0 = scale * np.array([[1.0, 0.0], [-z_value, 0.0]], dtype=float)
        factor_1 = scale * np.array([[0.0, z_value], [0.0, 1.0]], dtype=float)

        updated = np.zeros_like(coefficients)
        for degree in range(max_degree + 1):
            updated[degree] = factor_0 @ coefficients[degree]
            if degree:
                updated[degree] += factor_1 @ coefficients[degree - 1]
        coefficients = updated

    twist = np.diag([1.0, float(sign)])
    return np.einsum("ab,mbc->mac", twist, coefficients)


def twisted_trace_polynomial(curvatures: ArrayLike, *, sign: int) -> FloatArray:
    """Return the polynomial ``P(lambda)`` in the spectral curve.

    With ``lambda = zeta**2``, the twisted trace is

    ``Delta_sigma(zeta) = lambda**(-N/2) P(lambda)``.

    The returned array contains the coefficients of ``P`` in descending
    powers.  It has length ``N + 1`` and satisfies the reciprocal relation
    ``P(lambda) = sign * lambda**N * P(1/lambda)``.
    """

    kappa = _curvatures(curvatures)
    monodromy = _normalised_twisted_monodromy_series(
        kappa, kappa.size, sign=_sign(sign)
    )
    return np.trace(monodromy, axis1=1, axis2=2)


def _remove_closing_factor(
    branch: FloatArray, torsion_angle: float
) -> tuple[FloatArray, float, float]:
    """Divide the branch polynomial by ``(lambda**2 - 2 cos(mu) lambda + 1)**4``.

    The branch polynomial is reciprocal of degree ``2 N``: it is
    ``lambda**N G(s)`` with ``s = (lambda + 1/lambda) / 2``, and the factor is
    ``16 lambda**4 (s - cos(mu))**4``.  The quotient is found by least squares
    in the Chebyshev coefficients of ``G``, which are the coefficients of the
    polynomial itself; long division in powers of ``lambda`` loses the factor
    to rounding error from about ``N = 15``.

    Returns the quotient, in descending powers of ``lambda``, the remainder
    relative to the polynomial, and the part of it that rounding error in
    the division explains.
    """

    n_sites = (branch.size - 1) // 2
    symmetric = 0.5 * (branch + branch[::-1])
    target = np.concatenate([[symmetric[n_sites]], 2.0 * symmetric[n_sites + 1 :]])
    factor = 16.0 * chebyshev.chebpow([-np.cos(torsion_angle), 1.0], 4)
    multiply = np.zeros((n_sites + 1, n_sites - 3))
    for degree in range(n_sites - 3):
        column = chebyshev.chebmul(np.eye(degree + 1)[degree], factor)
        multiply[: column.size, degree] = column
    quotient = np.linalg.lstsq(multiply, target, rcond=None)[0]
    size = max(np.linalg.norm(target), np.finfo(float).tiny)
    remainder = np.linalg.norm(multiply @ quotient - target) / size
    rounding = np.linalg.norm(multiply, 2) * np.linalg.norm(quotient) / size
    half = 0.5 * quotient[:0:-1]
    return (
        np.concatenate([half, quotient[:1], half[::-1]]),
        float(remainder),
        float(8.0 * np.finfo(float).eps * rounding),
    )


def spectral_curve_diagnostics(
    curvatures: ArrayLike,
    *,
    sign: int,
    torsion_angle: float | None = None,
    factor_tolerance: float = 1e-8,
) -> SpectralCurveDiagnostics:
    """Construct the spectral curve and compute its genus diagnostics.

    The hyperelliptic model is

    ``y**2 = F(lambda) = P(lambda)**2 - 4*sign*lambda**N``.

    Its generic arithmetic genus is ``N - 1``.  For a closed
    constant-torsion kaleidocycle, supplying ``torsion_angle`` removes the
    square factor

    ``(lambda**2 - 2*cos(mu)*lambda + 1)**4``.

    ``singular_factor_residual`` is the remainder of that division relative
    to ``F``; it is of the size of the closure error, and the factor counts
    as present when it is below ``factor_tolerance`` or explained by rounding
    error.  ``reciprocal_residual`` is the relative asymmetry of the
    coefficients of ``F``.  ``minimum_root_separation`` reports the numerical
    square-free check for the remaining polynomial.  The reciprocal
    involution on its normalisation has quotient genus ``quotient_genus``;
    the positive mKdV hierarchy moves on the associated Prym variety of
    dimension ``prym_dimension``.
    """

    kappa = _curvatures(curvatures)
    boundary_sign = _sign(sign)
    tolerance = float(factor_tolerance)
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("factor_tolerance must be a positive finite number")

    n_sites = kappa.size
    trace = twisted_trace_polynomial(kappa, sign=boundary_sign)
    branch = np.polymul(trace, trace)
    branch[n_sites] -= 4.0 * boundary_sign
    normalised = branch.copy()
    factor_residual: float | None = None

    if torsion_angle is not None:
        mu = _torsion_angle(torsion_angle)
        normalised, factor_residual, rounding = _remove_closing_factor(branch, mu)
        if factor_residual > tolerance + rounding:
            raise ValueError(
                "the closed-kaleidocycle spectral factor is not present: "
                f"relative remainder {factor_residual:.3e}"
            )

    degree = normalised.size - 1
    if degree < 4 or degree % 2:
        raise ValueError("the normalised branch polynomial must have even degree >= 4")
    half_degree = degree // 2
    geometric_genus = half_degree - 1
    quotient_genus = (half_degree - 1) // 2

    reciprocal_residual = float(
        np.linalg.norm(branch - branch[::-1])
        / max(np.linalg.norm(branch), np.finfo(float).tiny)
    )
    roots = np.roots(normalised)
    pairwise_distances = np.abs(roots[:, None] - roots[None, :])
    np.fill_diagonal(pairwise_distances, np.inf)

    return SpectralCurveDiagnostics(
        trace_coefficients=trace,
        branch_coefficients=branch,
        normalised_branch_coefficients=normalised,
        singular_factor_residual=factor_residual,
        reciprocal_residual=reciprocal_residual,
        minimum_root_separation=float(np.min(pairwise_distances)),
        arithmetic_genus=n_sites - 1,
        geometric_genus=geometric_genus,
        quotient_genus=quotient_genus,
        prym_dimension=geometric_genus - quotient_genus,
    )


def _floquet_multiplier_series(
    trace: FloatArray, n_sites: int, *, sign: int
) -> FloatArray:
    """Solve ``rho**2 - trace*rho + sign*q**N = 0`` as a series."""

    multiplier = np.zeros_like(trace)
    multiplier[0] = trace[0]
    for degree in range(1, trace.size):
        remainder = sum(
            (multiplier[index] - trace[index]) * multiplier[degree - index]
            for index in range(1, degree)
        )
        if degree == n_sites:
            remainder += sign
        multiplier[degree] = trace[degree] - remainder / multiplier[0]
    return multiplier


def _scalar_series_inverse(series: FloatArray) -> FloatArray:
    inverse = np.zeros_like(series)
    inverse[0] = 1.0 / series[0]
    for degree in range(1, series.size):
        inverse[degree] = (
            -sum(
                series[index] * inverse[degree - index]
                for index in range(1, degree + 1)
            )
            / series[0]
        )
    return inverse


def _spectral_integrals_and_gradients(
    kappa: FloatArray, count: int, sign: int
) -> tuple[FloatArray, FloatArray]:
    """Expand the logarithmic Floquet multiplier and its exact gradient."""

    max_degree = count - 1
    n_sites = kappa.size
    z_values = kappa / 2.0

    coefficients = np.zeros((count, 2, 2), dtype=float)
    coefficient_gradients = np.zeros((count, 2, 2, n_sites), dtype=float)
    coefficients[0] = np.eye(2)

    for site, z_value in enumerate(z_values):
        weight = 1.0 + z_value**2
        scale = weight**-0.5
        scale_gradient = -kappa[site] / (4.0 * weight**1.5)
        factor_0_base = np.array([[1.0, 0.0], [-z_value, 0.0]], dtype=float)
        factor_1_base = np.array([[0.0, z_value], [0.0, 1.0]], dtype=float)
        factor_0 = scale * factor_0_base
        factor_1 = scale * factor_1_base
        factor_0_gradient = scale_gradient * factor_0_base + scale * np.array(
            [[0.0, 0.0], [-0.5, 0.0]], dtype=float
        )
        factor_1_gradient = scale_gradient * factor_1_base + scale * np.array(
            [[0.0, 0.5], [0.0, 0.0]], dtype=float
        )

        updated = np.zeros_like(coefficients)
        updated_gradients = np.zeros_like(coefficient_gradients)
        for degree in range(max_degree + 1):
            updated[degree] = factor_0 @ coefficients[degree]
            updated_gradients[degree] = np.einsum(
                "ab,bcn->acn", factor_0, coefficient_gradients[degree]
            )
            updated_gradients[degree, :, :, site] += (
                factor_0_gradient @ coefficients[degree]
            )
            if degree:
                updated[degree] += factor_1 @ coefficients[degree - 1]
                updated_gradients[degree] += np.einsum(
                    "ab,bcn->acn",
                    factor_1,
                    coefficient_gradients[degree - 1],
                )
                updated_gradients[degree, :, :, site] += (
                    factor_1_gradient @ coefficients[degree - 1]
                )
        coefficients = updated
        coefficient_gradients = updated_gradients

    trace = coefficients[:, 0, 0] + sign * coefficients[:, 1, 1]
    trace_gradient = (
        coefficient_gradients[:, 0, 0, :] + sign * coefficient_gradients[:, 1, 1, :]
    )

    multiplier = np.zeros(count, dtype=float)
    multiplier_gradient = np.zeros((count, n_sites), dtype=float)
    multiplier[0] = trace[0]
    multiplier_gradient[0] = trace_gradient[0]
    for degree in range(1, count):
        remainder = 0.0
        remainder_gradient = np.zeros(n_sites, dtype=float)
        for index in range(1, degree):
            left = multiplier[index] - trace[index]
            left_gradient = multiplier_gradient[index] - trace_gradient[index]
            right = multiplier[degree - index]
            right_gradient = multiplier_gradient[degree - index]
            remainder += left * right
            remainder_gradient += left_gradient * right + left * right_gradient
        if degree == n_sites:
            remainder += sign
        multiplier[degree] = trace[degree] - remainder / multiplier[0]
        multiplier_gradient[degree] = (
            trace_gradient[degree]
            - remainder_gradient / multiplier[0]
            + remainder * multiplier_gradient[0] / multiplier[0] ** 2
        )

    logarithm = np.zeros(count, dtype=float)
    logarithm_gradient = np.zeros((count, n_sites), dtype=float)
    logarithm[0] = np.log(multiplier[0])
    logarithm_gradient[0] = multiplier_gradient[0] / multiplier[0]
    for degree in range(1, count):
        numerator = degree * multiplier[degree]
        numerator_gradient = degree * multiplier_gradient[degree]
        for index in range(1, degree):
            numerator -= index * logarithm[index] * multiplier[degree - index]
            numerator_gradient -= index * (
                logarithm_gradient[index] * multiplier[degree - index]
                + logarithm[index] * multiplier_gradient[degree - index]
            )
        denominator = degree * multiplier[0]
        denominator_gradient = degree * multiplier_gradient[0]
        logarithm[degree] = numerator / denominator
        logarithm_gradient[degree] = (
            numerator_gradient * denominator - numerator * denominator_gradient
        ) / denominator**2

    return -2.0 * logarithm, -2.0 * logarithm_gradient


def spectral_integrals(curvatures: ArrayLike, count: int, *, sign: int) -> FloatArray:
    """Return ``I_1, ..., I_count`` from the twisted Floquet expansion.

    The expansion is the one in equation (5.12) of the manuscript,
    ``-2 log(rho_sigma(zeta) / zeta**N)`` at ``zeta = infinity``.
    """

    values, _ = _spectral_integrals_and_gradients(
        _curvatures(curvatures), _positive_integer(count, name="count"), _sign(sign)
    )
    return values


def spectral_integral_gradients(
    curvatures: ArrayLike, count: int, *, sign: int
) -> FloatArray:
    """Return coordinate gradients of the first ``count`` spectral integrals."""

    _, gradients = _spectral_integrals_and_gradients(
        _curvatures(curvatures), _positive_integer(count, name="count"), _sign(sign)
    )
    return gradients


def _hamiltonian_weights(count: int) -> FloatArray:
    """Rows ``r`` express ``E_(r+1)`` through ``I_1, ..., I_count``."""

    weights = np.zeros((count, count), dtype=float)
    for order in range(1, count + 1):
        power = order - 1
        for index in range((power - 1) // 2 + 1 if power else 0):
            weights[order - 1, power - 2 * index] += comb(power, index)
        if power % 2 == 0:
            weights[order - 1, 0] += comb(power, power // 2)
    return weights


def hierarchy_hamiltonians(
    curvatures: ArrayLike, count: int, *, sign: int
) -> FloatArray:
    """Return the Hamiltonians ``E_1, ..., E_count`` of ``X^(1), ..., X^(count)``."""

    n_hamiltonians = _positive_integer(count, name="count")
    integrals = spectral_integrals(curvatures, n_hamiltonians, sign=sign)
    return _hamiltonian_weights(n_hamiltonians) @ integrals


def hierarchy_hamiltonian_gradients(
    curvatures: ArrayLike, count: int, *, sign: int
) -> FloatArray:
    """Return gradients of ``E_1, ..., E_count`` in curvature coordinates."""

    n_hamiltonians = _positive_integer(count, name="count")
    gradients = spectral_integral_gradients(curvatures, n_hamiltonians, sign=sign)
    return _hamiltonian_weights(n_hamiltonians) @ gradients


def _spectral_primitive_coefficients(
    kappa: FloatArray, count: int, sign: int
) -> FloatArray:
    """Return the zero-normalised projector primitives ``Q_0, ...``."""

    max_degree = count + 1
    base_monodromy = _normalised_twisted_monodromy_series(kappa, max_degree, sign=sign)
    trace = np.trace(base_monodromy, axis1=1, axis2=2)
    multiplier = _floquet_multiplier_series(trace, kappa.size, sign=sign)
    inverse_multiplier = _scalar_series_inverse(multiplier)
    small_multiplier = np.zeros_like(multiplier)
    for degree in range(kappa.size, max_degree + 1):
        small_multiplier[degree] = sign * inverse_multiplier[degree - kappa.size]
    inverse_gap = _scalar_series_inverse(multiplier - small_multiplier)

    primitives = np.zeros((count, kappa.size), dtype=float)
    identity = np.eye(2)
    for base_index in range(kappa.size):
        numerator = _normalised_twisted_monodromy_series(
            kappa, max_degree, sign=sign, base_index=base_index
        )
        numerator -= small_multiplier[:, None, None] * identity
        projector_11 = np.array(
            [
                sum(
                    numerator[index, 0, 0] * inverse_gap[degree - index]
                    for index in range(degree + 1)
                )
                for degree in range(max_degree + 1)
            ]
        )
        for degree in range(count):
            lower = projector_11[degree - 1] if degree >= 2 else 0.0
            primitives[degree, base_index] = 2.0 * (projector_11[degree + 1] - lower)
    return primitives


# ---------------------------------------------------------------------------
# The hierarchy fields X^(j)
# ---------------------------------------------------------------------------


def _positive_fields(kappa: FloatArray, count: int, sign: int) -> FloatArray:
    """Rows ``X^(1), ..., X^(count)`` of the positive hierarchy.

    The first two fields use their local formulas; the others are
    ``P grad E_j`` with the logarithmic twisted-monodromy Hamiltonians, which
    is equivalent to the zero-normalised recursion operator of the paper.
    All gradients come from one expansion.
    """

    weights = 1.0 + kappa**2 / 4.0
    fields = np.empty((count, kappa.size), dtype=float)
    fields[0] = (
        0.5
        * weights
        * (twisted_shift(kappa, 1, sign=sign) - twisted_shift(kappa, -1, sign=sign))
    )
    if count >= 2:
        forward = twisted_shift(weights, 1, sign=1) * (
            kappa + twisted_shift(kappa, 2, sign=sign)
        )
        backward = twisted_shift(weights, -1, sign=1) * (
            twisted_shift(kappa, -2, sign=sign) + kappa
        )
        fields[1] = 0.5 * weights * (forward - backward)
    if count >= 3:
        _, gradients = _spectral_integrals_and_gradients(kappa, count, sign)
        hamiltonian_gradients = _hamiltonian_weights(count)[2:] @ gradients
        fields[2:] = _poisson(kappa, hamiltonian_gradients.T, sign).T
    return fields


def _potential(kappa: FloatArray) -> FloatArray:
    # sum(phi[1], ..., phi[N]) with phi[N] = -phi[0]
    phi = curvature_angles(kappa)
    u0 = 0.5 * (np.sum(phi[1:]) - phi[0])
    return np.r_[u0, u0 - np.cumsum(phi[1:])]


def sine_gordon_potential(curvatures: ArrayLike, *, sign: int) -> FloatArray:
    """Return the unique anti-periodic potential ``u``; requires ``sign=-1``.

    The output contains one period ``u[0], ..., u[N-1]`` and satisfies
    ``phi[n] = u[n-1] - u[n]`` under anti-periodic indexing.
    """

    if _sign(sign) != -1:
        raise ValueError("the sine-Gordon potential requires sign=-1")
    return _potential(_curvatures(curvatures))


def _negative_flow_scale(mu: float) -> float:
    """Evaluate ``1 - cos(mu)`` without cancellation at small torsion."""

    return 2.0 * np.sin(mu / 2.0) ** 2


def _anti_difference_primitive(values: FloatArray) -> FloatArray:
    """Solve ``f[n+1] - f[n] = values[n]`` with ``f[N] = -f[0]``."""

    return np.r_[0.0, np.cumsum(values[:-1])] - 0.5 * np.sum(values)


def _negative_axis_series(
    kappa: FloatArray, count: int
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Taylor coefficients of the normalised source axis in ``e = 2(1 - cos eta)``.

    Write ``a_x + i a_y = exp(i u) (d + i h)`` and ``a_z = sqrt(e) b``.  At
    ``e = 0`` the known axis has ``d = 1``, ``h = 0``.  Transport fixes the
    anti-periodic ``h`` and ``b`` by taking a difference primitive.  The
    positive square root in ``d**2 = 1 - h**2 - e b**2`` fixes the remaining
    periodic component.  The last returned series is
    ``sin(eta) a_z = e sqrt(1 - e/4) b``.
    """

    u = _potential(kappa)
    cosine, sine = np.cos(u), np.sin(u)
    shape = (count, kappa.size)
    d, h, b = (np.zeros(shape) for _ in range(3))
    x, y, vertical = (np.zeros(shape) for _ in range(3))
    root = np.ones(count)  # coefficients of sqrt(1 - e/4)
    d[0] = 1.0
    for r in range(count):
        if r:
            root[r] = root[r - 1] * (r - 1.5) / (4 * r)
            vertical[r] = root[:r] @ b[r - 1 :: -1]
            h[r] = _anti_difference_primitive(cosine * (vertical[r] - y[r - 1] / 2))
            d[r] = -0.5 * (
                np.sum(d[1:r] * d[1:r][::-1] + h[1:r] * h[1:r][::-1], axis=0)
                + np.sum(b[:r] * b[:r][::-1], axis=0)
            )
        x[r] = cosine * d[r] - sine * h[r]
        y[r] = sine * d[r] + cosine * h[r]
        if r + 1 < count:
            # (shift - I) b = -sqrt(1 - e/4) a_y - e b / 2.
            rhs = -(root[: r + 1] @ y[r::-1])
            if r:
                rhs -= b[r - 1] / 2
            b[r] = _anti_difference_primitive(rhs)
    return x, y, vertical


def _negative_field(kappa: FloatArray, order: int, mu: float) -> FloatArray:
    """``X^(-order)``; for ``order = 1`` the sine--Gordon field."""

    _, y, vertical = _negative_axis_series(kappa, order)
    previous = y[-2] if order > 1 else 0.0
    transported = y[-1] + vertical[-1] - previous / 2
    return (
        -_negative_flow_scale(mu)
        * (1.0 + kappa**2 / 4.0)
        * (y[-1] + twisted_shift(transported, -1, sign=-1))
    )


def hierarchy_field(
    curvatures: ArrayLike,
    flow: int,
    *,
    sign: int,
    torsion_angle: float | None = None,
) -> FloatArray:
    """The curvature velocity ``X^(j)`` of the flow ``j = flow``.

    For ``j >= 1`` this is the ``j``-th positive mKdV field; ``X^(1)`` is
    ``D[n] (kappa[n+1] - kappa[n-1]) / 2``.  For ``j <= -1`` it is the
    ``|j|``-th negative field, ``X^(j) = P grad H_j``, which exists for
    ``sign=-1`` and depends on the torsion angle; ``X^(-1)`` is the
    semi-discrete sine--Gordon field
    ``-(1 - cos(mu)) D[n] (sin u[n] + sin u[n-1])``.  The torsion angle is
    ignored by the positive fields.
    """

    kappa = _curvatures(curvatures)
    j = _flow(flow, sign)
    if j > 0:
        return _positive_fields(kappa, j, _sign(sign))[-1]
    if torsion_angle is None:
        raise ValueError("the negative flows X^(j), j <= -1, need the torsion angle")
    return _negative_field(kappa, -j, _torsion_angle(torsion_angle))


def hierarchy_orbit_jacobian(
    curvatures: ArrayLike,
    count: int | None = None,
    *,
    sign: int,
) -> FloatArray:
    """Return the Jacobian of the hierarchy multi-time orbit map.

    Column ``j - 1`` is ``X^(j)(kappa)``.  Equivalently, this is the
    derivative at the origin of the map obtained by composing the hierarchy
    flows with times ``t_1, ..., t_count``.

    By default ``count=N``.  This reaches the Cayley--Hamilton upper bound
    for the Krylov span of a recursion operator on the ``N``-dimensional
    finite curvature space, so no later hierarchy field can increase the
    pointwise span.
    """

    kappa = _curvatures(curvatures)
    n_fields = kappa.size if count is None else _positive_integer(count, name="count")
    return _positive_fields(kappa, n_fields, _sign(sign)).T


def negative_hierarchy_hamiltonians(
    curvatures: ArrayLike, count: int, torsion_angle: float, *, sign: int
) -> FloatArray:
    """Return ``H_-1, ..., H_-count``, the Hamiltonians of ``X^(-1), ...``.

    They exist for ``sign=-1``; ``H_-1`` is the sine--Gordon Hamiltonian
    ``(1 - cos(mu)) sum(cos u[n])``.
    """

    if _sign(sign) != -1:
        raise ValueError("the negative Hamiltonians require sign=-1")
    kappa = _curvatures(curvatures)
    mu = _torsion_angle(torsion_angle)
    x, _, _ = _negative_axis_series(kappa, _positive_integer(count, name="count"))
    # Differentiating sin(eta) H gives alpha sum(a_x) in the source angle.
    result = _negative_flow_scale(mu) * np.sum(x, axis=1)
    for r in range(1, len(result)):
        result[r] = (result[r] + r * result[r - 1] / 2) / (2 * r + 1)
    return result


# ---------------------------------------------------------------------------
# The recursion operator, Lax vectors and the lifted flows
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LiftCoefficients:
    """Moving-frame coefficients ``(v[n], w[n])`` of a lifted flow."""

    vertex: FloatArray
    angular: FloatArray


def _scalar_data(
    curvatures: ArrayLike,
    characteristic: ArrayLike,
    primitive: ArrayLike,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    kappa = _curvatures(curvatures)
    f = _curvatures(characteristic, name="characteristic")
    h = _curvatures(primitive, name="primitive")
    if f.shape != kappa.shape or h.shape != kappa.shape:
        raise ValueError("characteristic and primitive must match curvatures")
    return kappa, f, h


def recursion_operator(
    curvatures: ArrayLike,
    characteristic: ArrayLike,
    primitive: ArrayLike,
    *,
    sign: int,
) -> FloatArray:
    """Apply the recursion operator with a fixed primitive.

    With ``z = kappa / 2`` and ``D = 1 + z**2``, the result is

        D[n] (f[n+1] + f[n-1] + z[n+1] h[n+1] - z[n-1] h[n]),

    where ``f`` is ``characteristic`` and ``h`` is ``primitive``.  The
    sequence ``h`` is periodic and is a primitive of ``f``:
    ``h[n+1] - h[n] = 2 z[n] f[n] / D[n]``.
    """

    kappa, f, h = _scalar_data(curvatures, characteristic, primitive)
    boundary_sign = _sign(sign)
    z = kappa / 2.0
    return (1.0 + z**2) * (
        twisted_shift(f, 1, sign=boundary_sign)
        + twisted_shift(f, -1, sign=boundary_sign)
        + twisted_shift(z, 1, sign=boundary_sign) * twisted_shift(h, 1, sign=1)
        - twisted_shift(z, -1, sign=boundary_sign) * h
    )


def _scalar_lax(
    kappa: FloatArray, angle: float, f: FloatArray, h: FloatArray, sign: int
) -> FloatArray:
    z = kappa / 2.0
    cosine, sine = np.cos(angle), np.sin(angle)
    next_h = twisted_shift(h, 1, sign=1)
    return np.column_stack(
        (
            sine * next_h,
            sine * (f - z * next_h),
            twisted_shift(f, 1, sign=sign)
            - cosine * f
            + (twisted_shift(z, 1, sign=sign) + cosine * z) * next_h,
        )
    )


def scalar_lax_vector(
    curvatures: ArrayLike,
    spectral_angle: float,
    characteristic: ArrayLike,
    primitive: ArrayLike,
    *,
    sign: int,
) -> FloatArray:
    """Lax vectors ``W[n]`` built from a characteristic and a primitive.

    For ``f = characteristic``, its periodic primitive ``h = primitive``,
    ``z = kappa / 2`` and the spectral angle ``nu``, row ``n`` is

        (sin(nu) h[n+1],
         sin(nu) (f[n] - z[n] h[n+1]),
         f[n+1] - cos(nu) f[n] + (z[n+1] + cos(nu) z[n]) h[n+1]).

    These vectors satisfy

        W[n+1] - L[n+1](nu)^T W[n] = g[n+1] / D[n+1] e3,

    with ``g = recursion_operator(kappa, f, h) - 2 cos(nu) f``.  Thus ``W``
    is the angular lift of the curvature evolution ``g``.
    """

    kappa, f, h = _scalar_data(curvatures, characteristic, primitive)
    return _scalar_lax(kappa, float(spectral_angle), f, h, _sign(sign))


def _hierarchy_scalar_data(
    kappa: FloatArray, order: int, mu: float, sign: int
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """The data ``f, h`` of the ``order``-th lift and their ``mu``-derivatives."""

    x = 2.0 * np.cos(mu)
    x_derivative = -2.0 * np.sin(mu)
    lead = order - 1
    fields = np.zeros((lead, kappa.size), dtype=float)
    primitives = np.zeros((lead, kappa.size), dtype=float)
    if lead:
        coefficients = _spectral_primitive_coefficients(kappa, lead, sign)
        fields = _positive_fields(kappa, lead, sign)
        primitives = _hamiltonian_weights(lead) @ coefficients
    exponents = lead - np.arange(1, order)
    weights = x**exponents
    slopes = exponents * x ** np.maximum(exponents - 1, 0) * x_derivative
    f = weights @ fields
    h = x**lead + weights @ primitives
    f_derivative = slopes @ fields
    h_derivative = lead * x ** max(lead - 1, 0) * x_derivative + slopes @ primitives
    return f, h, f_derivative, h_derivative


def hierarchy_scalar_data(
    curvatures: ArrayLike, flow: int, torsion_angle: float, *, sign: int
) -> tuple[FloatArray, FloatArray]:
    """Scalar data ``(f, h)`` of the lift of the positive flow ``X^(j)``.

    With ``x = 2 cos(mu)``, the fields ``X^(r)`` of the hierarchy and their
    zero-normalised primitives ``g^(r)``,

        f = sum_{r < j} x^(j-1-r) X^(r),
        h = x^(j-1) + sum_{r < j} x^(j-1-r) g^(r).

    Then ``h`` is a primitive of ``f``,
    ``recursion_operator(kappa, f, h) = x f + X^(j)``, and
    ``scalar_lax_vector(kappa, mu, f, h)`` is the angular lift of the flow.
    """

    f, h, _, _ = _hierarchy_scalar_data(
        _curvatures(curvatures),
        _positive_integer(flow, name="flow"),
        _torsion_angle(torsion_angle),
        _sign(sign),
    )
    return f, h


def _positive_lift(
    kappa: FloatArray, mu: float, order: int, sign: int
) -> LiftCoefficients:
    """Lift of ``X^(order)`` from its scalar data.

    The angular coefficients are the Lax vectors of ``(f, h)`` at the
    torsion angle, and the vertex coefficients are their derivatives in
    that angle.
    """

    f, h, f_derivative, h_derivative = _hierarchy_scalar_data(kappa, order, mu, sign)
    angular = _scalar_lax(kappa, mu, f, h, sign)
    next_h = twisted_shift(h, 1, sign=1)
    planar = f - kappa / 2.0 * next_h
    vertex = _scalar_lax(kappa, mu, f_derivative, h_derivative, sign)
    vertex += np.column_stack(
        (np.cos(mu) * next_h, np.cos(mu) * planar, np.sin(mu) * planar)
    )
    return LiftCoefficients(vertex=vertex, angular=angular)


def _negative_lift(kappa: FloatArray, mu: float, order: int) -> LiftCoefficients:
    """Lift of ``X^(-order)``, by the rational time matrix of the paper."""

    x, y, vertical = _negative_axis_series(kappa, order)
    alpha = _negative_flow_scale(mu)
    degrees = np.arange(len(x))
    # Coefficients of alpha / (cos(eta) - cos(mu)).  Differentiate the time
    # matrix in its spectral angle with the physical alpha held fixed.
    kernel = (1 / (2 * alpha)) ** degrees
    derivative = (1 + (1 + np.cos(mu)) * degrees) * kernel
    angular = np.column_stack(
        (
            -np.sin(mu) * (kernel @ x[::-1]),
            -np.sin(mu) * (kernel @ y[::-1]),
            -alpha * y[-1] - kernel @ vertical[::-1],
        )
    )
    vertex = np.column_stack(
        (
            derivative @ x[::-1],
            derivative @ y[::-1],
            (np.sin(mu) / alpha) * (((degrees + 1) * kernel) @ vertical[::-1]),
        )
    )
    return LiftCoefficients(vertex=vertex, angular=angular)


def lift_coefficients(
    curvatures: ArrayLike,
    torsion_angle: float,
    *,
    flow: int,
    sign: int,
) -> LiftCoefficients:
    """The vertex and angular velocities of ``X^(j)`` in moving-frame coordinates.

    They satisfy ``w[n+1] = L[n+1]^T w[n] + X^(j)[n+1] / D[n+1] e3`` and
    ``L[n+1] v[n+1] - v[n] = w[n] x e1``, so the lifted motion keeps the
    frame monodromy and the closure of the centre line.  For ``j = -1`` the
    lift is the sine--Gordon one,
    ``v[n] = (cos u[n], sin u[n], 0)``.
    """

    kappa = _curvatures(curvatures)
    j = _flow(flow, sign)
    mu = _torsion_angle(torsion_angle)
    if j > 0:
        return _positive_lift(kappa, mu, j, _sign(sign))
    return _negative_lift(kappa, mu, -j)


def lifted_velocities(
    configuration: FramedPolygon, *, flow: int
) -> tuple[FloatArray, FloatArray]:
    """Return world-coordinate vertex and binormal velocities of ``X^(j)``.

    Both arrays include a terminal value consistent with the frame monodromy.
    """

    coefficients = lift_coefficients(
        configuration.curvatures,
        configuration.torsion_angle,
        flow=flow,
        sign=configuration.sign,
    )
    frames = configuration.frames[:-1]
    vertex_velocity = np.einsum("nij,nj->ni", frames, coefficients.vertex)
    tangent = frames[:, :, 0]
    normal = frames[:, :, 1]
    angular = coefficients.angular
    binormal_velocity = angular[:, 1, None] * tangent - angular[:, 0, None] * normal
    return (
        np.vstack((vertex_velocity, vertex_velocity[0])),
        np.vstack((binormal_velocity, configuration.sign * binormal_velocity[0])),
    )


# ---------------------------------------------------------------------------
# Integration of the flows
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IntegrableEvolution:
    """Numerical solution of the curvature flow ``X^(flow)``."""

    times: FloatArray
    curvatures: FloatArray
    flow: int
    torsion_angle: float
    sign: int
    initial_frame: FloatArray

    @property
    def first_hamiltonian(self) -> FloatArray:
        """Values of the conserved first Hamiltonian."""

        return np.array([first_hamiltonian(row) for row in self.curvatures])

    @property
    def second_hamiltonian(self) -> FloatArray:
        """Values of the conserved second Hamiltonian."""

        return np.array(
            [second_hamiltonian(row, sign=self.sign) for row in self.curvatures]
        )

    def spectral_integrals(self, count: int) -> FloatArray:
        """Return histories of ``I_1, ..., I_count`` by sampled time."""

        return np.array(
            [spectral_integrals(row, count, sign=self.sign) for row in self.curvatures]
        )

    def hierarchy_hamiltonians(self, count: int) -> FloatArray:
        """Return histories of ``E_1, ..., E_count`` by sampled time."""

        return np.array(
            [
                hierarchy_hamiltonians(row, count, sign=self.sign)
                for row in self.curvatures
            ]
        )

    def configuration(self, index: int) -> FramedPolygon:
        """Reconstruct one sampled configuration."""

        return reconstruct_framed_polygon(
            self.curvatures[index],
            self.torsion_angle,
            sign=self.sign,
            initial_frame=self.initial_frame,
        )

    def configurations(self) -> list[FramedPolygon]:
        """Reconstruct all sampled configurations."""

        return [self.configuration(index) for index in range(self.times.size)]


def integrate_curvature_flow(
    curvatures: ArrayLike,
    torsion_angle: float,
    times: ArrayLike,
    *,
    flow: int,
    sign: int,
    initial_frame: ArrayLike | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> IntegrableEvolution:
    """Integrate the flow ``X^(j)``, ``j = flow``, and sample it at ``times``.

    ``curvatures`` is the state at ``times[0]``.  The times are strictly
    increasing, or strictly decreasing to follow the flow backwards.
    """

    kappa_0 = _curvatures(curvatures)
    sample_times = np.asarray(times, dtype=float)
    if sample_times.ndim != 1 or sample_times.size < 2:
        raise ValueError("times must be a one-dimensional array of length >= 2")
    if not np.all(np.isfinite(sample_times)):
        raise ValueError("times must contain only finite values")
    steps = np.diff(sample_times)
    if not (np.all(steps > 0.0) or np.all(steps < 0.0)):
        raise ValueError("times must be strictly increasing or strictly decreasing")
    boundary_sign = _sign(sign)
    j = _flow(flow, boundary_sign)
    mu = _torsion_angle(torsion_angle)
    frame_0 = _frame(initial_frame)

    solution = solve_ivp(
        lambda _time, kappa: hierarchy_field(
            kappa, j, sign=boundary_sign, torsion_angle=mu
        ),
        (float(sample_times[0]), float(sample_times[-1])),
        kappa_0,
        t_eval=sample_times,
        method="DOP853",
        rtol=rtol,
        atol=atol,
    )
    if not solution.success:
        raise RuntimeError(f"curvature integration failed: {solution.message}")
    return IntegrableEvolution(
        times=np.asarray(solution.t, dtype=float),
        curvatures=np.asarray(solution.y.T, dtype=float),
        flow=j,
        torsion_angle=mu,
        sign=boundary_sign,
        initial_frame=frame_0.copy(),
    )
