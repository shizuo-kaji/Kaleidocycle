"""Tests for the stationary Lax vector, the axis and the proportional flows."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.polynomial import legendre
from scipy.optimize import brentq

from kaleidocycle.elliptic import (
    closed_elliptic_family,
    closing_moduli,
    critical_circles,
    elliptic_family,
    fixed_torsion_jacobian,
    principal_family,
    project_to_design_space,
)
from kaleidocycle.holonomy import (
    closing_defect_field,
    closing_order,
    twisted_holonomy,
    vector_area,
)
from kaleidocycle.integrable import (
    curvature_angles,
    framed_polygon_from_binormals,
    mkdv_hierarchy_field,
    negative_hierarchy_field,
    negative_hierarchy_hamiltonians,
    qrt_invariant,
    reconstruct_framed_polygon,
    rotation_1,
    rotation_3,
    second_hamiltonian,
    sine_gordon_field,
    sine_gordon_potential,
    twisted_shift,
    twisted_trace_polynomial,
)
from kaleidocycle.line_complex import (
    critical_wrench,
    height_vector,
    hinge_line_complex,
)
from kaleidocycle.stationary import (
    axial_advance,
    axial_angles,
    axial_projection,
    closing_defect_proportionality,
    flow_proportionality,
    sine_gordon_proportionality,
    stationary_axis,
    stationary_invariant,
    stationary_lax_vector,
)

# Solutions of the recurrence that need not close: (N, m, k).  The list has
# both signs, a winding above N/2 and the resonant case m = N/2.
SOLUTIONS = [
    (7, 3, 0.6),
    (9, 4, 0.8),
    (10, 3, 0.3),
    (11, 5, 0.9),
    (8, 4, 0.5),
    (11, 7, 0.55),
]


def _solution(n_hinges: int, winding: int, modulus: float, phase: float = 0.37):
    family = elliptic_family(n_hinges, winding, modulus)
    return family, family.curvatures(phase)


def _transport_residual(kappa, lax, angle: float, sign: int) -> float:
    """Largest entry of ``a[n+1] - L[n+1](angle)^T a[n]`` over one period."""

    angles = curvature_angles(twisted_shift(kappa, 1, sign=sign))
    following = np.vstack((lax[1:], lax[:1] * np.array([1.0, sign, sign])))
    worst = 0.0
    for index, phi in enumerate(angles):
        step = rotation_1(angle) @ rotation_3(phi)
        worst = max(worst, np.max(np.abs(following[index] - step.T @ lax[index])))
    return worst


@pytest.mark.parametrize("n_hinges,winding,modulus", SOLUTIONS)
def test_lax_vector_is_transported_at_every_angle(
    n_hinges: int, winding: int, modulus: float
) -> None:
    family, kappa = _solution(n_hinges, winding, modulus)
    lam, sign = family.multiplier, family.sign
    invariant = stationary_invariant(kappa, lam, sign=sign)
    np.testing.assert_allclose(
        qrt_invariant(kappa, lam, sign=sign), invariant, atol=1e-12
    )
    first_field = mkdv_hierarchy_field(kappa, 1, sign=sign)
    for angle in (0.0, 0.4, 1.3, np.pi / 2, 2.6, -0.8):
        lax = stationary_lax_vector(kappa, lam, angle, sign=sign)
        assert _transport_residual(kappa, lax, angle, sign) < 1e-12
        np.testing.assert_allclose(
            np.sum(lax * lax, axis=1),
            (lam - 2.0 * np.cos(angle)) ** 2 + 4.0 * (invariant - 1.0),
            atol=1e-12,
        )
        # Its generating flow is minus the first mKdV field.
        np.testing.assert_allclose(
            lax[:, 1] + 0.5 * kappa * lax[:, 0], -first_field, atol=1e-12
        )
        if 0.0 < angle < np.pi:
            holonomy = twisted_holonomy(kappa, angle, sign=sign)
            np.testing.assert_allclose(holonomy @ lax[0], lax[0], atol=1e-11)


def test_transport_characterises_the_recurrence() -> None:
    rng = np.random.default_rng(4)
    kappa = rng.normal(size=9)
    for sign in (1, -1):
        for lam in (0.7, -1.2):
            lax = stationary_lax_vector(kappa, lam, 0.9, sign=sign)
            assert _transport_residual(kappa, lax, 0.9, sign) > 1e-2


@pytest.mark.parametrize("n_hinges,winding,modulus", SOLUTIONS)
def test_positive_flows_are_multiples_of_the_first(
    n_hinges: int, winding: int, modulus: float
) -> None:
    family, kappa = _solution(n_hinges, winding, modulus)
    lam, sign = family.multiplier, family.sign
    invariant = stationary_invariant(kappa, lam, sign=sign)
    beta = flow_proportionality(lam, invariant, 6)
    assert beta[0] == 1.0
    assert beta[1] == pytest.approx(lam)
    assert beta[2] == pytest.approx(lam**2 - 2.0 * (invariant - 1.0))
    first_field = mkdv_hierarchy_field(kappa, 1, sign=sign)
    for order in range(1, 7):
        field = mkdv_hierarchy_field(kappa, order, sign=sign)
        scale = max(1.0, float(np.max(np.abs(field))))
        assert np.max(np.abs(field - beta[order - 1] * first_field)) < 1e-10 * scale


def test_flow_constants_are_legendre_polynomials() -> None:
    lam, invariant = 0.83, 1.37
    width = np.sqrt(lam**2 + 4.0 * (invariant - 1.0))
    beta = flow_proportionality(lam, invariant, 9)
    expected = [
        width**degree * legendre.legval(lam / width, np.eye(9)[degree])
        for degree in range(9)
    ]
    np.testing.assert_allclose(beta, expected, rtol=1e-12)
    # Taylor coefficients of (1 - 2 lam t + w^2 t^2)^(-1/2).
    step = 1e-3
    series = sum(value * step**degree for degree, value in enumerate(beta))
    closed = (1.0 - 2.0 * lam * step + width**2 * step**2) ** -0.5
    assert series == pytest.approx(closed, abs=1e-14)
    # For J = 1 the constants are the powers of the multiplier.
    np.testing.assert_allclose(
        flow_proportionality(lam, 1.0, 6), lam ** np.arange(6), rtol=1e-12
    )
    with pytest.raises(ValueError):
        flow_proportionality(lam, invariant, 0)


@pytest.mark.parametrize(
    "n_hinges,winding,modulus,torsion_angle",
    [(7, 3, 0.6, 1.1), (9, 3, 0.75, 0.7), (11, 5, 0.9, 1.4), (10, 5, 0.6, 1.9)],
)
def test_sine_gordon_field_is_a_multiple_of_the_first(
    n_hinges: int, winding: int, modulus: float, torsion_angle: float
) -> None:
    family, kappa = _solution(n_hinges, winding, modulus)
    lam = family.multiplier
    ratio = sine_gordon_proportionality(kappa, lam, torsion_angle)
    chi = -(1.0 - np.cos(torsion_angle)) / ratio
    invariant = stationary_invariant(kappa, lam, sign=-1)
    assert chi**2 == pytest.approx((1.0 - lam / 2.0) ** 2 + invariant - 1.0)
    potential = sine_gordon_potential(kappa)
    lax = stationary_lax_vector(kappa, lam, 0.0, sign=-1)
    direction = np.column_stack((np.cos(potential), np.sin(potential), 0 * kappa))
    np.testing.assert_allclose(lax, -2.0 * chi * direction, atol=1e-12)
    first_field = mkdv_hierarchy_field(kappa, 1, sign=-1)
    np.testing.assert_allclose(
        sine_gordon_field(kappa, torsion_angle), ratio * first_field, atol=1e-12
    )
    # Every negative flow is a multiple of the first field as well.
    for order in (2, 3):
        field = negative_hierarchy_field(kappa, order, torsion_angle)
        factor = field @ first_field / (first_field @ first_field)
        np.testing.assert_allclose(field, factor * first_field, atol=1e-10)


@pytest.mark.parametrize("n_hinges", [5, 6, 7, 10])
def test_sine_gordon_hamiltonian_is_spectral(n_hinges: int) -> None:
    """``sum cos u[n] = (zeta d/dzeta Delta_-)(1) / 2``."""

    rng = np.random.default_rng(n_hinges)
    kappa = 1.4 * rng.normal(size=n_hinges)
    trace = twisted_trace_polynomial(kappa, sign=-1)
    # Delta(zeta) = zeta^-N P(zeta^2).
    derivative = 2.0 * np.polyval(np.polyder(trace), 1.0) - n_hinges * np.polyval(
        trace, 1.0
    )
    total = float(np.sum(np.cos(sine_gordon_potential(kappa))))
    assert total == pytest.approx(0.5 * derivative, abs=1e-12)
    torsion_angle = 1.1
    hamiltonian = negative_hierarchy_hamiltonians(kappa, 1, torsion_angle)[0]
    assert hamiltonian == pytest.approx(
        (1.0 - np.cos(torsion_angle)) * total, abs=1e-12
    )


@pytest.mark.parametrize("n_hinges,winding,modulus", SOLUTIONS)
def test_closing_defect_flows_are_multiples_of_the_first(
    n_hinges: int, winding: int, modulus: float
) -> None:
    family, kappa = _solution(n_hinges, winding, modulus)
    lam, sign = family.multiplier, family.sign
    first_field = mkdv_hierarchy_field(kappa, 1, sign=sign)
    for eta in (0.5, 1.2, 2.3):
        ratio = closing_defect_proportionality(kappa, lam, eta, sign=sign)
        np.testing.assert_allclose(
            closing_defect_field(kappa, eta, sign=sign),
            ratio * first_field,
            atol=1e-11,
        )


@pytest.mark.parametrize("n_hinges,winding,modulus", SOLUTIONS)
def test_axis_and_moment_of_an_unclosed_chain(
    n_hinges: int, winding: int, modulus: float
) -> None:
    family, kappa = _solution(n_hinges, winding, modulus)
    lam, sign = family.multiplier, family.sign
    invariant = stationary_invariant(kappa, lam, sign=sign)
    for mu in (0.6, 1.7, 2.5):
        chain = reconstruct_framed_polygon(kappa, mu, sign=sign)
        data = stationary_axis(chain, lam)
        assert data.residual < 1e-11
        c, s = np.cos(mu), np.sin(mu)
        xi = lam - 2.0 * c
        np.testing.assert_allclose(chain.binormals[:-1] @ data.axis, kappa, atol=1e-11)
        assert s**2 * (data.axis @ data.axis) == pytest.approx(
            xi**2 + 4.0 * (invariant - 1.0)
        )
        assert data.moment @ data.axis == pytest.approx(2.0 * xi)
        # The point lies on the axis s P x V = W - <W, V> V / |V|^2.
        transverse = data.moment - (data.moment @ data.direction) * data.direction
        np.testing.assert_allclose(
            s * np.cross(data.point, data.axis), transverse, atol=1e-11
        )
        assert abs(data.point @ data.axis) < 1e-11
        # A different multiplier does not give constant vectors.
        assert stationary_axis(chain, lam + 0.3).residual > 1e-3


@pytest.mark.parametrize("n_hinges,winding,modulus", SOLUTIONS)
def test_axial_projection_formulas(n_hinges: int, winding: int, modulus: float) -> None:
    family, kappa = _solution(n_hinges, winding, modulus)
    lam, sign = family.multiplier, family.sign
    invariant = 4.0 * (stationary_invariant(kappa, lam, sign=sign) - 1.0)
    assert invariant > 0.0
    twist = np.diag([1.0, sign, sign])
    extended = np.append(kappa, sign * kappa[0])
    for mu in (0.6, 1.7, 2.5):
        chain = reconstruct_framed_polygon(kappa, mu, sign=sign)
        data = stationary_axis(chain, lam)
        projection = axial_projection(chain, lam)
        c, s = np.cos(mu), np.sin(mu)
        xi = lam - 2.0 * c
        length = np.linalg.norm(data.axis)
        radii = projection.radii
        np.testing.assert_allclose(
            np.sum(radii * radii, axis=1),
            (extended**2 + 4.0 * invariant / length**2) / (s * length) ** 2,
            atol=1e-11,
        )
        areas = np.cross(radii[:-1], radii[1:]) @ data.direction
        np.testing.assert_allclose(
            areas,
            (2.0 * invariant + xi * kappa * extended[1:]) / (s**2 * length**3),
            atol=1e-11,
        )
        assert np.all(projection.angles > 0.0)
        assert np.all(projection.angles < np.pi)
        np.testing.assert_allclose(
            projection.angles, axial_angles(kappa, lam, c, sign=sign), atol=1e-10
        )
        # R = F[N] H_sigma^-1 is the rotation about V through sum(alpha).
        rotation = chain.frames[-1] @ twist
        np.testing.assert_allclose(rotation @ data.axis, data.axis, atol=1e-11)
        np.testing.assert_allclose(rotation @ radii[0], radii[-1], atol=1e-11)
        first = radii[0] / np.linalg.norm(radii[0])
        second = np.cross(data.direction, first)
        angle = np.arctan2(rotation @ first @ second, rotation @ first @ first)
        total = float(np.sum(projection.angles))
        assert np.exp(1j * angle) == pytest.approx(np.exp(1j * total), abs=1e-10)
        assert projection.closing_angle == pytest.approx(-total)


@pytest.mark.parametrize("n_hinges,winding,modulus", [(9, 3, 0.5), (10, 4, 0.5)])
def test_frame_monodromy_alone_advances_along_the_axis(
    n_hinges: int, winding: int, modulus: float
) -> None:
    family, kappa = _solution(n_hinges, winding, modulus, phase=0.3)
    lam, sign = family.multiplier, family.sign

    def excess(cosine: float) -> float:
        angles = axial_angles(kappa, lam, cosine, sign=sign)
        return float(np.sum(angles)) - 4.0 * np.pi

    cosine = brentq(excess, -0.99, 0.99, xtol=1e-15)
    mu = float(np.arccos(cosine))
    chain = reconstruct_framed_polygon(kappa, mu, sign=sign)
    assert np.linalg.norm(chain.monodromy_residual) < 1e-11
    assert closing_order(kappa, mu, sign=sign) == 2
    gap = chain.closure_residual
    assert np.linalg.norm(gap) > 1.0
    data = stationary_axis(chain, lam)
    assert np.linalg.norm(np.cross(gap, data.axis)) < 1e-10
    advance = axial_advance(kappa, lam, mu, sign=sign)
    assert np.sin(mu) * (gap @ data.axis) == pytest.approx(advance, abs=1e-10)
    assert advance == pytest.approx(
        n_hinges * (lam - 2.0 * cosine) - second_hamiltonian(kappa, sign=sign)
    )


@pytest.mark.parametrize(
    "n_hinges,winding,level,expected",
    [
        (48, 3, 1, 0.6340539413337511477),
        (60, 3, 1, 0.6329253415574551148),
        (60, 29, 14, 0.9951528954730950640),
    ],
)
def test_closing_moduli_keep_their_digits(
    n_hinges: int, winding: int, level: int, expected: float
) -> None:
    """Reference roots of ``Theta(k) = -2 pi j`` computed with 50 digits.

    On a long principal ring ``J - 1`` is small, and the closing angle keeps
    its accuracy only when ``4 (J - 1)`` is taken in closed form.
    """

    modulus = closing_moduli(n_hinges, winding)[level - 1]
    assert abs(modulus - expected) < 5e-15
    family = elliptic_family(n_hinges, winding, modulus)
    kappa = family.curvatures(0.2)
    by_subtraction = axial_angles(
        kappa, family.multiplier, family.torsion_cosine, sign=family.sign
    )
    assert np.allclose(family.axial_angles(0.2), by_subtraction, rtol=0.0, atol=1e-9)


def test_critical_rings_have_vector_area_pairing_n() -> None:
    for n_hinges in (6, 7, 10, 11):
        for circle in critical_circles(n_hinges):
            ring = circle.configuration(0.37)
            lam = circle.family.multiplier
            assert (
                abs(
                    axial_advance(
                        ring.curvatures, lam, ring.torsion_angle, sign=circle.sign
                    )
                )
                < 1e-11
            )
            data = stationary_axis(ring, lam)
            assert data.residual < 1e-11
            assert data.axis @ vector_area(ring) == pytest.approx(n_hinges, abs=1e-10)
            # The zero of the closing defect has order exactly four.
            assert (
                closing_order(ring.curvatures, ring.torsion_angle, sign=circle.sign)
                == 4
            )
            # The closed formulas agree with the least-squares height vector
            # and with the self-stress.
            height, residual = height_vector(ring)
            assert residual < 1e-10
            np.testing.assert_allclose(data.axis, height, atol=1e-10)
            moment, force = critical_wrench(ring)
            c, s = np.cos(ring.torsion_angle), np.sin(ring.torsion_angle)
            np.testing.assert_allclose(force, s * data.axis, atol=1e-10)
            np.testing.assert_allclose(moment, data.moment - c * data.axis, atol=1e-9)


def _generic_ring(n_hinges: int, seed: int = 0):
    """A closed anti-oriented ring off the critical locus."""

    rng = np.random.default_rng(seed)
    configuration = principal_family(n_hinges).configuration(0.4)
    binormals = configuration.binormals[:-1]
    cosine = 0.97 * np.cos(configuration.torsion_angle)
    start = binormals + 0.05 * rng.standard_normal(binormals.shape)
    return project_to_design_space(
        np.vstack((start, -start[:1])), sign=-1, torsion_cosine=cosine
    )


@pytest.mark.parametrize("n_hinges", [8, 9, 11])
def test_plucker_rank_gives_the_rank_of_the_constraints(n_hinges: int) -> None:
    """``rank J_c = 2N - 3 + rank(Pluecker matrix)``."""

    family = closed_elliptic_family(n_hinges, 3, 1)
    critical = family.configuration(0.2).binormals
    for binormals, expected in ((critical, 5), (_generic_ring(n_hinges), 6)):
        ring = framed_polygon_from_binormals(binormals, sign=-1)
        plucker_rank = hinge_line_complex(ring).rank
        assert plucker_rank == expected
        singular = np.linalg.svd(
            fixed_torsion_jacobian(binormals, sign=-1), compute_uv=False
        )
        rank = int(np.sum(singular > 1e-9 * singular[0]))
        assert rank == 2 * n_hinges - 3 + plucker_rank
