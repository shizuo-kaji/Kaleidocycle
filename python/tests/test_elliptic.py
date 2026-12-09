"""Tests for the Jacobi elliptic critical families (Theorems B-E of the paper)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ellipe, ellipj, ellipk

from kaleidocycle.constraints import Constraints
from kaleidocycle.elliptic import (
    closing_angle_curve,
    closing_moduli,
    continuum_constants,
    elliptic_family,
    jacobi_zeta,
    principal_family,
    right_angle_family,
    torsion_hessian,
    torsion_limit_modulus,
)
from kaleidocycle.geometry import Kaleidocycle, self_linking
from kaleidocycle.integrable import (
    first_hamiltonian,
    framed_polygon_from_binormals,
    hierarchy_field,
    reconstruct_framed_polygon,
    twisted_shift,
)
from kaleidocycle.stationary import Stationary, quadratic_inertia


def _jacobian_rank(binormals: np.ndarray, constraints: Constraints) -> int:
    jacobian = constraints.jacobian(constraints.pack(binormals))
    singular = np.linalg.svd(jacobian, compute_uv=False)
    return int(np.sum(singular > 1e-9 * singular[0]))


@pytest.mark.parametrize(
    ("family", "torsion_angle", "winding"),
    [
        (principal_family(7), None, 1),
        (right_angle_family(10, 2), None, 2),
        (elliptic_family(8, 3, 0.4), 0.67, None),
    ],
)
def test_axial_formula_matches_frenet_reconstruction(
    family, torsion_angle, winding
) -> None:
    for phase in (-9.1, 0.31, family.quarter_period + 1e-12):
        radius, angle, height = family.axial_coordinates(
            phase, torsion_angle=torsion_angle
        ).T
        assert np.all(radius > 0) and np.all(np.diff(angle) < 0)
        if winding is not None:
            assert angle[-1] - angle[0] == pytest.approx(-2 * np.pi * winding)
            assert height[-1] == pytest.approx(height[0], abs=1e-12)
        else:
            assert abs(height[-1] - height[0]) > 1.0
        axial = np.column_stack(
            (radius * np.cos(angle), radius * np.sin(angle), height)
        )
        axial -= axial.mean(axis=0)
        mu = family.torsion_angle if torsion_angle is None else torsion_angle
        polygon = reconstruct_framed_polygon(
            family.curvatures(phase), mu, sign=family.sign
        )
        target = polygon.vertices - polygon.vertices.mean(axis=0)
        # A proper rotation checks chirality as well as all pairwise distances.
        left, _, right = np.linalg.svd(axial.T @ target)
        left[:, -1] *= np.linalg.det(left @ right)
        np.testing.assert_allclose(axial @ left @ right, target, atol=1e-11)


# mu_N / pi of the principal family, from the table in the paper's remark
# comparing with Schoenke-Fried.
PAPER_MU_OVER_PI = {
    7: 0.40455,
    8: 0.34427,
    9: 0.30101,
    10: 0.26800,
    11: 0.24180,
    12: 0.22043,
    15: 0.17459,
    21: 0.12369,
}


def test_jacobi_zeta_matches_quadrature() -> None:
    # Includes the point where scipy.special.ellipeinc is wrong
    # (scipy 1.17-1.18), which the Carlson evaluation must avoid.
    for k in (0.3, 0.8465722693560513, 0.95):
        parameter = k * k
        quarter = ellipk(parameter)
        for u in (0.2, 0.75 * quarter, 1.3 * quarter, -2.5 * quarter):
            integral = quad(lambda t, p=parameter: ellipj(t, p)[2] ** 2, 0.0, u)[0]
            expected = integral - ellipe(parameter) / quarter * u
            assert jacobi_zeta(u, k) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(("n", "m", "k"), [(7, 3, 0.4), (10, 4, 0.7), (13, 5, 0.9)])
def test_family_solves_stationary_recurrence(n: int, m: int, k: float) -> None:
    family = elliptic_family(n, m, k)
    stationary = family.stationary(0.37)
    assert family.sign == (-1) ** m
    assert np.max(np.abs(stationary.residual)) < 1e-12
    assert np.ptp(stationary.invariants) < 1e-12
    np.testing.assert_allclose(stationary.invariants, stationary.invariant, atol=1e-12)
    # The zeta formula for c_m equals (lambda - E2/N) / 2.
    assert np.cos(stationary.torsion_angle) == pytest.approx(
        family.torsion_cosine, abs=1e-12
    )
    assert stationary.axial_advance(family.torsion_angle) == pytest.approx(
        0.0, abs=1e-11
    )


@pytest.mark.parametrize(("n", "m"), [(7, 3), (9, 4), (13, 6), (15, 7)])
def test_torsion_branch_is_positive_with_one_admissible_interval(
    n: int, m: int
) -> None:
    moduli = np.linspace(1e-3, 1.0 - 1e-6, 400)
    cosines = np.array([elliptic_family(n, m, k).torsion_cosine for k in moduli])
    _, cn, _, _ = ellipj(2.0 * ellipk(moduli**2) * m / n, moduli**2)
    assert np.all(cn > 0.0)
    assert np.all(cosines > cn)
    assert cosines[0] == pytest.approx(np.cos(np.pi * m / n), abs=1e-5)
    # The moduli with c_m < 1 form one interval ending at the planar modulus.
    admissible = cosines < 1.0
    assert admissible[0] and not admissible[-1]
    assert np.count_nonzero(np.diff(admissible.astype(int))) == 1
    limit = torsion_limit_modulus(n, m)
    assert moduli[admissible][-1] < limit < moduli[~admissible][0]
    inner = torsion_limit_modulus(n, m, torsion_angle=0.1)
    assert elliptic_family(n, m, inner).torsion_angle == pytest.approx(0.1)


def test_closing_angle_is_monotone_with_paper_endpoints() -> None:
    for n, m in [(9, 3), (13, 6)]:
        _, theta = closing_angle_curve(n, m)
        assert np.all(np.diff(theta) < 0.0)
        assert abs(theta[0]) < 1e-2
        assert theta[-1] == pytest.approx(-m * np.pi, abs=1e-3)
        assert len(closing_moduli(n, m)) == (m - 1) // 2


@pytest.mark.parametrize("n", sorted(PAPER_MU_OVER_PI))
def test_principal_family_reproduces_paper_table(n: int) -> None:
    family = principal_family(n)
    configuration = family.configuration(0.3)
    assert np.linalg.norm(configuration.closure_residual) < 1e-12
    assert np.linalg.norm(configuration.monodromy_residual) < 1e-12
    assert family.torsion_angle / np.pi == pytest.approx(PAPER_MU_OVER_PI[n], abs=6e-6)
    # The c formula of the variational-recurrence theorem,
    # c = sum(kappa[n-1] / kappa[n] + kappa[n] / kappa[n-1]) / (2N).
    kappa = family.curvatures(0.3)
    previous = twisted_shift(kappa, -1, sign=-1)
    cosine = np.mean(previous / kappa + kappa / previous) / 2.0
    assert cosine == pytest.approx(family.torsion_cosine, abs=1e-12)
    # It equals (lambda - E2 / N) / 2 for the least-squares multiplier.
    recovered = Stationary.from_curvatures(kappa, sign=-1)
    assert recovered.multiplier == pytest.approx(family.multiplier, abs=1e-12)
    assert recovered.torsion_angle == pytest.approx(family.torsion_angle, abs=1e-10)


def test_minimum_torsion_decreases_and_self_linking_is_three_halves() -> None:
    angles = [principal_family(n).torsion_angle for n in range(7, 14)]
    assert np.all(np.diff(angles) < 0.0)
    family = principal_family(9)
    for phase in np.linspace(0.0, family.phase_period, 4, endpoint=False):
        binormals = family.configuration(phase).binormals
        assert 2.0 * self_linking(binormals) == pytest.approx(3.0, abs=1e-6)


def test_seven_hinge_energy_is_function_of_torsion() -> None:
    family = principal_family(7)
    mu = family.torsion_angle
    expected = 2.0 * np.log(1024.0 / 5.0) + 14.0 * np.log(np.sin(mu / 2.0))
    for phase in (0.0, 0.9, 2.1):
        assert first_hamiltonian(family.curvatures(phase)) == pytest.approx(
            expected, abs=1e-12
        )


def test_fixed_torsion_jacobian_loses_one_rank_at_critical_points() -> None:
    family = principal_family(9)
    critical = Constraints(-1, torsion_angle=family.torsion_angle)
    binormals = family.configuration(0.4).binormals
    assert _jacobian_rank(binormals, critical) == 2 * 9 + 2
    generic = Kaleidocycle.random(9, sign=-1, seed=3)
    fixed = Constraints(-1, torsion_angle=generic.torsion_angle)
    assert _jacobian_rank(generic.binormals, fixed) == 2 * 9 + 3


@pytest.mark.parametrize(
    ("n", "m"), [(7, 3), (9, 3), (10, 4), (11, 5), (13, 6), (15, 7)]
)
def test_torsion_index_theorem(n: int, m: int) -> None:
    for k in closing_moduli(n, m):
        family = elliptic_family(n, m, k)
        binormals = family.configuration(0.37).binormals
        hessian = torsion_hessian(binormals, sign=family.sign)
        assert hessian.stationarity_residual < 1e-10
        assert hessian.inertia == (n - m - 3, m - 3, 1)
        assert np.allclose(hessian.torsion_multipliers, -1.0 / n, atol=1e-12)
        stationary = family.stationary(0.37)
        assert quadratic_inertia(stationary.jacobi_operator()) == (m, n - m - 1, 1)
        assert stationary.restricted_inertia() == (m - 1, n - m - 1, 1)


def test_multiplier_vector_and_jacobi_kernel() -> None:
    family = principal_family(10)
    ring = family.configuration(0.2)
    hessian = torsion_hessian(ring.binormals, sign=-1)
    # The Lagrange multiplier of the closing constraint is -V / (2N).
    stationary = family.stationary(0.2)
    vector = stationary.axis(ring).vector
    np.testing.assert_allclose(
        hessian.closure_multiplier, -vector / (2 * 10), atol=1e-12
    )
    first_field = hierarchy_field(stationary.curvatures, 1, sign=-1)
    jacobi = stationary.jacobi_operator()
    assert np.linalg.norm(jacobi @ first_field) < 1e-12 * np.linalg.norm(first_field)


def test_continuum_constants_and_rates() -> None:
    k_inf, c_inf = continuum_constants()
    assert k_inf == pytest.approx(0.6309247559, abs=1e-9)
    assert c_inf == pytest.approx(8.0934956856, abs=1e-9)
    family = principal_family(60)
    assert abs(family.modulus - k_inf) * 60**2 < 10.0
    assert abs(60 * family.torsion_angle - c_inf) * 60**2 < 40.0


def test_design_space_has_dimension_n_minus_five() -> None:
    # Free torsion: 3N + 1 unknowns, 2N + 3 independent equations and three
    # rotations leave N - 5 degrees of freedom.
    for n in (9, 10):
        binormals = Constraints(-1).random(n, seed=1)
        free = Constraints(-1)
        assert 3 * n + 1 - _jacobian_rank(binormals, free) - 3 == n - 5


def test_fixed_torsion_motions_match_index_theorem() -> None:
    family = principal_family(9)
    binormals = family.configuration(0.3).binormals
    fixed = Constraints(-1, torsion_angle=family.torsion_angle)
    # Linearised count N - 5 = 4 (one rank is lost on the critical circle) ...
    assert 3 * 9 - _jacobian_rank(binormals, fixed) - 3 == 4
    # ... but the torsion Hessian is positive definite across the circle, so
    # the fibre of the minimum torsion angle is the circle alone.
    assert torsion_hessian(binormals, sign=-1).inertia == (3, 0, 1)

    generic = Kaleidocycle.random(10, sign=-1, seed=0)
    fixed = Constraints(-1, torsion_angle=generic.torsion_angle)
    assert 3 * 10 - _jacobian_rank(generic.binormals, fixed) - 3 == 10 - 6


@pytest.mark.parametrize(
    ("n", "level", "energy"),
    [(6, 1, 3.0 * np.log(4.0)), (8, 1, 4.0 * np.log(2.0)), (10, 2, None)],
)
def test_right_angle_family_is_a_closed_critical_circle(n, level, energy) -> None:
    family = right_angle_family(n, level)
    assert family.sign == (-1) ** (n // 2)
    assert family.torsion_angle == pytest.approx(np.pi / 2, abs=1e-12)
    kappa = family.curvatures(0.4)
    np.testing.assert_allclose(np.roll(kappa, -2)[: n - 2], -kappa[: n - 2], atol=1e-12)
    h = (1 + kappa[0] ** 2 / 4) * (1 + kappa[1] ** 2 / 4)
    assert h == pytest.approx(1 / np.cos(2 * np.pi * level / n) ** 2, rel=1e-12)
    configuration = family.configuration(0.4)
    assert np.linalg.norm(configuration.closure_residual) < 1e-12
    assert np.linalg.norm(configuration.monodromy_residual) < 1e-12
    if energy is not None:
        assert first_hamiltonian(kappa) == pytest.approx(energy, abs=1e-12)
    with pytest.raises(ValueError):
        right_angle_family(9)
    with pytest.raises(ValueError):
        right_angle_family(8, 2)


def test_torus_knot_ring_has_quadratic_self_linking() -> None:
    from kaleidocycle.examples import torus_knot_binormals

    binormals = torus_knot_binormals(5, 2)
    assert binormals.shape == (16, 3)
    dots = np.einsum("ij,ij->i", binormals[:-1], binormals[1:])
    h = np.cos((np.pi - 4 * np.pi / 5) / 3)
    np.testing.assert_allclose(dots, -h / (1 + 3 * h), atol=1e-14)
    np.testing.assert_allclose(binormals[-1], binormals[0], atol=1e-14)
    polygon = framed_polygon_from_binormals(binormals)
    assert np.linalg.norm(polygon.vertices[-1] - polygon.vertices[0]) < 1e-12
    assert np.all(polygon.curvatures > 0.0)
    # SL = cells * turns = 10.
    assert 2.0 * self_linking(binormals) == pytest.approx(20.0, abs=1e-8)
    # The mirror image B[n] -> (-1)**n B[n] has SL = 3 cells / 2 - cells * turns.
    mirrored = binormals * ((-1.0) ** np.arange(16))[:, None]
    np.testing.assert_allclose(mirrored[-1], -mirrored[0], atol=1e-14)
    assert 2.0 * self_linking(mirrored) == pytest.approx(-5.0, abs=1e-8)
    with pytest.raises(ValueError):
        torus_knot_binormals(6, 2)


def test_featured_critical_samples_solve_the_stationary_recurrence() -> None:
    from kaleidocycle.samples import sample_catalogue

    critical = [
        entry["name"]
        for entry in sample_catalogue()["samples"]
        if entry["kind"] == "critical"
    ]
    assert {"classic_k6_right_angle", "principal_k7_minimum"} <= set(critical)
    for name in critical:
        ring = Kaleidocycle.sample(name)
        polygon = framed_polygon_from_binormals(ring.binormals, sign=ring.sign)
        stationary = Stationary.from_curvatures(polygon.curvatures, sign=ring.sign)
        assert np.max(np.abs(stationary.residual)) < 1e-9, name
        # The multiplier is 2c + E2 / N: the closing relation holds.
        advance = stationary.axial_advance(polygon.torsion_angle)
        assert abs(advance) < 1e-9 * ring.n, name


@pytest.mark.parametrize(
    ("n", "m", "guess"),
    [(7, 3, (0.48, 0.27)), (9, 3, (0.34, 0.29)), (15, 5, (0.40, 0.69))],
)
def test_theta_solutions_are_closed_elliptic_families(n, m, guess) -> None:
    from kaleidocycle.theta import solve_closure_conditions, theta_binormals

    v, r, y = solve_closure_conditions(n, m=m, initial_guess=guess)
    # t = 0 places zero-curvature vertices exactly on samples for (9, 3) and
    # (15, 5), where the theta formula has a removable singularity.
    binormals = theta_binormals(v, 0.0, r, y, n, t=0.0)
    dots = np.einsum("ij,ij->i", binormals[:-1], binormals[1:])
    assert np.ptp(dots) < 1e-8
    torsion = float(np.arccos(np.mean(dots)))
    closed = [elliptic_family(n, m, k).torsion_angle for k in closing_moduli(n, m)]
    assert min(abs(torsion - angle) for angle in closed) < 1e-7
