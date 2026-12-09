"""Tests for the spectral characterisation of closure."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from kaleidocycle.constraints import Constraints
from kaleidocycle.elliptic import closed_elliptic_family, principal_family
from kaleidocycle.holonomy import (
    closing_defect,
    closing_defect_derivatives,
    closing_defect_field,
    closing_defect_gradient,
    closing_order,
    generating_lax_vector,
    generating_lift,
    holonomy_axis,
    twisted_holonomy,
    vector_area,
    vector_area_velocity,
)
from kaleidocycle.integrable import (
    curvature_angles,
    curvature_weights,
    framed_polygon_from_binormals,
    hierarchy_field,
    hierarchy_hamiltonian_gradients,
    hierarchy_scalar_data,
    integrate_curvature_flow,
    lift_coefficients,
    lifted_velocities,
    poisson_bracket,
    poisson_operator,
    reconstruct_framed_polygon,
    recursion_operator,
    rotation_1,
    rotation_3,
    scalar_lax_vector,
    sine_gordon_potential,
    twisted_shift,
)

CRITICAL = [(7, 3, 1), (9, 3, 1), (11, 5, 2), (12, 4, 1)]
FLOWS = [1, 2, 3, -1, -2]


def _critical(n_hinges: int, winding: int, level: int, phase: float = 0.37):
    family = closed_elliptic_family(n_hinges, winding=winding, level=level)
    return family.configuration(phase)


def _noncritical(n_hinges: int, seed: int = 0):
    """A closed anti-oriented ring off the critical locus."""

    rng = np.random.default_rng(seed)
    configuration = principal_family(n_hinges).configuration(0.4)
    binormals = configuration.binormals[:-1]
    torsion_angle = np.arccos(0.97 * np.cos(configuration.torsion_angle))
    start = binormals + 0.05 * rng.standard_normal(binormals.shape)
    constraints = Constraints(-1, torsion_angle=torsion_angle)
    closed = constraints.project(np.vstack((start, -start[:1])))
    return framed_polygon_from_binormals(closed, sign=-1)


def _frame_closed_open_chain(n_hinges: int = 9, seed: int = 3):
    """Curvatures with frame monodromy at ``mu`` and an open centre line."""

    ring = _noncritical(n_hinges)
    mu, sign = ring.torsion_angle, ring.sign
    rng = np.random.default_rng(seed)
    start = ring.curvatures + 0.2 * rng.standard_normal(n_hinges)

    def residual(kappa: np.ndarray) -> np.ndarray:
        rotation = twisted_holonomy(kappa, mu, sign=sign)
        return np.array(
            [
                rotation[2, 1] - rotation[1, 2],
                rotation[0, 2] - rotation[2, 0],
                rotation[1, 0] - rotation[0, 1],
            ]
        )

    solution = least_squares(residual, start, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    assert np.max(np.abs(residual(solution.x))) < 1e-12
    return solution.x, mu, sign


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("n_hinges", [5, 8, 9])
def test_defect_is_the_discriminant(sign: int, n_hinges: int) -> None:
    rng = np.random.default_rng(10 * n_hinges + sign)
    kappa = rng.standard_normal(n_hinges)
    angles = np.array([0.3, 1.1, 2.5])
    defect = closing_defect(kappa, angles, sign=sign)
    assert defect.shape == angles.shape
    twist = np.diag([1.0, sign, sign])
    for angle, value in zip(angles, defect, strict=True):
        rotation = twisted_holonomy(kappa, angle, sign=sign)
        frame = reconstruct_framed_polygon(kappa, angle, sign=sign).frames[-1]
        assert value == pytest.approx(3.0 - np.trace(rotation), abs=1e-12)
        assert value == pytest.approx(0.5 * np.sum((frame - twist) ** 2), abs=1e-12)
        assert -1e-12 <= value <= 4.0 + 1e-12


def test_holonomy_is_defined_at_every_real_angle() -> None:
    kappa = np.array([0.7, -1.1, 0.4, 1.3, -0.6, 0.9, -0.2])
    for sign in (1, -1):
        for angle in (0.0, -0.3, 3.5, 2.0 * np.pi + 0.4):
            rotation = twisted_holonomy(kappa, angle, sign=sign)
            assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-13)
            defect = closing_defect(kappa, angle, sign=sign)
            assert abs(3.0 - np.trace(rotation) - defect) < 1e-12


@pytest.mark.parametrize("n_hinges,winding,level", CRITICAL)
def test_closed_ring_has_fourth_order_contact(
    n_hinges: int, winding: int, level: int
) -> None:
    configuration = _critical(n_hinges, winding, level)
    kappa, mu, sign = (
        configuration.curvatures,
        configuration.torsion_angle,
        configuration.sign,
    )
    derivatives = closing_defect_derivatives(kappa, mu, sign=sign, order=4)
    scale = float(n_hinges) ** np.arange(4)
    assert np.max(np.abs(derivatives[:4]) / scale) < 1e-9
    area = vector_area(configuration)
    assert derivatives[4] / 24.0 == pytest.approx(area @ area, rel=1e-7)
    assert closing_order(kappa, mu, sign=sign) == 4
    assert closing_order(kappa, mu + 0.05, sign=sign) == 0


@pytest.mark.parametrize("n_hinges", [8, 9, 11])
def test_fourth_order_contact_off_the_critical_locus(n_hinges: int) -> None:
    configuration = _noncritical(n_hinges)
    kappa, mu, sign = (
        configuration.curvatures,
        configuration.torsion_angle,
        configuration.sign,
    )
    assert closing_order(kappa, mu, sign=sign) == 4
    area = vector_area(configuration)
    fourth = closing_defect_derivatives(kappa, mu, sign=sign, order=4)[4]
    assert fourth / 24.0 == pytest.approx(area @ area, rel=1e-7)


def test_frame_monodromy_alone_is_a_double_zero() -> None:
    kappa, mu, sign = _frame_closed_open_chain()
    chain = reconstruct_framed_polygon(kappa, mu, sign=sign)
    gap = chain.vertices[-1] - chain.vertices[0]
    assert gap @ gap > 1e-2
    derivatives = closing_defect_derivatives(kappa, mu, sign=sign, order=2)
    assert abs(derivatives[0]) < 1e-11
    assert abs(derivatives[1]) < 1e-9
    assert derivatives[2] / 2.0 == pytest.approx(gap @ gap, rel=1e-8)
    assert closing_order(kappa, mu, sign=sign) == 2


@pytest.mark.parametrize("flow", [1, 2, -1])
def test_flows_conserve_the_defect_and_the_area(flow: str) -> None:
    configuration = _noncritical(9)
    kappa, mu, sign = (
        configuration.curvatures,
        configuration.torsion_angle,
        configuration.sign,
    )
    times = np.linspace(0.0, 0.4, 5)
    evolution = integrate_curvature_flow(kappa, mu, times, flow=flow, sign=sign)
    assert np.max(np.abs(evolution.curvatures[-1] - kappa)) > 0.1
    angles = np.array([0.4, 1.3, 2.2, mu + 0.05])
    defects = np.array(
        [closing_defect(row, angles, sign=sign) for row in evolution.curvatures]
    )
    assert np.max(np.abs(defects - defects[0])) < 1e-8
    areas = []
    for row in evolution.curvatures:
        assert closing_order(row, mu, sign=sign, tolerance=1e-7) == 4
        chain = reconstruct_framed_polygon(row, mu, sign=sign)
        areas.append(np.linalg.norm(vector_area(chain)))
    assert np.ptp(areas) < 1e-8


@pytest.mark.parametrize("flow", FLOWS)
@pytest.mark.parametrize("seed", [0, 2])
def test_lifted_velocities_preserve_the_vector_area(flow: str, seed: int) -> None:
    for configuration in (_noncritical(9, seed), _critical(9, 3, 1, 0.2 + seed)):
        velocity, _ = lifted_velocities(configuration, flow=flow)
        rate = vector_area_velocity(configuration, velocity)
        assert np.max(np.abs(velocity)) > 0.1
        assert np.max(np.abs(rate)) < 1e-11


def _transport_defect(
    kappa: np.ndarray, angle: float, vectors: np.ndarray, sign: int
) -> np.ndarray:
    """Rows ``W[n+1] - L[n+1](angle)^T W[n]`` with the twisted wrap-around."""

    phi = curvature_angles(twisted_shift(kappa, 1, sign=sign))
    twist = np.array([1.0, sign, sign])
    following = np.vstack((vectors[1:], twist * vectors[:1]))
    carried = np.array(
        [
            (rotation_1(angle) @ rotation_3(phi[n])).T @ vectors[n]
            for n in range(kappa.size)
        ]
    )
    return following - carried


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("n_sites", [5, 8])
def test_scalar_lax_vector_has_the_recursion_operator_as_defect(
    sign: int, n_sites: int
) -> None:
    rng = np.random.default_rng(100 * n_sites + sign)
    kappa = rng.standard_normal(n_sites)
    z, weight = kappa / 2.0, curvature_weights(kappa)
    density = 2.0 * z / weight
    f = rng.standard_normal(n_sites)
    f -= density * (density @ f) / (density @ density)
    h = 0.7 + np.r_[0.0, np.cumsum(density * f)[:-1]]
    np.testing.assert_allclose(twisted_shift(h, 1, sign=1) - h, density * f, atol=1e-13)
    nu = 1.3
    vectors = scalar_lax_vector(kappa, nu, f, h, sign=sign)
    evolution = recursion_operator(kappa, f, h, sign=sign) - 2.0 * np.cos(nu) * f
    expected = np.zeros((n_sites, 3))
    expected[:, 2] = twisted_shift(evolution / weight, 1, sign=sign)
    np.testing.assert_allclose(
        _transport_defect(kappa, nu, vectors, sign), expected, atol=1e-13
    )


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("order", [1, 2, 3, 5])
def test_hierarchy_lift_is_the_lax_vector_of_its_scalar_data(
    sign: int, order: int
) -> None:
    rng = np.random.default_rng(7 * order + sign)
    kappa = rng.standard_normal(7)
    mu = 0.9
    f, h = hierarchy_scalar_data(kappa, order, mu, sign=sign)
    density = kappa / curvature_weights(kappa)
    np.testing.assert_allclose(twisted_shift(h, 1, sign=1) - h, density * f, atol=1e-12)
    np.testing.assert_allclose(
        recursion_operator(kappa, f, h, sign=sign),
        2.0 * np.cos(mu) * f + hierarchy_field(kappa, order, sign=sign),
        atol=1e-11,
    )
    lift = lift_coefficients(kappa, mu, flow=order, sign=sign)
    np.testing.assert_allclose(
        lift.angular, scalar_lax_vector(kappa, mu, f, h, sign=sign), atol=1e-13
    )
    step = 1e-6
    forward = lift_coefficients(kappa, mu + step, flow=order, sign=sign).angular
    backward = lift_coefficients(kappa, mu - step, flow=order, sign=sign).angular
    np.testing.assert_allclose(
        lift.vertex, (forward - backward) / (2.0 * step), atol=1e-7
    )


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("n_sites", [5, 8])
def test_holonomy_axis_is_transported_and_gives_the_gradient(
    sign: int, n_sites: int
) -> None:
    rng = np.random.default_rng(31 * n_sites + sign)
    kappa = rng.standard_normal(n_sites)
    eta = 0.7
    axis = holonomy_axis(kappa, eta, sign=sign)
    np.testing.assert_allclose(
        _transport_defect(kappa, eta, axis, sign), 0.0, atol=1e-13
    )
    rotation = twisted_holonomy(kappa, eta, sign=sign)
    sine_squared = 1.0 - (0.5 * (np.trace(rotation) - 1.0)) ** 2
    np.testing.assert_allclose(np.sum(axis**2, axis=1), sine_squared, atol=1e-13)

    step = 1e-6
    numerical = np.array(
        [
            (
                closing_defect(kappa + delta, eta, sign=sign)
                - closing_defect(kappa - delta, eta, sign=sign)
            )
            / (2.0 * step)
            for delta in step * np.eye(n_sites)
        ]
    )
    gradient = closing_defect_gradient(kappa, eta, sign=sign)
    np.testing.assert_allclose(gradient, numerical, atol=1e-8)
    field = closing_defect_field(kappa, eta, sign=sign)
    np.testing.assert_allclose(
        field,
        poisson_operator(kappa, -gradient / (4.0 * np.sin(eta)), sign=sign),
        atol=1e-13,
    )
    # The axis is an eigenvector of the recursion operator.
    primitive = twisted_shift(axis[:, 0], -1, sign=1)
    np.testing.assert_allclose(
        recursion_operator(kappa, field, primitive, sign=sign),
        2.0 * np.cos(eta) * field,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        scalar_lax_vector(kappa, eta, field, primitive, sign=sign),
        np.sin(eta) * axis,
        atol=1e-13,
    )


@pytest.mark.parametrize("sign", [1, -1])
def test_closing_defects_are_in_involution(sign: int) -> None:
    rng = np.random.default_rng(17 + sign)
    kappa = rng.standard_normal(8)
    angles = [0.4, 1.1, 2.0, 2.9]
    gradients = [closing_defect_gradient(kappa, eta, sign=sign) for eta in angles]
    for first in gradients:
        assert np.linalg.norm(first) > 1e-2
        for second in gradients:
            assert abs(poisson_bracket(kappa, first, second, sign=sign)) < 1e-12
        for hamiltonian in hierarchy_hamiltonian_gradients(kappa, 4, sign=sign):
            assert abs(poisson_bracket(kappa, first, hamiltonian, sign=sign)) < 1e-10


@pytest.mark.parametrize("sign", [1, -1])
def test_generating_lax_vector_solves_the_zero_curvature_equation(sign: int) -> None:
    rng = np.random.default_rng(23 + sign)
    kappa = rng.standard_normal(7)
    eta, nu = 0.7, 1.9
    axis = holonomy_axis(kappa, eta, sign=sign)
    field = closing_defect_field(kappa, eta, sign=sign)
    vectors = generating_lax_vector(axis, nu, eta)
    np.testing.assert_allclose(
        vectors,
        scalar_lax_vector(
            kappa, nu, field, twisted_shift(axis[:, 0], -1, sign=1), sign=sign
        )
        / (2.0 * (np.cos(eta) - np.cos(nu))),
        atol=1e-13,
    )
    expected = np.zeros_like(vectors)
    expected[:, 2] = twisted_shift(field / curvature_weights(kappa), 1, sign=sign)
    np.testing.assert_allclose(
        _transport_defect(kappa, nu, vectors, sign), expected, atol=1e-13
    )
    with pytest.raises(ValueError, match="same cosine"):
        generating_lax_vector(axis, eta, eta)


def test_generating_flow_conserves_every_closing_defect() -> None:
    configuration = _noncritical(9)
    kappa, mu, sign = (
        configuration.curvatures,
        configuration.torsion_angle,
        configuration.sign,
    )
    eta = 0.6
    solution = solve_ivp(
        lambda _, row: closing_defect_field(row, eta, sign=sign),
        (0.0, 3.0),
        kappa,
        rtol=1e-11,
        atol=1e-12,
    )
    final = solution.y[:, -1]
    assert np.max(np.abs(final - kappa)) > 0.1
    angles = np.array([0.4, eta, 1.3, 2.2, mu + 0.05])
    np.testing.assert_allclose(
        closing_defect(final, angles, sign=sign),
        closing_defect(kappa, angles, sign=sign),
        atol=1e-8,
    )
    assert closing_order(final, mu, sign=sign, tolerance=1e-7) == 4
    before = np.linalg.norm(vector_area(configuration))
    after = np.linalg.norm(
        vector_area(reconstruct_framed_polygon(final, mu, sign=sign))
    )
    assert after == pytest.approx(before, abs=1e-8)


@pytest.mark.parametrize("eta", [0.6, 2.3])
def test_generating_lift_keeps_the_ring_closed(eta: float) -> None:
    for configuration in (_noncritical(9, 2), _critical(9, 3, 1, 0.2)):
        kappa, mu, sign = (
            configuration.curvatures,
            configuration.torsion_angle,
            configuration.sign,
        )
        lift = generating_lift(kappa, mu, eta, sign=sign)
        step = 1e-6
        forward = generating_lax_vector(
            holonomy_axis(kappa, eta, sign=sign), mu + step, eta
        )
        backward = generating_lax_vector(
            holonomy_axis(kappa, eta, sign=sign), mu - step, eta
        )
        np.testing.assert_allclose(
            lift.vertex, (forward - backward) / (2.0 * step), atol=1e-6
        )
        frames = configuration.frames[:-1]
        velocity = np.einsum("nij,nj->ni", frames, lift.vertex)
        assert np.max(np.abs(velocity)) > 1e-2
        # Edge vectors move rigidly: d/dt (gamma[n+1] - gamma[n]) = omega x T.
        angular = np.einsum("nij,nj->ni", frames, lift.angular)
        edge_rate = np.roll(velocity, -1, axis=0) - velocity
        np.testing.assert_allclose(
            edge_rate, np.cross(angular, configuration.tangents), atol=1e-10
        )
        rate = vector_area_velocity(configuration, velocity)
        assert np.max(np.abs(rate)) < 1e-10


def test_sine_gordon_is_the_generating_flow_at_angle_zero() -> None:
    rng = np.random.default_rng(41)
    kappa = rng.standard_normal(7)
    mu = 0.9
    alpha = 1.0 - np.cos(mu)
    u = sine_gordon_potential(kappa, sign=-1)
    axis = np.column_stack((np.cos(u), np.sin(u), np.zeros_like(u)))
    np.testing.assert_allclose(_transport_defect(kappa, 0.0, axis, -1), 0.0, atol=1e-13)
    field = axis[:, 1] + 0.5 * kappa * axis[:, 0]
    np.testing.assert_allclose(
        hierarchy_field(kappa, -1, sign=-1, torsion_angle=mu),
        -2.0 * alpha * field,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        lift_coefficients(kappa, mu, flow=-1, sign=-1).angular,
        -2.0 * alpha * generating_lax_vector(axis, mu, 0.0),
        atol=1e-13,
    )
    # The unit axis of the twisted holonomy tends to this sequence.
    small = holonomy_axis(kappa, 1e-5, sign=-1)
    small /= np.linalg.norm(small[0])
    small *= np.sign(small[0] @ axis[0])
    np.testing.assert_allclose(small, axis, atol=1e-4)
