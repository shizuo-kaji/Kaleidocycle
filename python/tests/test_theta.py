"""The historical theta-function construction against the closed rings."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.distance import pdist

from kaleidocycle.animation import Motion
from kaleidocycle.elliptic import critical_circles
from kaleidocycle.geometry import Kaleidocycle, binormals_to_vertices
from kaleidocycle.theta import (
    closure_conditions,
    solve_closure_conditions,
    theta_binormals,
    theta_motion,
    theta_torsion_angle,
    theta_vertices,
)

CASES = [(7, 3, (0.48, 0.27)), (9, 3, (0.34, 0.29)), (15, 5, (0.40, 0.69))]


@pytest.fixture(scope="module", params=CASES, ids=lambda case: f"N{case[0]}m{case[1]}")
def solution(request) -> tuple[int, int, float, float, float]:
    n, m, guess = request.param
    return (n, m, *solve_closure_conditions(n, m, initial_guess=guess))


def test_the_closure_conditions_are_solved(solution) -> None:
    n, m, v, r, y = solution
    assert y == pytest.approx(n * v / m)
    assert max(abs(value) for value in closure_conditions(v, r, n, m)) < 1e-12


def test_theta_binormals_are_a_critical_ring(solution) -> None:
    n, m, v, r, y = solution
    ring = Kaleidocycle.from_binormals(theta_binormals(v, 0.0, r, y, n))
    assert ring.constraints.residual(ring.binormals) < 1e-12
    assert ring.sign == (-1) ** m
    assert ring.torsion_angle == pytest.approx(theta_torsion_angle(v, r, y), abs=1e-12)
    closed = [c.torsion_angle for c in critical_circles(n) if c.winding == m]
    assert min(abs(ring.torsion_angle - angle) for angle in closed) < 1e-12


def test_theta_vertices_are_the_centre_line(solution) -> None:
    n, _, v, r, y = solution
    for z, t in [(0.0, 0.0), (0.1, 0.3)]:
        vertices = theta_vertices(v, z, r, y, n, t)
        expected = binormals_to_vertices(theta_binormals(v, z, r, y, n, t))
        np.testing.assert_allclose(pdist(vertices), pdist(expected), atol=1e-10)


def test_theta_motion(solution) -> None:
    n, m, v, r, y = solution
    times = np.linspace(0.0, 0.4, 5)
    motion = theta_motion(v, 0.0, r, y, n, times)
    assert isinstance(motion, Motion)
    assert (len(motion), motion.n, motion.sign) == (5, n, (-1) ** m)
    np.testing.assert_array_equal(motion.times, times)
    assert np.max(motion.residuals) < 1e-12
    assert np.max(np.ptp(motion.hamiltonians(3), axis=0)) < 1e-10
    assert np.min(np.linalg.norm(np.diff(motion.curvatures, axis=0), axis=1)) > 1e-3


def test_a_vanishing_denominator_is_a_removable_singularity() -> None:
    """With ``y = 3 v`` exactly, ``G`` vanishes at a hinge of the 9-hinge ring."""

    v, r, _ = solve_closure_conditions(9, 3, initial_guess=(0.34, 0.29))
    binormals = theta_binormals(v, 0.0, r, 3.0 * v, 9)
    ring = Kaleidocycle.from_binormals(binormals)
    assert ring.constraints.residual(ring.binormals) < 1e-10
    assert np.ptp(np.einsum("ij,ij->i", binormals[:-1], binormals[1:])) < 1e-12


def test_a_bad_guess_is_reported() -> None:
    with pytest.raises(RuntimeError, match="no closure parameters"):
        solve_closure_conditions(9, 3, initial_guess=(1.0, 0.5))
