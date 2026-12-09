"""Infinitesimal motions, self-stresses and finite motions of closed rings."""

from __future__ import annotations

import numpy as np
import pytest

from kaleidocycle.constraints import Constraints
from kaleidocycle.elliptic import critical_circle
from kaleidocycle.geometry import Kaleidocycle
from kaleidocycle.rigidity import Mobility, follow, mobility
from kaleidocycle.samples import load_sample
from kaleidocycle.solvers import stationarity


def _inertia(form: np.ndarray, tol: float = 1e-8) -> tuple[int, int, int]:
    eigenvalues = np.linalg.eigvalsh(form)
    return (
        int(np.sum(eigenvalues > tol)),
        int(np.sum(eigenvalues < -tol)),
        int(np.sum(np.abs(eigenvalues) <= tol)),
    )


def _check_bases(result: Mobility, binormals: np.ndarray) -> None:
    """Motions and stresses are orthonormal kernels; Maxwell--Calladine holds."""

    constraints = result.constraints
    x = constraints.pack(binormals)
    jacobian = constraints.jacobian(x)
    d, s = result.degrees_of_freedom, result.self_stresses
    assert np.linalg.norm(jacobian @ result.motions) < 1e-8
    assert np.linalg.norm(jacobian.T @ result.stresses) < 1e-8
    np.testing.assert_allclose(result.motions.T @ result.motions, np.eye(d), atol=1e-12)
    np.testing.assert_allclose(
        result.stresses.T @ result.stresses, np.eye(s), atol=1e-12
    )
    rotations = constraints.rotations(x)
    assert np.linalg.norm(result.motions.T @ rotations) < 1e-10
    assert d + 3 - s == jacobian.shape[1] - jacobian.shape[0]


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("n", [7, 9, 10])
def test_generic_rings(sign: int, n: int) -> None:
    """``N - 5`` motions with free torsion and ``N - 6`` at fixed torsion."""

    ring = Kaleidocycle.random(n, sign=sign, seed=1)
    free = ring.mobility()
    fixed = ring.mobility(fixed_torsion=True)
    assert (free.degrees_of_freedom, free.self_stresses) == (n - 5, 0)
    assert (fixed.degrees_of_freedom, fixed.self_stresses) == (n - 6, 0)
    assert fixed.constraints == Constraints(sign, ring.torsion_angle)
    assert fixed.stress_forms().shape == (0, n - 6, n - 6)
    for result in (free, fixed):
        _check_bases(result, ring.binormals)


@pytest.mark.parametrize("name", ["generic_k9_oriented", "generic_k8_nonoriented"])
def test_generic_samples(name: str) -> None:
    ring = load_sample(name)
    result = mobility(ring.binormals, sign=ring.sign, torsion_angle=ring.torsion_angle)
    assert (result.degrees_of_freedom, result.self_stresses) == (ring.n - 6, 0)


@pytest.mark.parametrize(
    ("n", "winding", "level"),
    [(9, 3, 1), (10, 3, 1), (11, 4, 1), (11, 5, 1), (12, 5, 1), (13, 5, 2)],
)
def test_torsion_critical_rings(n: int, winding: int, level: int) -> None:
    """One self-stress at fixed torsion, whose form is the Hessian of ``mu``."""

    circle = critical_circle(n, winding, level)
    binormals = circle.configuration(0.3).binormals
    free = mobility(binormals, sign=circle.sign)
    assert (free.degrees_of_freedom, free.self_stresses) == (n - 5, 0)
    fixed = mobility(binormals, sign=circle.sign, torsion_angle=circle.torsion_angle)
    assert (fixed.degrees_of_freedom, fixed.self_stresses) == (n - 5, 1)
    _check_bases(fixed, binormals)
    # The stress is the Lagrange multiplier of c = cos(mu), and dc/dmu < 0.
    multiplier = stationarity(
        binormals, sign=circle.sign, objective="torsion"
    ).multiplier
    np.testing.assert_allclose(
        fixed.stresses[:, 0], -multiplier / np.linalg.norm(multiplier), atol=1e-9
    )
    (form,) = fixed.stress_forms()
    np.testing.assert_allclose(form, form.T, atol=1e-12)
    assert _inertia(form) == circle.inertia == (n - winding - 3, winding - 3, 1)


def test_samples_at_extremal_torsion() -> None:
    """Minima are positive, maxima negative semidefinite with the circle as kernel."""

    for name, n, inertia in (
        ("principal_k9_minimum", 9, (3, 0, 1)),
        ("principal_k7_minimum", 7, (1, 0, 1)),
        ("mobius_k9_oriented", 9, (0, 3, 1)),
    ):
        ring = load_sample(name)
        result = ring.mobility(fixed_torsion=True)
        assert (result.degrees_of_freedom, result.self_stresses) == (n - 5, 1)
        assert _inertia(result.stress_forms()[0], tol=1e-6) == inertia


def test_fixed_torsion_fibre_of_the_principal_ring_is_a_circle() -> None:
    """``N - 5`` motions, but only the stress-form kernel moves the ring."""

    ring = load_sample("principal_k9_minimum")
    result = ring.mobility(fixed_torsion=True)
    eigenvalues, vectors = np.linalg.eigh(result.stress_forms()[0])
    order = np.argsort(np.abs(eigenvalues))
    options = {"sign": ring.sign, "torsion_angle": ring.torsion_angle, "step": 0.05}

    along = follow(
        ring.binormals, result.motions @ vectors[:, order[0]], **options, steps=30
    )
    assert along.shape == (31, ring.n + 1, 3)
    np.testing.assert_array_equal(along[0], ring.binormals)
    assert np.linalg.norm(along[-1] - along[0]) > 1.0
    for binormals in along[::5]:
        assert result.constraints.residual(binormals) < 1e-12
        assert stationarity(binormals, sign=ring.sign).residual < 1e-6

    across = follow(
        ring.binormals, result.motions @ vectors[:, order[-1]], **options, steps=30
    )
    assert np.max(np.linalg.norm(across - ring.binormals, axis=(1, 2))) < 1e-2


@pytest.mark.parametrize("sign", [1, -1])
def test_follow_keeps_generic_rings_closed(sign: int) -> None:
    ring = Kaleidocycle.random(10, sign=sign, seed=2)
    result = ring.mobility()
    frames = follow(ring.binormals, result.motions[:, 0], sign=sign, steps=20)
    assert frames.shape == (21, 11, 3)
    constraints = Constraints(sign)
    assert max(constraints.residual(binormals) for binormals in frames) < 1e-12
    steps = np.linalg.norm(np.diff(frames, axis=0), axis=(1, 2))
    np.testing.assert_allclose(steps, 1e-2, rtol=0.1)


def test_tolerance_decides_the_rank() -> None:
    ring = load_sample("mobius_k9_oriented")
    angle = ring.torsion_angle
    assert mobility(ring.binormals, sign=1, torsion_angle=angle).self_stresses == 1
    strict = mobility(ring.binormals, sign=1, torsion_angle=angle, tol=1e-12)
    assert strict.self_stresses == 0
    assert strict.tolerance == 1e-12
    assert strict.singular_values[-1] > 1e-12
