"""Minimisers and critical points of objectives on the closed rings."""

from __future__ import annotations

import numpy as np
import pytest

from kaleidocycle.constraints import Constraints
from kaleidocycle.elliptic import critical_circle, principal_family
from kaleidocycle.geometry import Kaleidocycle, torsion_cosines
from kaleidocycle.integrable import first_hamiltonian, second_hamiltonian
from kaleidocycle.samples import load_sample
from kaleidocycle.solvers import (
    _curvatures,
    _objective,
    critical_point,
    default_objective,
    minimise,
    search,
    stationarity,
)


@pytest.mark.parametrize(
    ("n", "sign", "expected"),
    [
        (7, -1, ("torsion", False)),
        (8, -1, ("torsion", True)),
        (7, 1, ("torsion", True)),
        (8, 1, ("e1", False)),
    ],
)
def test_default_objective_avoids_degenerate_torsion(n, sign, expected) -> None:
    assert default_objective(n, sign=sign) == expected


@pytest.mark.parametrize("sign", [1, -1])
def test_curvatures_are_rational_in_the_binormals(sign: int) -> None:
    ring = Kaleidocycle.random(9, sign=sign, seed=1)
    kappa, _ = _curvatures(ring.binormals[:-1], sign)
    np.testing.assert_allclose(kappa, ring.curvatures, rtol=1e-9, atol=1e-9)
    x = ring.constraints.pack(ring.binormals)
    for name, energy in (
        ("e1", first_hamiltonian(ring.curvatures)),
        ("e2", second_hamiltonian(ring.curvatures, sign=sign)),
        ("torsion", ring.torsion_angle),
    ):
        assert _objective(name, ring.constraints)(x)[0] == pytest.approx(energy)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("name", ["torsion", "e1", "e2"])
def test_gradients_match_finite_differences(sign: int, fixed: bool, name) -> None:
    if fixed and name == "torsion":
        return
    ring = Constraints(sign).random(9, seed=2)
    angle = float(np.arccos(ring[0] @ ring[1])) if fixed else None
    constraints = Constraints(sign, angle)
    evaluate = _objective(name, constraints)
    x = constraints.pack(ring)
    step = 1e-6
    numeric = np.array(
        [
            (evaluate(x + e)[0] - evaluate(x - e)[0]) / (2 * step)
            for e in step * np.eye(x.size)
        ]
    )
    gradient = evaluate(x)[1]
    np.testing.assert_allclose(gradient, numeric, atol=1e-6 * np.abs(gradient).max())


@pytest.mark.parametrize("n", [7, 9, 11])
def test_minimum_torsion_of_anti_oriented_rings_is_principal(n: int) -> None:
    minimum = minimise(Constraints(-1).random(n, seed=0), sign=-1)
    assert minimum.success
    assert minimum.value == pytest.approx(principal_family(n).torsion_angle, abs=1e-12)
    ring = minimum.kaleidocycle
    assert ring.torsion_angle == pytest.approx(minimum.value, abs=1e-12)
    assert dict(ring.metadata) == {
        "objective": "torsion",
        "maximise": False,
        "value": minimum.value,
    }
    assert ring.self_linking == pytest.approx(1.5)
    assert stationarity(ring.binormals, sign=-1).residual < 1e-8


@pytest.mark.parametrize("n", [7, 9])
def test_maximum_torsion_of_oriented_odd_rings_is_the_mirror(n: int) -> None:
    """The mirror ``B[n] -> (-1)**n B[n]`` of the principal family."""

    ring = Kaleidocycle.minimise(n, sign=1, seed=0)
    assert ring.metadata["maximise"]
    expected = np.pi - principal_family(n).torsion_angle
    assert ring.torsion_angle == pytest.approx(expected, abs=1e-12)


def test_bending_energy_of_oriented_eight_rings() -> None:
    """The right-angle ring minimises ``E1 = 4 log 2``."""

    ring = Kaleidocycle.minimise(8, sign=1, seed=0)
    assert ring.metadata["objective"] == "e1"
    assert ring.metadata["value"] == pytest.approx(4 * np.log(2), abs=1e-9)
    assert ring.torsion_angle == pytest.approx(np.pi / 2, abs=1e-6)
    assert stationarity(ring.binormals, sign=1, objective="e1").residual < 1e-6


def test_minimise_in_both_directions_and_at_fixed_torsion() -> None:
    start = Constraints(-1).random(8, seed=3)
    lowest = minimise(start, sign=-1, objective="torsion")
    highest = minimise(start, sign=-1, objective="torsion", maximise=True)
    assert lowest.value < highest.value
    assert highest.kaleidocycle.metadata["maximise"]

    angle = 1.2
    fixed = minimise(start, sign=-1, objective="e1", torsion_angle=angle)
    assert fixed.success
    cosines = torsion_cosines(fixed.kaleidocycle.binormals)
    np.testing.assert_allclose(cosines, np.cos(angle), atol=1e-12)
    assert (
        stationarity(
            fixed.kaleidocycle.binormals, sign=-1, objective="e1", torsion_angle=angle
        ).residual
        < 1e-6
    )


def test_a_stalled_minimisation_is_no_success() -> None:
    """Near the alternating ring (``mu = pi``) the solver stalls off the minima."""

    constraints = Constraints(-1)
    alternating = (-1.0) ** np.arange(7)[:, None] * np.array([0.0, 0.0, 1.0])
    noise = 0.1 * np.random.default_rng(0).standard_normal((7, 3))
    start = constraints.project(constraints.complete(alternating + noise))
    minimum = minimise(start, sign=-1, objective="e1")
    assert not minimum.success
    assert "Not stationary" in minimum.message
    ring = minimum.kaleidocycle
    assert stationarity(ring.binormals, sign=-1, objective="e1").residual > 1e-5


def test_callable_objective() -> None:
    """Maximising the cosine of the first torsion is minimising the torsion."""

    minimum = minimise(
        Constraints(-1).random(9, seed=4),
        sign=-1,
        objective=lambda binormals: -float(binormals[0] @ binormals[1]),
    )
    assert minimum.kaleidocycle.metadata["objective"] == "callable"
    assert minimum.kaleidocycle.torsion_angle == pytest.approx(
        principal_family(9).torsion_angle, abs=1e-6
    )


def test_invalid_objectives() -> None:
    start = Constraints(-1).random(9, seed=5)
    with pytest.raises(ValueError, match="unknown objective"):
        minimise(start, sign=-1, objective="bending")
    with pytest.raises(ValueError, match="free torsion"):
        minimise(start, sign=-1, objective="torsion", torsion_angle=1.0)
    with pytest.raises(ValueError, match="explicit objective"):
        minimise(start, sign=-1, maximise=True)


def test_search_returns_distinct_minima() -> None:
    minima = search(9, sign=-1, seeds=4, objective="e1")
    values = [minimum.value for minimum in minima]
    assert values == sorted(values)
    assert len(set(np.round(values, 6))) == len(values)
    seeds = [
        seed for minimum in minima for seed in minimum.kaleidocycle.metadata["seeds"]
    ]
    assert sorted(seeds) == list(range(4))
    principal = search(9, sign=-1, seeds=[0, 1], self_linking=1.5)
    assert len(principal) == 1
    assert principal[0].value == pytest.approx(principal_family(9).torsion_angle)
    assert search(9, sign=-1, seeds=[0, 1], self_linking=4.5) == []


@pytest.mark.parametrize(
    ("n", "winding", "level"), [(9, 3, 1), (11, 5, 1), (12, 4, 1), (13, 5, 2)]
)
def test_critical_circles_are_stationary_for_the_torsion(n, winding, level) -> None:
    circle = critical_circle(n, winding, level)
    for phase in (0.0, 0.37):
        configuration = circle.configuration(phase)
        result = stationarity(
            configuration.binormals, sign=circle.sign, objective="torsion"
        )
        assert result.residual < 1e-9
        # d mu / dc = -1 / sin(mu) pairs with dPhi/dc = -1 on the torsion rows.
        assert result.multiplier[n : 2 * n].sum() == pytest.approx(
            1.0 / np.sin(circle.torsion_angle)
        )


def test_generic_rings_are_not_stationary() -> None:
    for name in ("generic_k9_oriented", "generic_k8_nonoriented"):
        ring = load_sample(name)
        assert (
            stationarity(ring.binormals, sign=ring.sign, objective="torsion").residual
            > 1e-3
        )
        assert (
            stationarity(ring.binormals, sign=ring.sign, objective="e1").residual > 1e-3
        )


@pytest.mark.parametrize(("n", "winding", "level"), [(11, 5, 1), (12, 4, 1)])
def test_newton_reaches_torsion_saddles(n, winding, level) -> None:
    """Minimisation cannot find the saddles ``m >= 4``; Newton's method can."""

    circle = critical_circle(n, winding, level)
    constraints = Constraints(circle.sign)
    vectors = circle.configuration(0.3).binormals[:-1]
    noise = 1e-2 * np.random.default_rng(6).standard_normal(vectors.shape)
    start = constraints.project(constraints.complete(vectors + noise))
    assert stationarity(start, sign=circle.sign, objective="torsion").residual > 1e-3
    ring = critical_point(start, sign=circle.sign, objective="torsion")
    assert ring.torsion_angle == pytest.approx(circle.torsion_angle, abs=1e-10)
    assert ring.metadata["value"] == pytest.approx(circle.torsion_angle, abs=1e-10)
    assert stationarity(ring.binormals, sign=circle.sign).residual < 1e-9


def test_newton_reaches_bending_critical_points_at_fixed_torsion() -> None:
    sample = load_sample("generic_k9_oriented")
    angle = sample.torsion_angle
    ring = critical_point(sample.binormals, sign=1, objective="e1", torsion_angle=angle)
    assert ring.torsion_angle == pytest.approx(angle, abs=1e-12)
    assert ring.metadata["objective"] == "e1"
    result = stationarity(ring.binormals, sign=1, objective="e1", torsion_angle=angle)
    assert result.residual < 1e-9
