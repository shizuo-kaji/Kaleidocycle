"""Tests for the list of critical circles and for rings with six hinges."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import ellipk

from kaleidocycle.constraints import Constraints
from kaleidocycle.elliptic import (
    CriticalCircle,
    EllipticFamily,
    closing_moduli,
    critical_circle,
    critical_circles,
    elliptic_family,
    principal_family,
    right_angle_family,
    torsion_hessian,
    torsion_limit_modulus,
)
from kaleidocycle.integrable import (
    curvature_weights,
    first_hamiltonian,
    framed_polygon_from_binormals,
    hierarchy_field,
)
from kaleidocycle.line_complex import hinge_line_complex
from kaleidocycle.stationary import quadratic_inertia


def _indices(circles: tuple[CriticalCircle, ...]) -> list[tuple[int, int]]:
    return [(circle.winding, circle.level) for circle in circles]


def _monodromy_angle(family: EllipticFamily, phase: float) -> float:
    """Angle in ``(-pi, pi]`` of ``F[N] H_sigma^-1`` (``F[0] = I``) about ``-V``.

    ``-V / (2N)`` is the multiplier vector, which the rotation fixes.
    """

    chain = family.configuration(phase)
    rotation = chain.frames[-1] @ np.diag([1.0, family.sign, family.sign])
    axis = -family.stationary(phase).axis(chain).vector
    unit = axis / np.linalg.norm(axis)
    np.testing.assert_allclose(rotation @ unit, unit, atol=1e-9)
    first = np.cross(unit, np.eye(3)[np.argmin(np.abs(unit))])
    first /= np.linalg.norm(first)
    image = rotation @ first
    return float(np.arctan2(unit @ np.cross(first, image), first @ image))


def test_census_lists_the_pairs_of_the_theorem() -> None:
    for n_hinges in range(3, 6):
        assert critical_circles(n_hinges) == ()
    assert _indices(critical_circles(6)) == [(3, 1)]
    # The examples following the theorem.
    assert _indices(critical_circles(7, sign=-1)) == [(3, 1)]
    assert _indices(critical_circles(7, sign=1)) == [(4, 1)]
    assert _indices(critical_circles(8, sign=-1)) == [(3, 1), (5, 1)]
    assert _indices(critical_circles(8, sign=1)) == [(4, 1)]
    assert critical_circles(8, sign=1)[0].kind == "right"
    for n_hinges in range(6, 30):
        expected = [
            (m, j)
            for m in range(3, n_hinges - 2)
            for j in range(1, n_hinges)
            if 2 * j < min(m, n_hinges - m)
        ]
        circles = critical_circles(n_hinges)
        assert _indices(circles) == expected
        for sign in (1, -1):
            selected = critical_circles(n_hinges, sign=sign)
            assert all(circle.sign == sign for circle in selected)
            assert all((-1) ** circle.winding == sign for circle in selected)
        assert len(critical_circles(n_hinges, sign=1)) + len(
            critical_circles(n_hinges, sign=-1)
        ) == len(circles)
    with pytest.raises(ValueError):
        critical_circle(9, 2)
    with pytest.raises(ValueError):
        critical_circle(9, 7)
    with pytest.raises(ValueError):
        critical_circle(9, 3, 2)
    with pytest.raises(ValueError):
        critical_circles(9, sign=0)


@pytest.mark.parametrize("n_hinges", range(6, 13))
def test_every_circle_is_closed_and_critical_with_the_predicted_index(
    n_hinges: int,
) -> None:
    for circle in critical_circles(n_hinges):
        m = circle.winding
        assert circle.sign == (-1) ** m
        for phase in (0.0, 0.37):
            ring = circle.configuration(phase)
            assert np.linalg.norm(ring.closure_residual) < 1e-11
            assert np.linalg.norm(ring.monodromy_residual) < 1e-11
            stationary = circle.stationary(phase)
            np.testing.assert_array_equal(stationary.curvatures, ring.curvatures)
            assert np.max(np.abs(stationary.residual)) < 1e-11
        hessian = torsion_hessian(ring.binormals, sign=circle.sign)
        assert hessian.stationarity_residual < 1e-10
        assert hessian.inertia == circle.inertia == (n_hinges - m - 3, m - 3, 1)
        # Acute, right or obtuse according to m against N/2.
        cosine = np.cos(circle.torsion_angle)
        if circle.kind == "acute":
            assert 2 * m < n_hinges and cosine > 1e-6
        elif circle.kind == "right":
            assert 2 * m == n_hinges and abs(cosine) < 1e-12
        else:
            assert 2 * m > n_hinges and cosine < -1e-6


@pytest.mark.parametrize("n_hinges", [7, 10, 11, 12])
def test_mirror_duality_exchanges_the_circles(n_hinges: int) -> None:
    phase = 0.37
    for circle in critical_circles(n_hinges):
        dual = critical_circle(n_hinges, *circle.mirror)
        assert dual.mirror == (circle.winding, circle.level)
        assert dual.torsion_angle == pytest.approx(np.pi - circle.torsion_angle)
        assert dual.family.modulus == pytest.approx(circle.family.modulus)
        assert dual.family.multiplier == pytest.approx(-circle.family.multiplier)
        assert dual.inertia[:2] == circle.inertia[1::-1]
        # B[n] -> (-1)^n B[n] carries the ring at phase omega to the ring of
        # the mirror circle at phase -omega.
        binormals = circle.configuration(phase).binormals
        mirrored = binormals * ((-1.0) ** np.arange(n_hinges + 1))[:, None]
        image = framed_polygon_from_binormals(mirrored, sign=dual.sign)
        assert image.torsion_angle == pytest.approx(dual.torsion_angle)
        np.testing.assert_allclose(
            image.curvatures, dual.family.curvatures(-phase), atol=1e-9
        )


def test_the_level_is_the_number_of_turns_about_the_axis() -> None:
    for n_hinges in range(6, 21):
        for circle in critical_circles(n_hinges):
            for phase in (0.0, 0.9):
                stationary = circle.stationary(phase)
                angles = stationary.axial_angles(circle.torsion_angle)
                assert np.all(angles > 0.0) and np.all(angles < np.pi)
                turns = -circle.family.closing_angle(phase) / (2.0 * np.pi)
                assert turns == pytest.approx(circle.level, abs=1e-9)
                # The same count from the axis of the reconstructed ring.
                axis = stationary.axis(circle.configuration(phase))
                np.testing.assert_allclose(axis.angles, angles, atol=1e-9)
                assert axis.turns == pytest.approx(circle.level, abs=1e-9)


@pytest.mark.parametrize("n_hinges", range(7, 16))
def test_regular_extrema_form_one_circle_each(n_hinges: int) -> None:
    circles = critical_circles(n_hinges)
    minima = [circle for circle in circles if circle.inertia[1] == 0]
    maxima = [circle for circle in circles if circle.inertia[0] == 0]
    assert _indices(minima) == [(3, 1)]
    assert _indices(maxima) == [(n_hinges - 3, 1)]
    assert minima[0].is_local_minimum and maxima[0].is_local_maximum
    assert [circle for circle in circles if circle.is_local_minimum] == minima
    assert [circle for circle in circles if circle.is_local_maximum] == maxima
    # The minimum is anti-oriented; the maximum is its mirror image.
    assert minima[0].sign == -1
    assert maxima[0].sign == (-1) ** (n_hinges + 1)
    assert minima[0].mirror == (n_hinges - 3, 1)
    assert minima[0].family == principal_family(n_hinges)
    # The principal circle has the smallest torsion angle of all circles.
    angles = [circle.torsion_angle for circle in circles]
    assert np.argmin(angles) == circles.index(minima[0])
    assert np.argmax(angles) == circles.index(maxima[0])


@pytest.mark.parametrize(("n_hinges", "winding"), [(7, 3), (9, 4), (11, 5), (13, 6)])
def test_closing_angle_has_a_closed_form(n_hinges: int, winding: int) -> None:
    upper = torsion_limit_modulus(
        n_hinges, winding, torsion_angle=np.arccos(1.0 - 1e-8)
    )
    moduli = np.linspace(1e-4, upper, 60)
    lifts = []
    for modulus in moduli:
        family = elliptic_family(n_hinges, winding, modulus)
        lift = family.closing_angle(0.2)
        # It lifts the rotation angle of the frame monodromy defect ...
        assert np.exp(1j * lift) == pytest.approx(
            np.exp(1j * _monodromy_angle(family, 0.2)), abs=1e-8
        )
        # ... and does not depend on the phase.
        assert family.closing_angle(1.1) == pytest.approx(lift, abs=1e-9)
        lifts.append(lift)
    assert np.all(np.diff(lifts) < 0.0)
    assert abs(lifts[0]) < 1e-2
    assert lifts[-1] == pytest.approx(-winding * np.pi, abs=1e-3)
    roots = closing_moduli(n_hinges, winding)
    assert len(roots) == (winding - 1) // 2
    for level, modulus in enumerate(roots, start=1):
        family = elliptic_family(n_hinges, winding, modulus)
        assert family.closing_angle() == pytest.approx(-2.0 * np.pi * level, abs=1e-12)
        assert abs(_monodromy_angle(family, 0.0)) < 1e-10


@pytest.mark.parametrize(
    ("n_hinges", "winding", "modulus"),
    [(7, 1, 0.4), (7, 2, 0.7), (7, 3, 0.6), (9, 4, 0.2), (12, 5, 0.85), (13, 6, 0.5)],
)
def test_restricted_jacobi_inertia(n_hinges: int, winding: int, modulus: float) -> None:
    family = elliptic_family(n_hinges, winding, modulus)
    fraction = 0.137
    stationary = family.stationary(fraction * 2.0 * family.quarter_period)
    kappa, sign = stationary.curvatures, family.sign
    assert stationary.restricted_inertia() == (
        winding - 1,
        n_hinges - winding - 1,
        1,
    )
    jacobi = stationary.jacobi_operator()
    assert quadratic_inertia(jacobi) == (winding, n_hinges - winding - 1, 1)
    # The radical is spanned by the first mKdV field.
    gradient = kappa / (2.0 * curvature_weights(kappa))
    first_field = hierarchy_field(kappa, 1, sign=sign)
    assert np.linalg.norm(jacobi @ first_field) < 1e-11 * np.linalg.norm(first_field)
    assert abs(gradient @ first_field) < 1e-12
    # Along the family at a fixed phase fraction, Jac kappa' = lambda' grad E1
    # and E1 increases with the modulus.
    step = 1e-6
    upper = elliptic_family(n_hinges, winding, modulus + step)
    lower = elliptic_family(n_hinges, winding, modulus - step)
    kappa_upper = upper.curvatures(fraction * 2.0 * upper.quarter_period)
    kappa_lower = lower.curvatures(fraction * 2.0 * lower.quarter_period)
    derivative = (kappa_upper - kappa_lower) / (2.0 * step)
    multiplier_rate = (upper.multiplier - lower.multiplier) / (2.0 * step)
    np.testing.assert_allclose(
        jacobi @ derivative, multiplier_rate * gradient, atol=1e-6
    )
    energy_rate = (first_hamiltonian(kappa_upper) - first_hamiltonian(kappa_lower)) / (
        2.0 * step
    )
    assert energy_rate > 0.0
    assert gradient @ derivative == pytest.approx(energy_rate, rel=1e-6)


@pytest.mark.parametrize(("n_hinges", "level"), [(6, 1), (8, 1), (10, 2), (12, 1)])
def test_restricted_jacobi_inertia_at_right_angle(n_hinges: int, level: int) -> None:
    family = right_angle_family(n_hinges, level)
    half = n_hinges // 2
    assert family.stationary(0.4).restricted_inertia() == (half - 1, half - 1, 1)


# ---------------------------------------------------------------------------
# Six hinges
# ---------------------------------------------------------------------------


def _random_rings(sign: int, trials: int, seed: int, cosine: float | None = None):
    """Closed six-hinge rings reached by projection from random hinges."""

    rng = np.random.default_rng(seed)
    angle = None if cosine is None else float(np.arccos(cosine))
    constraints = Constraints(sign, torsion_angle=angle)
    rings, failures = [], 0
    for _ in range(trials):
        start = rng.standard_normal((6, 3))
        start /= np.linalg.norm(start, axis=1)[:, None]
        try:
            rings.append(
                constraints.project(
                    constraints.complete(start), tol=1e-12, max_iter=200
                )
            )
        except RuntimeError:
            failures += 1
    return rings, failures


def _fold(binormals: np.ndarray, sign: int) -> float:
    """``min |B[n-1] x B[n+1]|``; it vanishes exactly at a fold."""

    extended = np.vstack((sign * binormals[-2:-1], binormals))
    return float(np.min(np.linalg.norm(np.cross(extended[:-2], extended[2:]), axis=1)))


def test_six_hinge_circle_is_the_classical_kaleidocycle() -> None:
    (circle,) = critical_circles(6)
    assert (circle.winding, circle.level, circle.sign) == (3, 1, -1)
    assert circle.kind == "right"
    assert circle.torsion_angle == pytest.approx(np.pi / 2, abs=1e-12)
    assert circle.inertia == (0, 0, 1)
    family = circle.family
    assert family == right_angle_family(6, 1)
    assert family.modulus == pytest.approx(np.sqrt(3.0) / 2.0)
    assert family.step == pytest.approx(ellipk(0.75))
    assert family.multiplier == pytest.approx(0.0, abs=1e-12)
    phases = np.linspace(0.0, family.phase_period, 49)
    polar = []
    for phase in phases:
        kappa = family.curvatures(phase)
        np.testing.assert_allclose(kappa[2:], -kappa[:-2], atol=1e-12)
        weights = curvature_weights(kappa)
        assert weights[0] * weights[1] == pytest.approx(4.0)
        cosines = (4.0 - kappa[:2] ** 2) / (4.0 + kappa[:2] ** 2)
        assert (1.0 + cosines[0]) * (1.0 + cosines[1]) == pytest.approx(1.0)
        ring = family.configuration(phase)
        assert np.linalg.norm(ring.closure_residual) < 1e-11
        assert np.linalg.norm(ring.monodromy_residual) < 1e-11
        # The first mKdV field never vanishes and is tangent to the circle.
        field = hierarchy_field(kappa, 1, sign=-1)
        assert np.linalg.norm(field) > 1.0
        np.testing.assert_allclose(field[2:], -field[:-2], atol=1e-12)
        assert (
            abs(kappa[0] * field[0] * weights[1] + weights[0] * kappa[1] * field[1])
            < 1e-11
        )
        polar.append(np.arctan2(kappa[1], kappa[0]))
    # One period of the phase runs once around the oval D[0] D[1] = 4.
    winding = np.unwrap(polar)
    assert abs(winding[-1] - winding[0]) == pytest.approx(2.0 * np.pi, abs=1e-9)


def test_every_closed_anti_oriented_six_ring_is_on_the_circle() -> None:
    rings, failures = _random_rings(-1, trials=40, seed=5)
    assert failures == 0
    for binormals in rings:
        cosines = np.einsum("ij,ij->i", binormals[:-1], binormals[1:])
        np.testing.assert_allclose(cosines, 0.0, atol=1e-9)
        assert _fold(binormals, -1) > 1e-3
        ring = framed_polygon_from_binormals(binormals, sign=-1)
        kappa = ring.curvatures
        np.testing.assert_allclose(kappa[2:], -kappa[:-2], atol=1e-8)
        weights = curvature_weights(kappa)
        assert weights[0] * weights[1] == pytest.approx(4.0, abs=1e-8)
        # The ring is critical: the constraints lose one rank, leaving the
        # three rotations and one motion, and the hinges lie in a complex.
        fixed = Constraints(-1, torsion_angle=ring.torsion_angle)
        singular = np.linalg.svd(
            fixed.jacobian(fixed.pack(binormals)), compute_uv=False
        )
        assert int(np.sum(singular > 1e-8 * singular[0])) == 2 * 6 + 2
        assert hinge_line_complex(ring).rank == 5


@pytest.mark.parametrize("cosine", [0.4, 0.05, -0.3])
def test_six_hinges_do_not_close_at_other_angles(cosine: float) -> None:
    rings, failures = _random_rings(-1, trials=8, seed=11, cosine=cosine)
    assert rings == [] and failures == 8


def test_closed_oriented_six_rings_are_folded() -> None:
    rings, _ = _random_rings(1, trials=40, seed=5)
    assert len(rings) > 20
    for binormals in rings:
        assert _fold(binormals, 1) < 1e-6
