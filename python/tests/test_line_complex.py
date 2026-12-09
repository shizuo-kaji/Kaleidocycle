"""Tests for the height vector and the line complex of a critical ring."""

from __future__ import annotations

import numpy as np
import pytest

from kaleidocycle.constraints import Constraints
from kaleidocycle.elliptic import closed_elliptic_family, principal_family
from kaleidocycle.integrable import framed_polygon_from_binormals
from kaleidocycle.line_complex import (
    critical_wrench,
    height_vector,
    hinge_line_complex,
    hinge_plucker_matrix,
    kinematic_residuals,
    kirchhoff_constant,
)

CRITICAL = [(7, 3, 1), (8, 3, 1), (9, 3, 1), (11, 5, 2), (12, 4, 1), (15, 5, 2)]


PHASE = 0.37


def _critical(n_hinges: int, winding: int, level: int):
    family = closed_elliptic_family(n_hinges, winding=winding, level=level)
    return family, family.configuration(PHASE)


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


@pytest.mark.parametrize("n_hinges,winding,level", CRITICAL)
def test_kinematic_identities(n_hinges: int, winding: int, level: int) -> None:
    _, configuration = _critical(n_hinges, winding, level)
    first, second = kinematic_residuals(configuration)
    assert first.shape == (n_hinges - 1, 3)
    assert np.max(np.abs(first)) < 1e-11
    assert np.max(np.abs(second)) < 1e-11


@pytest.mark.parametrize("n_hinges", [8, 9, 11])
def test_kinematic_identities_off_the_critical_locus(n_hinges: int) -> None:
    first, second = kinematic_residuals(_noncritical(n_hinges))
    assert np.max(np.abs(first)) < 1e-9
    assert np.max(np.abs(second)) < 1e-9


@pytest.mark.parametrize("n_hinges,winding,level", CRITICAL)
def test_curvature_is_a_height_function(
    n_hinges: int, winding: int, level: int
) -> None:
    family, configuration = _critical(n_hinges, winding, level)
    vector, residual = height_vector(configuration)
    assert residual < 1e-10

    cosine = family.torsion_cosine
    sine = np.sqrt(1.0 - cosine**2)
    kappa = configuration.curvatures
    # The closing relation lambda = 2c + E2 / N.
    stationary = family.stationary(PHASE)
    assert abs(stationary.axial_advance(family.torsion_angle)) < 1e-10 * n_hinges
    multiplier = stationary.multiplier

    # s <V, T[n]> = lambda - 2c - kappa[n] kappa[n+1] / 2
    kappa_next = np.append(kappa[1:], family.sign * kappa[0])
    tangent_height = sine * configuration.tangents @ vector
    expected = multiplier - 2.0 * cosine - kappa * kappa_next / 2.0
    assert np.max(np.abs(tangent_height - expected)) < 1e-10


@pytest.mark.parametrize("n_hinges,winding,level", CRITICAL)
def test_hinge_lines_of_a_critical_ring_lie_in_a_complex(
    n_hinges: int, winding: int, level: int
) -> None:
    family, configuration = _critical(n_hinges, winding, level)
    plucker = hinge_plucker_matrix(configuration)
    assert plucker.shape == (n_hinges, 6)

    result = hinge_line_complex(configuration)
    assert result.rank == 5
    assert result.is_critical
    assert result.singular_values[4] > 1e-2
    assert result.singular_values[5] < 1e-11
    assert result.residual < 1e-11

    # The closed formula for the self-stress spans the same line.
    vector, _ = height_vector(configuration)
    constants = kirchhoff_constant(configuration, vector)
    assert np.max(np.abs(constants - constants[0])) < 1e-10
    moment, force = critical_wrench(configuration)
    assert np.max(np.abs(plucker @ np.concatenate((moment, force)))) < 1e-10
    formula = np.concatenate((moment, force))
    formula /= np.linalg.norm(formula)
    numerical = np.concatenate((result.moment, result.force))
    assert abs(abs(formula @ numerical) - 1.0) < 1e-10


@pytest.mark.parametrize("n_hinges", [8, 9, 11])
def test_generic_hinge_lines_span_all_twists(n_hinges: int) -> None:
    configuration = _noncritical(n_hinges)
    assert np.max(np.abs(configuration.closure_residual)) < 1e-9

    result = hinge_line_complex(configuration)
    assert result.rank == 6
    assert not result.is_critical
    assert result.singular_values[5] > 1e-2
    _, residual = height_vector(configuration)
    assert residual > 1e-3


@pytest.mark.parametrize("n_hinges,winding,level", CRITICAL)
def test_multiplier_is_the_stationary_angular_velocity(
    n_hinges: int, winding: int, level: int
) -> None:
    family, configuration = _critical(n_hinges, winding, level)
    vector, _ = height_vector(configuration)
    sine_squared = 1.0 - family.torsion_cosine**2
    velocity = family.stationary(PHASE).angular_velocity(configuration)
    assert velocity.shape == (n_hinges, 3)
    assert np.max(np.abs(velocity + sine_squared * vector)) < 1e-9
