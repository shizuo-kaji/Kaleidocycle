"""Motions: the container, the flows X^(j) and the rigid alignment."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from kaleidocycle.animation import Motion
from kaleidocycle.elliptic import critical_circle
from kaleidocycle.geometry import Kaleidocycle

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "kaleidocycles"


def sample(name: str) -> Kaleidocycle:
    data = json.loads((SAMPLES / f"{name}.json").read_text(encoding="utf-8"))
    return Kaleidocycle.from_binormals(data.get("binormals", data.get("hinges")))


@pytest.fixture(scope="module")
def motion() -> Motion:
    ring = Kaleidocycle.random(8, sign=1, seed=1, name="generic")
    return ring.flow(1, np.linspace(0.0, 0.4, 5))


# -- flows ------------------------------------------------------------------


@pytest.mark.parametrize("j", [1, 2])
@pytest.mark.parametrize(("n", "sign", "seed"), [(8, 1, 1), (9, -1, 5)])
def test_flows_move_closed_rings_with_their_invariants(j, n, sign, seed) -> None:
    ring = Kaleidocycle.random(n, sign=sign, seed=seed)
    times = np.linspace(0.0, 0.3, 7)
    motion = ring.flow(j, times)

    assert (len(motion), motion.n, motion.sign, motion.flow) == (7, n, sign, j)
    np.testing.assert_allclose(motion.times, times)
    np.testing.assert_allclose(motion.binormals[0], ring.binormals, atol=1e-10)
    assert np.max(motion.residuals) < 1e-8
    assert all(isinstance(frame, Kaleidocycle) for frame in motion)
    np.testing.assert_allclose(motion.torsion_angles, ring.torsion_angle, atol=1e-10)
    assert np.max(np.ptp(motion.hamiltonians(3), axis=0)) < 1e-8
    assert np.max(np.ptp(motion.curvatures, axis=0)) > 1e-3


def test_a_flow_on_a_critical_circle_only_moves_the_phase() -> None:
    circle = critical_circle(9, 3, 1)
    ring = Kaleidocycle.from_binormals(circle.configuration(0.3).binormals)
    times = np.linspace(0.0, 0.5, 11)
    motion = ring.flow(1, times)

    def misfit(x: np.ndarray, curvatures: np.ndarray) -> np.ndarray:
        return circle.configuration(x[0]).curvatures - curvatures

    phases, phase = [], 0.3
    for curvatures in motion.curvatures:
        fit = least_squares(misfit, phase, args=(curvatures,), xtol=1e-15, gtol=1e-15)
        assert np.max(np.abs(fit.fun)) < 1e-9
        phase = float(fit.x[0])
        phases.append(phase)
    speeds = np.diff(phases) / np.diff(times)
    assert abs(speeds[0]) > 1e-3
    np.testing.assert_allclose(speeds, speeds[0], rtol=1e-6)


# -- the container ----------------------------------------------------------


def test_frames_and_series(motion) -> None:
    frames, n = len(motion), motion.n
    assert motion.vertices.shape == (frames, n + 1, 3)
    assert motion.curvatures.shape == (frames, n)
    assert motion.torsion_angles.shape == motion.residuals.shape == (frames,)
    assert motion.hamiltonians().shape == (frames, 2)

    edges = np.linalg.norm(np.diff(motion.vertices, axis=1), axis=2)
    np.testing.assert_allclose(edges, 1.0, atol=1e-12)
    np.testing.assert_allclose(motion.vertices[:, -1], 0.0, atol=1e-8)
    np.testing.assert_allclose(motion[2].curvatures, motion.curvatures[2])
    np.testing.assert_array_equal(motion[-1].binormals, motion.binormals[-1])
    assert motion[-1].name == "generic"


def test_slices_keep_times_and_flow(motion) -> None:
    part = motion[1:4]
    assert isinstance(part, Motion)
    assert (len(part), part.flow, part.name) == (3, motion.flow, motion.name)
    np.testing.assert_array_equal(part.times, motion.times[1:4])
    np.testing.assert_array_equal(part.binormals, motion.binormals[1:4])


def test_from_rings_and_default_times(motion) -> None:
    rings = list(motion)
    again = Motion.from_rings(rings)
    assert again.sign == motion.sign and again.flow is None
    np.testing.assert_array_equal(again.binormals, motion.binormals)
    np.testing.assert_array_equal(again.times, np.arange(len(motion)))
    with pytest.raises(ValueError, match="same sign"):
        Motion.from_rings([rings[0], sample("principal_k9_minimum")])
    with pytest.raises(ValueError, match="at least one"):
        Motion.from_rings([])


def test_motion_is_immutable(motion) -> None:
    with pytest.raises(ValueError):
        motion.binormals[0, 0, 0] = 2.0
    with pytest.raises(ValueError):
        motion.times[0] = 2.0


def test_invalid_motions_are_rejected(motion) -> None:
    frames = motion.binormals
    with pytest.raises(ValueError, match="sign must be"):
        Motion(frames, 0)
    with pytest.raises(ValueError, match="terminal"):
        Motion(frames, -1)
    with pytest.raises(ValueError, match="shape"):
        Motion(frames[0], 1)
    with pytest.raises(ValueError, match="one time per frame"):
        Motion(frames, 1, times=[0.0, 1.0])


def test_repr(motion) -> None:
    assert repr(motion) == "Motion('generic', frames=5, n=8, sign=1, flow=1)"


# -- alignment --------------------------------------------------------------


def test_aligned_removes_rotations_of_the_frames(motion) -> None:
    rotations = Rotation.random(len(motion), random_state=1).as_matrix()
    turned = np.einsum("fij,fnj->fni", rotations, motion.binormals)
    rotated = Motion(turned, motion.sign, times=motion.times)

    expected = motion.aligned().binormals @ rotations[0].T
    np.testing.assert_allclose(rotated.aligned().binormals, expected, atol=1e-10)
    np.testing.assert_allclose(motion.aligned().binormals[0], motion.binormals[0])


def test_aligned_handles_a_planar_centre_line() -> None:
    """The cross-covariance of a planar centre line is singular."""

    ring = sample("analytic_k10_transverse_contact")
    rng = np.random.default_rng(0)
    for _ in range(20):
        rotation = Rotation.random(random_state=rng).as_matrix()
        turned = ring.with_binormals(ring.binormals @ rotation.T)
        aligned = Motion.from_rings([ring, turned]).aligned()
        np.testing.assert_allclose(aligned.binormals[1], ring.binormals, atol=1e-8)
