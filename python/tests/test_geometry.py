"""The ``Kaleidocycle`` class and the geometric helpers."""

from __future__ import annotations

import numpy as np
import pytest

from kaleidocycle.geometry import (
    Kaleidocycle,
    binormals_to_tangents,
    binormals_to_vertices,
    self_linking,
    tangents_to_vertices,
    torsion_cosines,
    twist,
    vertices_to_binormals,
    writhe,
)
from kaleidocycle.samples import load_sample


@pytest.fixture(params=[1, -1], ids=["oriented", "anti-oriented"])
def ring(request: pytest.FixtureRequest) -> Kaleidocycle:
    return Kaleidocycle.random(9, sign=request.param, seed=11, name="ring")


def _distances(points: np.ndarray) -> np.ndarray:
    return np.linalg.norm(points[:, None] - points[None], axis=-1)


def test_coordinates_of_a_ring(ring: Kaleidocycle) -> None:
    n = ring.n
    assert ring.binormals.shape == (n + 1, 3)
    np.testing.assert_array_equal(ring.binormals[-1], ring.sign * ring.binormals[0])
    np.testing.assert_allclose(ring.curvatures, 2 * np.tan(ring.angles / 2))
    np.testing.assert_allclose(
        torsion_cosines(ring.binormals), np.cos(ring.torsion_angle), atol=1e-12
    )
    np.testing.assert_allclose(np.linalg.norm(ring.tangents, axis=1), 1.0)
    np.testing.assert_allclose(ring.tangents, binormals_to_tangents(ring.binormals))
    np.testing.assert_allclose(
        np.einsum("ij,ij->i", ring.normals, ring.tangents), 0, atol=1e-12
    )
    vertices = ring.vertices
    np.testing.assert_allclose(vertices[0], 0.0)
    np.testing.assert_allclose(vertices[-1], 0.0, atol=1e-10)
    np.testing.assert_allclose(np.diff(vertices, axis=0), ring.tangents)
    np.testing.assert_allclose(tangents_to_vertices(ring.tangents), vertices)


def test_rings_are_immutable(ring: Kaleidocycle) -> None:
    with pytest.raises(ValueError):
        ring.binormals[0, 0] = 1.0
    with pytest.raises(TypeError):
        ring.metadata["key"] = "value"


def test_constructors_agree(ring: Kaleidocycle) -> None:
    inferred = Kaleidocycle.from_binormals(ring.binormals)
    assert inferred.sign == ring.sign

    rebuilt = Kaleidocycle.from_curvatures(
        ring.curvatures, ring.torsion_angle, sign=ring.sign
    )
    np.testing.assert_allclose(rebuilt.curvatures, ring.curvatures, atol=1e-10)
    np.testing.assert_allclose(
        _distances(rebuilt.vertices), _distances(ring.vertices), atol=1e-10
    )

    traced = Kaleidocycle.from_vertices(ring.vertices)
    assert traced.sign == ring.sign
    np.testing.assert_allclose(traced.vertices, ring.vertices, atol=1e-10)
    np.testing.assert_allclose(np.abs(traced.curvatures), np.abs(ring.curvatures))


def test_construction_is_validated() -> None:
    ring = Kaleidocycle.random(8, sign=-1, seed=12)
    with pytest.raises(ValueError, match="sign"):
        Kaleidocycle(ring.binormals, 1)
    opened = ring.binormals.copy()
    opened[3] = opened[2] + 0.1
    opened[3] /= np.linalg.norm(opened[3])
    with pytest.raises(ValueError, match="closed"):
        Kaleidocycle(opened, -1)
    straight = load_sample("classic_k6_right_angle").vertices
    with pytest.raises(ValueError, match="corner normals"):
        vertices_to_binormals(straight)


def test_topological_invariants() -> None:
    for name, half_twists in (
        ("classic_k6_right_angle", 3),
        ("principal_k9_minimum", 3),
        ("analytic_k10_transverse_contact", 7),
        ("unknot_k9_oriented_2_half_twist", 2),
    ):
        sample = load_sample(name)
        assert 2 * sample.self_linking == pytest.approx(half_twists, abs=1e-6)
        assert sample.twist == pytest.approx(
            sample.n * sample.torsion_angle / (2 * np.pi)
        )
        assert sample.self_linking == pytest.approx(self_linking(sample.binormals))
        assert sample.twist == pytest.approx(twist(sample.binormals))
        assert sample.writhe == pytest.approx(
            writhe(binormals_to_vertices(sample.binormals))
        )


def test_writhe_is_odd_under_reflection(ring: Kaleidocycle) -> None:
    vertices = ring.vertices
    assert writhe(vertices * [1, 1, -1]) == pytest.approx(-writhe(vertices))
    planar = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 0]], float)
    assert writhe(planar) == pytest.approx(0.0)


def test_flows_keep_the_ring_closed(ring: Kaleidocycle) -> None:
    times = np.linspace(0.0, 0.5, 6)
    motion = ring.flow(1, times)
    assert motion.binormals.shape == (6, ring.n + 1, 3)
    np.testing.assert_allclose(motion.times, times)
    for binormals in motion.binormals:
        moved = ring.with_binormals(binormals)
        assert moved.torsion_angle == pytest.approx(ring.torsion_angle, abs=1e-8)
        assert moved.self_linking == pytest.approx(ring.self_linking, abs=1e-6)
    if ring.sign == 1:
        with pytest.raises(ValueError):
            ring.flow(-1, times)
    else:
        assert ring.flow(-1, times).binormals.shape == (6, ring.n + 1, 3)


def test_representation_names_the_ring(ring: Kaleidocycle) -> None:
    text = repr(ring)
    assert "'ring'" in text and "n=9" in text and f"sign={ring.sign}" in text
