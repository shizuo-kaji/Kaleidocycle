"""The constraint map of closed kaleidocycles."""

from __future__ import annotations

import numpy as np
import pytest

from kaleidocycle.constraints import Constraints, is_regular, monodromy_sign


def _finite_jacobian(constraints: Constraints, x: np.ndarray) -> np.ndarray:
    step = 1e-6
    columns = []
    for k in range(x.size):
        e = np.zeros_like(x)
        e[k] = step
        columns.append(
            (constraints.equations(x + e) - constraints.equations(x - e)) / (2 * step)
        )
    return np.column_stack(columns)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("free", [True, False])
def test_jacobian_and_hessian_are_exact(sign: int, free: bool) -> None:
    ring = Constraints(sign).random(8, seed=1)
    mu = None if free else float(np.arccos(ring[0] @ ring[1]))
    constraints = Constraints(sign, mu)
    rng = np.random.default_rng(2)
    x = constraints.pack(ring) + 0.1 * rng.standard_normal(24 + int(free))

    jacobian = constraints.jacobian(x)
    np.testing.assert_allclose(jacobian, _finite_jacobian(constraints, x), atol=1e-8)

    stress = rng.standard_normal(2 * 8 + 3)
    step = 1e-6
    finite = np.column_stack(
        [
            (
                constraints.jacobian(x + step * e).T @ stress
                - constraints.jacobian(x - step * e).T @ stress
            )
            / (2 * step)
            for e in np.eye(x.size)
        ]
    )
    hessian = constraints.hessian(stress)
    np.testing.assert_allclose(hessian, hessian.T)
    np.testing.assert_allclose(hessian, finite, atol=1e-7)


@pytest.mark.parametrize("sign", [1, -1])
def test_degrees_of_freedom_modulo_rotations(sign: int) -> None:
    n = 9
    ring = Constraints(sign).random(n, seed=3)
    mu = float(np.arccos(ring[0] @ ring[1]))
    for constraints, dof in (
        (Constraints(sign), n - 5),
        (Constraints(sign, mu), n - 6),
    ):
        x = constraints.pack(ring)
        jacobian = constraints.jacobian(x)
        np.testing.assert_allclose(jacobian @ constraints.rotations(x), 0, atol=1e-12)
        kernel = x.size - np.linalg.matrix_rank(jacobian, tol=1e-9)
        assert kernel - 3 == dof


@pytest.mark.parametrize("sign", [1, -1])
def test_projection_and_random_rings(sign: int) -> None:
    constraints = Constraints(sign)
    ring = constraints.random(10, seed=4)
    assert ring.shape == (11, 3)
    assert constraints.residual(ring) < 1e-12
    np.testing.assert_array_equal(ring[-1], sign * ring[0])
    assert monodromy_sign(ring) == sign
    assert is_regular(ring)

    rng = np.random.default_rng(5)
    moved = ring + 1e-3 * rng.standard_normal(ring.shape)
    moved[-1] = sign * moved[0]
    projected = constraints.project(moved)
    assert constraints.residual(projected) < 1e-13
    assert np.max(np.abs(projected - ring)) < 1e-2

    mu = 1.1
    fixed = Constraints(sign, mu).project(ring)
    cosines = np.einsum("ij,ij->i", fixed[:-1], fixed[1:])
    np.testing.assert_allclose(cosines, np.cos(mu), atol=1e-12)


def test_pack_and_unpack_are_inverse() -> None:
    constraints = Constraints(-1)
    ring = constraints.random(7, seed=6)
    binormals, cosine = constraints.unpack(constraints.pack(ring))
    np.testing.assert_array_equal(binormals, ring)
    assert cosine == pytest.approx(ring[0] @ ring[1])


def test_invalid_input() -> None:
    with pytest.raises(ValueError, match="sign"):
        Constraints(0)
    with pytest.raises(ValueError, match="torsion angle"):
        Constraints(1, np.pi)
    ring = Constraints(1).random(7, seed=7)
    with pytest.raises(ValueError, match="terminal"):
        Constraints(-1).vectors(ring)
    with pytest.raises(ValueError, match="shape"):
        Constraints(1).vectors(ring[:3])
    with pytest.raises(ValueError, match="2N \\+ 3"):
        Constraints(1).hessian(np.zeros(10))


def test_regularity() -> None:
    ring = Constraints(-1).random(8, seed=8)
    assert is_regular(ring)
    folded = ring.copy()
    folded[1] = folded[0]
    assert not is_regular(folded)
