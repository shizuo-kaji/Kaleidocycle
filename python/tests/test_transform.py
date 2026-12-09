"""Tests of the symmetries of closed rings."""

import numpy as np
import pytest

from kaleidocycle.geometry import Kaleidocycle
from kaleidocycle.transform import mirror, reverse


@pytest.mark.parametrize(("n", "sign"), [(9, -1), (9, 1), (10, -1), (10, 1)])
def test_mirror_duality_replaces_mu_by_its_supplement(n: int, sign: int) -> None:
    ring = Kaleidocycle.random(n, sign=sign, seed=4)
    dual = mirror(ring)
    assert dual.sign == sign * (-1) ** n
    assert dual.torsion_angle == pytest.approx(np.pi - ring.torsion_angle)
    assert dual.self_linking == pytest.approx(n / 2 - ring.self_linking)
    np.testing.assert_allclose(mirror(dual).binormals, ring.binormals)


def test_mirror_exchanges_the_extreme_critical_circles() -> None:
    # Gamma_{3,1} (minimum torsion) and Gamma_{N-3,1} (maximum) are mirror duals.
    from kaleidocycle.elliptic import critical_circle

    n = 11
    minimum = Kaleidocycle(critical_circle(n, 3, 1).configuration(0.3).binormals, -1)
    maximum = critical_circle(n, n - 3, 1)
    assert mirror(minimum).torsion_angle == pytest.approx(maximum.torsion_angle)
    assert mirror(minimum).sign == maximum.sign


@pytest.mark.parametrize("sign", [1, -1])
def test_reverse_keeps_the_sign_and_reverses_the_curvatures(sign: int) -> None:
    ring = Kaleidocycle.random(9, sign=sign, seed=2)
    backwards = reverse(ring)
    assert backwards.sign == sign
    assert backwards.torsion_angle == pytest.approx(ring.torsion_angle)
    np.testing.assert_allclose(
        np.sort(np.abs(backwards.curvatures)), np.sort(np.abs(ring.curvatures))
    )
    np.testing.assert_allclose(reverse(backwards).binormals, ring.binormals)
