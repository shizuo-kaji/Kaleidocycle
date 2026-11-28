import numpy as np
import pytest

from kaleidocycle.geometry import compute_linking_number
from kaleidocycle.half_twists import analytic_nine_binormals
from kaleidocycle.integrable import framed_polygon_from_binormals
from kaleidocycle.reflected import analytic_acute_eleven_binormals


@pytest.mark.parametrize(
    "oriented, cosine, half_twists", [(False, -0.75, 1), (True, 0.5, 2)]
)
def test_analytic_nine_binormals(
    oriented: bool, cosine: float, half_twists: int
) -> None:
    hinges = analytic_nine_binormals(oriented)
    assert hinges.shape == (10, 3)
    sign = 1 if oriented else -1
    np.testing.assert_allclose(hinges[5:], sign * hinges[4::-1] * [1, 1, -1])
    np.testing.assert_allclose(hinges[-1], sign * hinges[0])
    np.testing.assert_allclose(np.linalg.norm(hinges, axis=1), 1.0, rtol=0, atol=2e-12)
    products = np.sum(hinges[1:] * hinges[:-1], axis=1)
    np.testing.assert_allclose(products, cosine, rtol=0, atol=1e-13)
    edges = np.cross(hinges[:-1], hinges[1:])
    np.testing.assert_allclose(edges.sum(axis=0), 0.0, atol=1e-13)
    assert compute_linking_number(hinges) == pytest.approx(half_twists, abs=1e-8)


def test_acute_eleven_twisted_sign_count() -> None:
    hinges = analytic_acute_eleven_binormals()
    assert hinges.shape == (12, 3)
    np.testing.assert_allclose(hinges[6:], -hinges[5::-1] * [1, 1, -1])
    np.testing.assert_allclose(np.linalg.norm(hinges, axis=1), 1, atol=1e-13, rtol=0)
    np.testing.assert_allclose(np.sum(hinges[:-1] * hinges[1:], axis=1), 7 / 25)
    np.testing.assert_allclose(
        np.cross(hinges[:-1], hinges[1:]).sum(axis=0), 0, atol=1e-13
    )
    polygon = framed_polygon_from_binormals(hinges)
    assert polygon.sign == -1
    np.testing.assert_array_equal(np.sign(polygon.curvatures), [1] * 6 + [-1] * 5)
