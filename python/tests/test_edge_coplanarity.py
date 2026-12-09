import numpy as np
import pytest
from scipy.special import ellipj

from kaleidocycle.elliptic import closed_elliptic_family, elliptic_family


def triple_product(family, phase, d):
    ring = family.configuration(phase)
    return np.cross(ring.tangents[0], ring.tangents[d]) @ (
        ring.vertices[d] - ring.vertices[0]
    )


@pytest.mark.parametrize("d", [2, 3, 5, 9])
def test_coplanarity_polynomial_reproduces_unclosed_chain(d):
    family = elliptic_family(11, 5, 0.76)
    poly = family.edge_coplanarity_polynomial(d)
    k2 = family.modulus**2
    shift = (d + 1) * family.step / 2
    offsets = [(d - 1) * family.step / 2, shift]
    weights = k2 * ellipj(offsets, k2)[0] ** 2
    for phase in np.linspace(-1.2, 5.6, 11):
        x = ellipj(phase + shift, k2)[0] ** 2
        denominator = np.prod(1 - weights * x)
        assert poly(x) == pytest.approx(
            denominator * triple_product(family, phase, d), abs=2e-13
        )


def test_candidates_match_proved_fivefoil_example():
    family = closed_elliptic_family(11, 5, 2)
    d = 3
    poly = family.edge_coplanarity_polynomial(d)
    np.testing.assert_allclose(
        poly.coef, [-0.5210994235, 1.030980804, -0.4276087921], atol=1e-9
    )
    phases = family.coplanar_edge_phases(d)
    assert len(phases) == 2
    assert 0 <= phases[0] < phases[1] < 2 * family.quarter_period
    for u in phases:
        x = ellipj(u + (d + 1) * family.step / 2, family.modulus**2)[0] ** 2
        assert abs(x - 0.721123) < 2e-6
        assert abs(triple_product(family, u, d)) < 1e-11
    assert family.coplanar_edge_phases(5).size == 0


def test_coplanarity_repeated_edges_and_invalid_domains():
    primitive = closed_elliptic_family(7, 3, 1)
    repeated = elliptic_family(21, 9, primitive.modulus)
    with pytest.raises(ValueError, match="numerically zero"):
        repeated.coplanar_edge_phases(7)
    with pytest.raises(ValueError, match="offset"):
        primitive.edge_coplanarity_polynomial(1)
    with pytest.raises(ValueError, match="winding"):
        elliptic_family(10, 5, 0.5).edge_coplanarity_polynomial(3)
    with pytest.raises(ValueError, match="tol"):
        primitive.coplanar_edge_phases(3, tol=0)
