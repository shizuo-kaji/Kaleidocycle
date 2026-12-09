"""Tests of the plain-text report."""

import pytest

from kaleidocycle.samples import load_sample


def test_report_lists_the_data_and_invariants_of_a_ring() -> None:
    ring = load_sample("principal_k9_minimum")
    report = ring.report()
    assert report.splitlines()[0] == "Kaleidocycle principal_k9_minimum"
    assert "Hinges N: 9 (anti-oriented, sign -1)" in report
    assert "Self-linking SL = Tw + Wr: 1.500000" in report
    assert "Bending energy E1" in report


@pytest.mark.parametrize(
    ("name", "half_twists"),
    [
        ("classic_k6_right_angle", 3),
        ("analytic_k10_transverse_contact", 7),
        ("unknot_k9_oriented_2_half_twist", 2),
    ],
)
def test_self_linking_counts_the_half_twists_of_the_strip(
    name: str, half_twists: int
) -> None:
    # The twist is that of the given binormals: binormals recomputed from the
    # centre line are defined only up to sign and lose half-twists.
    ring = load_sample(name)
    assert 2 * ring.self_linking == pytest.approx(half_twists, abs=1e-9)
    assert f"{half_twists / 2:.6f}" in ring.report()
