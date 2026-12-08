"""Check the list of critical circles and the six-hinge theorem numerically.

For every ``N`` in the requested range the script lists the circles
``Gamma_{m,j}`` (``3 <= m <= N - 3``, ``1 <= j < min(m, N - m) / 2``) and
checks, on each of them,

* closure and the frame monodromy,
* torsion criticality and the Hessian inertia ``(N - m - 3, m - 3, 1)``,
* that the centre line turns ``j`` times about its axis,
* ``<V, A> = N`` for the axis ``V`` and the vector area ``A``, and
* that the positive flows are the multiples ``beta[j] X^(1)`` of the first.

It then projects random hinge directions with six hinges onto the closed
design space.  Anti-oriented rings are found only at the right angle, on the
circle ``kappa[n+2] = -kappa[n]``, ``D[0] D[1] = 4``; at other torsion angles
the projection does not converge, and oriented rings come out folded.

All checks use double precision and are illustrations, not proofs.
"""

from __future__ import annotations

import argparse

import numpy as np

from kaleidocycle import (
    critical_circles,
    curvature_weights,
    flow_proportionality,
    framed_polygon_from_binormals,
    mkdv_hierarchy_field,
    project_to_design_space,
    stationary_axis,
    stationary_invariant,
    torsion_hessian,
    vector_area,
)


def check_circles(n_hinges: int, phase: float = 0.37) -> bool:
    """Print one line per circle with ``n_hinges`` hinges; return success."""

    success = True
    for circle in critical_circles(n_hinges):
        ring = circle.configuration(phase)
        lam, sign = circle.family.multiplier, circle.sign
        closure = max(
            np.linalg.norm(ring.closure_residual),
            np.linalg.norm(ring.monodromy_residual),
        )
        hessian = torsion_hessian(ring.binormals, sign=sign)
        turns = -circle.family.closing_angle_lift(phase) / (2.0 * np.pi)
        pairing = stationary_axis(ring, lam).axis @ vector_area(ring)
        kappa = ring.curvatures
        beta = flow_proportionality(lam, stationary_invariant(kappa, lam, sign=sign), 4)
        first_field = mkdv_hierarchy_field(kappa, 1, sign=sign)
        flows = max(
            np.max(
                np.abs(
                    mkdv_hierarchy_field(kappa, order, sign=sign)
                    - beta[order - 1] * first_field
                )
            )
            for order in range(2, 5)
        )
        passed = (
            closure < 1e-10
            and hessian.stationarity_residual < 1e-9
            and hessian.inertia == circle.inertia
            and abs(turns - circle.level) < 1e-9
            and abs(pairing - n_hinges) < 1e-8
            and flows < 1e-8
        )
        success = success and passed
        print(
            f"  Gamma_({circle.winding},{circle.level})  sigma={sign:+d}  "
            f"{circle.kind:6s}  mu/pi={circle.torsion_angle / np.pi:.6f}  "
            f"k={circle.modulus:.6f}  inertia={hessian.inertia}  "
            f"turns={turns:.6f}  <V,A>={pairing:.8f}  "
            f"{'ok' if passed else 'FAILED'}"
        )
    return success


def random_rings(
    sign: int, trials: int, rng: np.random.Generator, cosine: float | None = None
) -> list[np.ndarray]:
    """Closed six-hinge rings reached from random hinge directions."""

    rings = []
    for _ in range(trials):
        start = rng.standard_normal((6, 3))
        start /= np.linalg.norm(start, axis=1)[:, None]
        try:
            rings.append(
                project_to_design_space(
                    np.vstack((start, sign * start[:1])),
                    sign=sign,
                    torsion_cosine=cosine,
                    tol=1e-12,
                    max_iter=200,
                )
            )
        except RuntimeError:
            pass
    return rings


def fold(binormals: np.ndarray, sign: int) -> float:
    """``min |B[n-1] x B[n+1]|``, which vanishes exactly at a fold."""

    extended = np.vstack((sign * binormals[-2:-1], binormals))
    return float(np.min(np.linalg.norm(np.cross(extended[:-2], extended[2:]), axis=1)))


def check_six_hinges(trials: int, seed: int) -> bool:
    """Random search for closed rings with six hinges; return success."""

    rng = np.random.default_rng(seed)
    rings = random_rings(-1, trials, rng)
    cosines, circle = [], []
    for binormals in rings:
        cosines.append(np.mean(np.einsum("ij,ij->i", binormals[:-1], binormals[1:])))
        kappa = framed_polygon_from_binormals(binormals, sign=-1).curvatures
        weights = curvature_weights(kappa)
        circle.append(
            max(
                np.max(np.abs(kappa[2:] + kappa[:-2])), abs(weights[0] * weights[1] - 4)
            )
        )
    anti = len(rings) > 0 and np.max(np.abs(cosines)) < 1e-9 and np.max(circle) < 1e-7
    print(
        f"  anti-oriented, torsion free: {len(rings)} of {trials} starts close; "
        f"max |cos mu| = {np.max(np.abs(cosines)):.1e}, "
        f"largest deviation from the circle = {np.max(circle):.1e}"
    )
    success = anti
    for cosine in (0.6, 0.3, 0.05, -0.2, -0.7):
        found = len(random_rings(-1, trials, rng, cosine=cosine))
        success = success and found == 0
        print(f"  anti-oriented, cos mu = {cosine:+.2f}: {found} of {trials} close")
    oriented = random_rings(1, trials, rng)
    folds = [fold(binormals, 1) for binormals in oriented]
    regular = int(np.sum(np.array(folds) > 1e-6))
    success = success and regular == 0
    print(
        f"  oriented, torsion free: {len(oriented)} of {trials} starts close, "
        f"{regular} of them without a fold"
    )
    return success


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--min", type=int, default=6, dest="lower")
    parser.add_argument("--max", type=int, default=14, dest="upper")
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()

    success = True
    for n_hinges in range(arguments.lower, arguments.upper + 1):
        print(f"N = {n_hinges}: {len(critical_circles(n_hinges))} circles")
        success = check_circles(n_hinges) and success
    print("Six hinges, random search:")
    success = check_six_hinges(arguments.trials, arguments.seed) and success
    print("All checks passed." if success else "Some checks FAILED.")
    raise SystemExit(0 if success else 1)


if __name__ == "__main__":
    main()
