"""Build the featured critical and explicit samples shown in Kaleidocycle Studio.

The exported coordinates are floating-point representatives of explicit
families and certified configurations. The rational inputs for the
nine- and eleven-hinge examples are kept separately in data/counterexamples.

Run from the ``python/`` directory::

    python scripts/build_featured_samples.py
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from kaleidocycle.collisions import doubled_planar_binormals, planar_crossing_binormals
from kaleidocycle.elliptic import (
    CriticalCircle,
    continuum_constants,
    critical_circle,
    principal_family,
)
from kaleidocycle.examples import (
    acute_eleven_binormals,
    nine_hinge_binormals,
    torus_knot_binormals,
)
from kaleidocycle.geometry import Kaleidocycle
from kaleidocycle.integrable import (
    first_hamiltonian,
    framed_polygon_from_binormals,
    hierarchy_field,
    reconstruct_framed_polygon,
)
from kaleidocycle.samples import build_web_sample_fallback, export_sample

ROOT = Path(__file__).resolve().parents[1]
DATA_DIRECTORY = ROOT / "data" / "kaleidocycles"
WEB_FALLBACK = ROOT / "web" / "sample-fallback.js"
PAPER = "Integrable deformations of Kaleidocycles"
JACOBI_PAPER = "Kaleidocycle の明示公式と連続極限"
CERTIFICATES = ROOT / "data" / "counterexamples"


def _checked(
    binormals: np.ndarray, expected_self_linking: float | None
) -> dict[str, Any]:
    """Validate the rounded geometry; measure self-linking only where defined."""

    ring = Kaleidocycle.from_binormals(binormals)
    residual = ring.constraints.residual(ring.binormals)
    if residual > 1e-10:
        raise RuntimeError(f"not an exact ring: residual {residual:.2e}")
    invariants = {
        "sigma": ring.sign,
        "torsion_angle_over_pi": float(ring.torsion_angle / np.pi),
        "bending_energy": float(first_hamiltonian(ring.curvatures)),
    }
    if expected_self_linking is not None:
        if not np.isclose(ring.self_linking, expected_self_linking, atol=1e-6, rtol=0):
            raise RuntimeError(
                f"SL={ring.self_linking}, expected {expected_self_linking}"
            )
        invariants["self_linking"] = expected_self_linking
    return invariants


def _export(
    binormals: np.ndarray,
    name: str,
    *,
    comment: str,
    metadata: dict[str, Any],
) -> None:
    ring = Kaleidocycle.from_binormals(
        binormals, name=name, comment=comment, metadata=metadata
    )
    export_sample(ring, directory=DATA_DIRECTORY)


def _circle_parameters(circle: CriticalCircle, phase: float) -> dict:
    return {
        "family": "cn",
        "N": circle.n_hinges,
        "m": circle.winding,
        "j": circle.level,
        "k": circle.family.modulus,
        "phase": phase,
        "phase_period": circle.family.phase_period,
    }


def _export_circle(
    name: str,
    circle: CriticalCircle,
    *,
    phase: float,
    self_linking: float | None,
    label: str,
    description: str,
    comment: str = "",
    extra: dict[str, Any] | None = None,
) -> None:
    binormals = circle.configuration(phase).binormals
    n, m, j = circle.n_hinges, circle.winding, circle.level
    metadata = {
        "kind": "critical",
        "label": label,
        "description": description,
        "source": f"scripts/build_featured_samples.py; {PAPER}",
        "family_parameters": _circle_parameters(circle, phase),
        "hessian_inertia": list(circle.inertia) if n >= 7 else None,
        **_checked(binormals, self_linking),
        **(extra or {}),
    }
    _export(
        binormals,
        name,
        metadata=metadata,
        comment=comment
        or (
            rf"Here $N={n}$, $m={m}$ and the closing angle is "
            rf"$\Theta=-{2 * j}\pi$. The phase $u$ in "
            r"$\kappa_n=A\,\mathrm{cn}(u+n\delta;k)$ parametrises the circle."
        ),
    )


def build_critical_samples() -> None:
    """Export the elliptic and right-angle critical circles."""

    _export_circle(
        "classic_k6_right_angle",
        critical_circle(6, 3, 1),
        phase=0.0,
        self_linking=1.5,
        label="Classical K6 · right-angle circle",
        description=(
            "The hexagonal toy Kaleidocycle: six hinges, torsion exactly π/2, "
            "anti-oriented. It is the right-angle critical circle with m = 3, "
            "j = 1 and k = sin(π/3), so κₙ₊₂ = −κₙ. Its single "
            "turning motion is the first mKdV orbit; SL = 3/2 and "
            "E₁ = 3 log 4. With ribbon half-width 1/√2 the links are regular "
            "tetrahedra."
        ),
    )

    _export_circle(
        "principal_k7_minimum",
        critical_circle(7, 3, 1),
        phase=0.3,
        self_linking=1.5,
        label="Principal K7 · minimum torsion",
        comment=(
            r"The minimum fibre is a single circle of unknots with $\mathrm{SL}=3/2$. "
            r"For every $N\ge7$, the principal angles satisfy "
            r"$(N+1)\mu_{N+1}<N\mu_N$."
        ),
        description=(
            "The global minimum μ₇ = 0.40455π of the torsion angle over "
            "anti-oriented seven-hinge rings: the principal cn family "
            "(m = 3, j = 1), a Morse-Bott minimum with Hessian inertia "
            "(1, 0, 1). Its phase circle is a first mKdV orbit and it is "
            "also the global minimum of the bending energy E₁."
        ),
    )

    _export_circle(
        "principal_k9_minimum",
        critical_circle(9, 3, 1),
        phase=0.3,
        self_linking=1.5,
        label="K9 · minimal anti-oriented",
        description=(
            "The nine-hinge principal family at minimum torsion (m = 3, j = 1). "
            "Its anti-oriented closure supports the negative sine–Gordon hierarchy."
        ),
        extra={"web_default": True},
    )

    large = critical_circle(48, 3, 1)
    k_limit, c_limit = continuum_constants()
    _export_circle(
        "principal_k48_continuum",
        large,
        phase=0.3,
        self_linking=1.5,
        label="Principal K48 · continuum limit",
        description=(
            "The principal family with 48 hinges. As N grows, the modulus "
            f"tends to k∞ = {k_limit:.10f} and Nμ_N to "
            f"C∞ = {c_limit:.10f}, both with O(N⁻²) error; the centre "
            "line approaches a smooth critical rod."
        ),
        extra={
            "continuum_modulus_gap": float(large.family.modulus - k_limit),
            "continuum_constant_gap": float(48 * large.torsion_angle - c_limit),
        },
    )

    _export_circle(
        "elliptic_k11_m4_saddle",
        critical_circle(11, 4, 1),
        phase=0.3,
        self_linking=2.0,
        label="Elliptic K11 · oriented saddle (m = 4)",
        description=(
            "An oriented cn critical circle with winding m = 4 and closing "
            "index j = 1. Its torsion Hessian has inertia (4, 1, 1): a "
            "saddle of index one. The once-round branch is an unknot "
            "with SL = m/2."
        ),
    )

    _export_circle(
        "elliptic_k11_m5_cinquefoil",
        critical_circle(11, 5, 2),
        phase=0.3,
        self_linking=7.5,
        label="Elliptic K11 · (2,5) torus knot",
        description=(
            "The twice-around closing branch (j = 2) of the m = 5 cn family "
            "with eleven hinges. At every phase its centre line is the (2,5) "
            "torus knot (Alexander polynomial t⁴ − t³ + t² − t + 1), with "
            "SL = 15/2. Torsion Hessian inertia (3, 2, 1)."
        ),
        comment=(
            r"At every phase the centre line is $T(2,5)$ and $\mathrm{SL}=15/2$ "
            r"in the package convention. The axial two-strand braid has five crossings."
        ),
        extra={"knot": "T(2,5)", "source": JACOBI_PAPER + ", finite torus knots"},
    )

    _export_circle(
        "elliptic_k17_m7_torus_knot",
        critical_circle(17, 7, 3),
        phase=0.3,
        self_linking=17.5,
        label="Elliptic K17 · (3,7) torus knot",
        description=(
            "The j = 3 closing branch of the m = 7 cn family with 17 hinges. "
            "At every phase its centre line is the (3,7) torus knot, with "
            "SL = 35/2. Torsion Hessian inertia (7, 4, 1)."
        ),
        comment=(
            r"The closed three-strand braid has two alternating crossings per turn, "
            r"seven times. All phases are embedded, of type $T(3,7)$, "
            r"with $\mathrm{SL}=35/2$ in the package convention."
        ),
        extra={"knot": "T(3,7)", "source": JACOBI_PAPER + ", finite torus knots"},
    )

    eight = critical_circle(8, 4, 1)
    _export_circle(
        "right_angle_k8_oriented",
        eight,
        phase=0.5 * eight.family.quarter_period,
        self_linking=2.0,
        label="Right-angle K8 · oriented energy minimum",
        description=(
            "The right-angle circle with eight hinges (m = 4, j = 1). It is "
            "the entire global minimum set of the bending energy, "
            "E₁ = 4 log 2, over oriented eight-hinge rings, yet its "
            "fixed-torsion fibre has local dimension two."
        ),
    )

    ten = critical_circle(10, 5, 1)
    _export_circle(
        "right_angle_k10_energy",
        ten,
        phase=0.5 * ten.family.quarter_period,
        self_linking=2.5,
        label="Right-angle K10 · energy-minimising circle",
        description=(
            "Anti-oriented, ten hinges, torsion π/2 (m = 5, j = 1). A "
            "Morse-Bott local minimum of the bending energy with inertia "
            "(4, 0, 1), whose full motion fibre has dimension four: energy "
            "minimisation does not select one degree of freedom."
        ),
    )


def build_topology_samples() -> None:
    """Embedded multistrand branches, their duals, and a permanently crossed branch."""
    for n, turns in [(12, 2), (14, 2), (16, 2), (17, 2), (20, 3)]:
        m = 2 * turns + 1
        knot = f"T({turns},{m})"
        _export_circle(
            f"elliptic_k{n}_m{m}_torus_knot",
            critical_circle(n, m, turns),
            phase=0.3,
            self_linking=m * (2 * turns - 1) / 2,
            label=f"Elliptic K{n} · {knot}",
            description=(
                "A multiply wound critical circle with an embedded centre line."
            ),
            comment=(
                rf"Every phase is an embedded ${knot}$ torus knot. The absolute "
                rf"axial braid exponent is ${m * (turns - 1)}$, giving "
                rf"$\mathrm{{SL}}={m * (2 * turns - 1)}/2$ in the package convention."
            ),
            extra={"knot": knot, "source": JACOBI_PAPER + ", finite torus knots"},
        )
    for n, half_twists in [(16, 1), (17, 2)]:
        # The mirror of the torus knot above at phase 0.3 lies at phase -0.3.
        _export_circle(
            f"elliptic_dual_k{n}_{half_twists}_half_twist",
            critical_circle(n, n - 5, 2),
            phase=-0.3,
            self_linking=half_twists / 2,
            label=f"Dual K{n} · {half_twists} half-twist"
            + ("s" if half_twists == 2 else ""),
            description="The alternating hinge reversal of a five-lobed torus knot.",
            comment=(
                rf"Replacing $B_n$ by $(-1)^n B_n$ mirrors the $T(2,5)$ centre line. "
                rf"At every phase its ribbon has $2\mathrm{{SL}}={n}-15={half_twists}$ "
                r"in the package convention."
            ),
            extra={
                "knot": "mirror of T(2,5)",
                "source": JACOBI_PAPER + ", alternating duality",
            },
        )
    _export_circle(
        "right_angle_k10_crossed",
        critical_circle(10, 5, 2),
        phase=0.3,
        self_linking=None,
        label="Right-angle K10 · crossed at every phase",
        description="The twice-around right-angle critical circle.",
        comment=(
            r"Here $m=N/2=5$ and $|\Theta|=4\pi$. The centre line intersects "
            r"itself at every phase, so the embedded ribbon self-linking is undefined."
        ),
        extra={"embedded": False, "source": JACOBI_PAPER + ", right-angle families"},
    )


def build_certificate_samples() -> None:
    """Export binary64 representatives from the exact existence certificates."""
    for orientation, half_twists in [("anti", 1), ("oriented", 2)]:
        source = f"half_twist_k9_{orientation}.json"
        witness = json.loads((CERTIFICATES / source).read_text(encoding="utf-8"))
        hinges = np.asarray(witness["hinges"], dtype=float)
        _export(
            hinges,
            f"unknot_k9_{orientation}_{half_twists}_half_twist",
            comment=(
                rf"An unknotted centre line with $2\mathrm{{SL}}={half_twists}$ "
                r"in the package convention. The rational certificate gives a closed "
                r"configuration within $10^{-11}$ of the stored decimal seed. Its "
                r"fixed-torsion fibre has local dimension $3$ modulo rotations."
            ),
            metadata={
                "kind": "counterexample",
                "knot": "unknot",
                "non_critical": True,
                "label": f"Unknotted K9 · {half_twists} half-twist"
                + ("s" if half_twists == 2 else ""),
                "source": "data/counterexamples/" + source,
                "verifier": "scripts/verify_half_twist.py",
                **_checked(hinges, half_twists / 2),
            },
        )
    source = "oscillation_k11_acute.json"
    witness = json.loads((CERTIFICATES / source).read_text(encoding="utf-8"))
    point = np.array([float(Fraction(x)) for x in witness["point"]])
    hinges = point[:-1].reshape(-1, 3)
    hinges = np.vstack([hinges, -hinges[0]])
    polygon = framed_polygon_from_binormals(hinges, sign=-1)
    signs = np.sign(polygon.curvatures)
    if sum(signs != np.r_[signs[1:], -signs[0]]) != 1 or point[-1] <= 0:
        raise ValueError(
            "The oscillation witness must have one sign change and acute torsion"
        )
    _export(
        hinges,
        "oscillation_k11_acute",
        comment=(
            r"This regular anti-oriented example has $\cos\mu>0$ and exactly one "
            r"signed-curvature sign change, counting the twisted seam "
            r"$\kappa_N=-\kappa_0$. The elliptic critical bound $m\ge3$ applies on "
            r"the critical locus. The rational certificate proves existence and "
            r"the signs. The stored hinges are rounded."
        ),
        metadata={
            "kind": "counterexample",
            "label": "Acute K11 · one curvature sign change",
            "curvature_sign_changes": 1,
            "non_critical": True,
            "source": "data/counterexamples/" + source,
            "verifier": "scripts/verify_oscillation.py",
            **_checked(hinges, None),
        },
    )


def build_analytic_acute_sample() -> None:
    hinges = acute_eleven_binormals()
    _export(
        hinges,
        "analytic_k11_acute_oscillation",
        comment=(
            r"A reflection reduces closure to one scalar equation with a root "
            r"in $9776/10^5<t<9777/10^5$. At $\cos\mu=7/25$ the first six "
            r"curvatures are positive and the other five negative. Counting the "
            r"twisted seam $\kappa_{11}=-\kappa_0$ gives exactly one sign change."
        ),
        metadata={
            "kind": "counterexample",
            "label": "Analytic K11 · acute torsion and one sign change",
            "non_critical": True,
            "curvature_sign_changes": 1,
            "source": PAPER + ", Oscillation away from the critical locus",
            **_checked(hinges, None),
        },
    )


def build_planar_contact_sample() -> None:
    """Export the explicit contact at the time at which its edges intersect."""
    hinges = planar_crossing_binormals()
    _export(
        hinges,
        "analytic_k10_transverse_contact",
        comment=(
            r"At $t=0$ the five doubled planar steps give a regular anti-oriented "
            r"ring with $\mu=\pi/2$. Edges 1 and 5 meet in their interiors. "
            r"Their vertical velocities under the first mKdV flow have opposite "
            r"signs. At sufficiently small $t\ne0$ the centre line is embedded."
        ),
        metadata={
            "kind": "counterexample",
            "label": "Planar K10 · transverse mKdV contact",
            "embedded": False,
            "contact_edges": [1, 5],
            "time_from_contact": 0.0,
            "source": PAPER + ", analytic planar crossing",
            **_checked(hinges, None),
        },
    )


def build_planar_resolution_samples() -> None:
    """Sample the negative-time side of the two analytic unknot constructions."""
    a = np.array([1.0, 0.0])
    d = np.array([3, 4]) / 5
    f = np.array([5, 12]) / 13
    hexagon = np.array([a, -d, f, -a, d, -f])
    first_five = [
        a,
        f,
        np.array([-7, -24]) / 25,
        np.array([4, 3]) / 5,
        np.array([-24, -7]) / 25,
    ]
    u = -np.sum(first_five, axis=0)
    offset = np.sqrt(1 / (u @ u) - 1 / 4) * np.array([-u[1], u[0]])
    heptagon = np.array([*first_five, u / 2 + offset, u / 2 - offset])
    for directions, word, linking in [(hexagon, "AABB", 1), (heptagon, "ABCCBA", 0.5)]:
        m = len(directions)
        polygon = framed_polygon_from_binormals(
            doubled_planar_binormals(directions), sign=(-1) ** m
        )
        time = -0.002
        trajectory = solve_ivp(
            lambda _, q, sign=polygon.sign: hierarchy_field(q, 1, sign=sign),
            (0, time),
            polygon.curvatures,
            method="DOP853",
            rtol=1e-13,
            atol=1e-14,
        )
        if not trajectory.success:
            raise RuntimeError(trajectory.message)
        hinges = reconstruct_framed_polygon(
            trajectory.y[:, -1],
            polygon.torsion_angle,
            sign=polygon.sign,
            initial_frame=polygon.frames[0],
        ).binormals
        _export(
            hinges,
            f"planar_resolution_k{2 * m}",
            comment=(
                rf"At $t=0$ the doubled planar polygon has crossing word {word}. "
                rf"For sufficiently small $t<0$ the first mKdV flow resolves "
                rf"all crossings negatively. The diagram reduces to an unknot, "
                rf"with $\mathrm{{Tw}}={m}/2$ and $\mathrm{{SL}}={linking:g}$ "
                rf"in the package convention. The stored coordinates sample "
                rf"$t={time}$ numerically."
            ),
            metadata={
                "kind": "knot",
                "label": f"Planar resolution K{2 * m} · {int(2 * linking)} half-twist"
                + ("s" if linking == 1 else ""),
                "source": JACOBI_PAPER,
                "contact_crossing_word": word,
                "sample_time": time,
                **_checked(hinges, linking),
            },
        )


def build_analytic_nine_samples() -> None:
    """The reflection-symmetric nine-hinge examples have a scalar closure root."""
    for sign in (-1, 1):
        orientation = "oriented" if sign == 1 else "anti"
        c = "1/2" if sign == 1 else "-3/4"
        linking = 1.0 if sign == 1 else 0.5
        crossings = "AA" if sign == 1 else "ABBACC"
        hinges = nine_hinge_binormals(sign=sign)
        _export(
            hinges,
            f"analytic_k9_{orientation}_unknot",
            comment=(
                rf"A reflection fixes $\cos\nu={c}$ and reduces closure to one "
                rf"scalar equation with opposite signs at its bracket endpoints. "
                rf"The crossing word {crossings} reduces by Reidemeister I moves, "
                rf"so the centre line is an unknot. Its ribbon has "
                rf"$\mathrm{{SL}}={linking:g}$ in the package convention. "
                rf"The fixed-torsion configuration space is locally three-dimensional."
            ),
            metadata={
                "kind": "knot",
                "label": (
                    f"Analytic K9 · reflection-symmetric unknot (SL = {linking:g})"
                ),
                "non_critical": True,
                "source": JACOBI_PAPER,
                "knot": "unknot",
                "crossing_word": crossings,
                **_checked(hinges, linking),
            },
        )


def build_torus_knot_sample() -> None:
    """Export the explicit oriented K15 with SL = 10."""

    binormals = torus_knot_binormals(5, 2)
    invariants = _checked(binormals, 10.0)
    _export(
        binormals,
        "torus_knot_k15_sl10",
        comment=(
            r"The three-edge cell repeats $M=5$ times with $k=2$ turns. "
            r"The explicit oriented family has $\mathrm{SL}=Mk=10$."
        ),
        metadata={
            "kind": "knot",
            "label": "Torus-knot K15 · SL = 10",
            "description": (
                "Explicit oriented ring with fivefold rotational symmetry and "
                "all curvatures positive (cells = 5, turns = 2). Its centre "
                "line is the (2,5) torus knot and SL = 10: linking can grow "
                "quadratically in N. The mirror is anti-oriented with "
                "SL = −5/2."
            ),
            "source": f"scripts/build_featured_samples.py; {PAPER}",
            "family_parameters": {"family": "torus_knot", "cells": 5, "turns": 2},
            "knot": "T(2,5)",
            **invariants,
        },
    )


MIRROR_PRINCIPAL = {
    "mobius_k7_oriented": "seven",
    "mobius_k8_nonoriented": "eight",
    "mobius_k9_oriented": "nine",
}


def annotate_mirror_principal_samples() -> None:
    """Label the optimised Möbius samples as mirror-principal rings."""

    for name, word in MIRROR_PRINCIPAL.items():
        path = DATA_DIRECTORY / f"{name}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        n = int(payload["n"])
        hinges = np.asarray(payload["hinges"], dtype=float)
        torsion = float(
            np.arccos(np.mean(np.einsum("ij,ij->i", hinges[:-1], hinges[1:])))
        )
        expected = np.pi - principal_family(n).torsion_angle
        if abs(torsion - expected) > 1e-8:
            raise RuntimeError(f"{name} is not the mirror principal ring")
        oriented = "oriented" if payload["metadata"]["oriented"] else "anti-oriented"
        payload["comment"] = (
            rf"The mirror of the principal family is obtained by "
            rf"$B_i\mapsto(-1)^i B_i$. At $N={n}$ the torsion angle "
            rf"$\pi-\mu_{{{n}}}$ is maximal for this monodromy. "
            rf"The Hessian inertia is $(0,{n - 6},1)$."
        )
        payload["metadata"].update(
            {
                "label": f"Möbius K{n} · maximal torsion ({oriented})",
                "description": (
                    f"The optimised {word}-hinge Möbius Kaleidocycle. It is the "
                    "mirror of the principal family (B[n] ↦ (−1)ⁿB[n]), so "
                    f"its torsion π − μ_{n} = {torsion / np.pi:.5f}π is the "
                    "maximum for its monodromy and its Hessian inertia is "
                    f"(0, {n - 6}, 1)."
                ),
            }
        )
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    build_critical_samples()
    build_topology_samples()
    build_certificate_samples()
    build_analytic_acute_sample()
    build_planar_contact_sample()
    build_planar_resolution_samples()
    build_analytic_nine_samples()
    build_torus_knot_sample()
    annotate_mirror_principal_samples()
    build_web_sample_fallback(WEB_FALLBACK, directory=DATA_DIRECTORY)
    print("Exported the featured samples and rebuilt web/sample-fallback.js.")


if __name__ == "__main__":
    main()
