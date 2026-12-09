"""A plain-text summary of a kaleidocycle."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .geometry import Kaleidocycle

__all__ = ["format_report"]


def format_report(kaleidocycle: Kaleidocycle, *, precision: int = 6) -> str:
    """The data, Hamiltonians and topology of a ring, one quantity per line."""

    from .integrable import first_hamiltonian, second_hamiltonian

    ring = kaleidocycle
    digits = int(precision)
    kappa = ring.curvatures
    e2 = second_hamiltonian(kappa, sign=ring.sign)
    stationary = ring.stationary
    residual = np.linalg.norm(stationary.residual) / np.linalg.norm(kappa)
    title = f"Kaleidocycle {ring.name}" if ring.name else "Kaleidocycle"
    orientation = "oriented" if ring.sign == 1 else "anti-oriented"
    lines = [
        title,
        "=" * len(title),
        f"Hinges N: {ring.n} ({orientation}, sign {ring.sign:+d})",
        f"Torsion angle mu: {ring.torsion_angle:.{digits}f}"
        f" = {ring.torsion_angle / np.pi:.{digits}f} pi",
        f"Curvatures kappa: min {kappa.min():.{digits}f}, max {kappa.max():.{digits}f}",
        f"Bending energy E1: {first_hamiltonian(kappa):.{digits}f}",
        f"Second Hamiltonian E2: {e2:.{digits}f}",
        f"Twist Tw: {ring.twist:.{digits}f}",
        f"Writhe Wr: {ring.writhe:.{digits}f}",
        f"Self-linking SL = Tw + Wr: {ring.self_linking:.{digits}f}",
        f"Stationary recurrence: lambda {stationary.multiplier:.{digits}f},"
        f" relative residual {residual:.1e}",
        f"Closure residual: {ring.constraints.residual(ring.binormals):.1e}",
    ]
    if ring.comment:
        lines += ["", ring.comment]
    return "\n".join(lines)
