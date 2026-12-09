"""Symmetries of closed kaleidocycles.

- :func:`mirror`, the mirror duality ``B[n] -> (-1)^n B[n]``, is the point
  reflection of the ring.  It replaces the torsion angle ``mu`` by
  ``pi - mu``, the sign by ``(-1)^N sign`` and the self-linking ``SL`` by
  ``N/2 - SL``, and it exchanges the critical circles ``Gamma_{m,j}`` and
  ``Gamma_{N-m,j}``.
- :func:`reverse` traverses the ring backwards, ``B[n] -> B[N-n]``.

Reversing every binormal changes only the sign convention of the curvatures,
and a rotation changes nothing: neither is listed.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .geometry import Kaleidocycle

__all__ = ["mirror", "reverse"]


def mirror(ring: Kaleidocycle) -> Kaleidocycle:
    """The mirror dual ``B[n] -> (-1)^n B[n]``."""

    signs = (-1.0) ** np.arange(ring.n + 1)
    sign = ring.sign * (-1) ** ring.n
    return replace(ring, binormals=signs[:, None] * ring.binormals, sign=sign)


def reverse(ring: Kaleidocycle) -> Kaleidocycle:
    """The ring traversed backwards, ``B[n] -> B[N-n]``."""

    return ring.with_binormals(ring.binormals[::-1])
