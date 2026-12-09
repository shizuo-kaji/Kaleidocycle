"""Motions of kaleidocycles: sequences of rings with a common sign.

A motion stores the binormals of its frames, an array of shape
``(frames, N + 1, 3)`` whose terminal rows are ``sign * B[0]``, together with
the sampling times.  ``Kaleidocycle.flow(j, times)`` produces the motion of a
ring along the flow ``X^(j)``; :meth:`Motion.from_rings` collects any rings.
Indexing a motion gives its frames as :class:`~kaleidocycle.geometry.Kaleidocycle`
objects, which validates their closure.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import KW_ONLY, dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .constraints import Constraints
from .geometry import Kaleidocycle, binormals_to_vertices
from .integrable import framed_polygon_from_binormals, hierarchy_hamiltonians

if TYPE_CHECKING:
    from matplotlib.animation import FuncAnimation

    from .integrable import FramedPolygon

FloatArray = NDArray[np.float64]

__all__ = ["Motion"]


@dataclass(frozen=True, eq=False)
class Motion:
    """A sequence of rings with ``N`` hinges and monodromy sign ``sign``.

    ``binormals`` has shape ``(frames, N + 1, 3)``.  ``times`` defaults to the
    frame indices; ``flow`` is the ``j`` of ``X^(j)`` when the motion follows a
    flow.  The frames are not required to be closed: :attr:`residuals`
    measures their closure and indexing validates it.
    """

    binormals: FloatArray
    sign: int
    _: KW_ONLY
    times: FloatArray | None = None
    flow: int | None = None
    name: str = ""

    def __post_init__(self) -> None:
        if self.sign not in (1, -1):
            raise ValueError("sign must be 1 (oriented) or -1 (anti-oriented)")
        frames = np.array(self.binormals, dtype=float)
        shape = frames.shape
        if len(shape) != 3 or shape[0] < 1 or shape[1] < 4 or shape[2] != 3:
            raise ValueError("binormals must have shape (frames, N + 1, 3), N >= 3")
        terminal = np.linalg.norm(frames[:, -1] - self.sign * frames[:, 0], axis=1)
        if np.max(terminal) > 1e-6:
            raise ValueError("the terminal binormals are not sign * B[0]")
        frames[:, -1] = self.sign * frames[:, 0]
        times = np.arange(len(frames), dtype=float)
        if self.times is not None:
            times = np.array(self.times, dtype=float)
        if times.shape != (len(frames),):
            raise ValueError("there must be one time per frame")
        for array in (frames, times):
            array.setflags(write=False)
        object.__setattr__(self, "binormals", frames)
        object.__setattr__(self, "times", times)

    @classmethod
    def from_rings(
        cls, rings: Iterable[Kaleidocycle], *, times: ArrayLike | None = None
    ) -> Motion:
        """The motion through ``rings``, which share ``N`` and the sign."""

        rings = list(rings)
        if not rings:
            raise ValueError("a motion needs at least one ring")
        if len({ring.sign for ring in rings}) > 1:
            raise ValueError("the rings must have the same sign")
        binormals = np.stack([ring.binormals for ring in rings])
        return cls(binormals, rings[0].sign, times=times, name=rings[0].name)

    # -- frames -------------------------------------------------------------

    def __len__(self) -> int:
        return self.binormals.shape[0]

    def __getitem__(self, index: int | slice) -> Kaleidocycle | Motion:
        """The ring at a frame, or the motion over a slice of frames."""

        if isinstance(index, slice):
            return replace(
                self, binormals=self.binormals[index], times=self.times[index]
            )
        return Kaleidocycle(self.binormals[index], self.sign, name=self.name)

    def __iter__(self) -> Iterator[Kaleidocycle]:
        for index in range(len(self)):
            yield self[index]

    @property
    def n(self) -> int:
        """Number of hinges ``N``."""

        return self.binormals.shape[1] - 1

    # -- series over the frames ---------------------------------------------

    @cached_property
    def _polygons(self) -> list[FramedPolygon]:
        return [
            framed_polygon_from_binormals(b, sign=self.sign) for b in self.binormals
        ]

    @cached_property
    def vertices(self) -> FloatArray:
        """Centre lines with ``gamma[0] = 0``, shape ``(frames, N + 1, 3)``."""

        return np.stack([binormals_to_vertices(b) for b in self.binormals])

    @property
    def curvatures(self) -> FloatArray:
        """Cayley curvatures ``kappa``, shape ``(frames, N)``."""

        return np.stack([polygon.curvatures for polygon in self._polygons])

    @property
    def torsion_angles(self) -> FloatArray:
        """The torsion angle ``mu`` of each frame, shape ``(frames,)``."""

        return np.array([polygon.torsion_angle for polygon in self._polygons])

    @property
    def residuals(self) -> FloatArray:
        """Constraint residual of each frame: zero exactly on closed rings."""

        constraints = Constraints(self.sign)
        return np.array([constraints.residual(b) for b in self.binormals])

    def hamiltonians(self, count: int = 2) -> FloatArray:
        """The Hamiltonians ``E_1, ..., E_count`` of each frame.

        These are :func:`kaleidocycle.integrable.hierarchy_hamiltonians`;
        every flow ``X^(j)`` preserves them.  Shape ``(frames, count)``.
        """

        return np.stack(
            [hierarchy_hamiltonians(k, count, sign=self.sign) for k in self.curvatures]
        )

    # -- rigid motion -------------------------------------------------------

    def aligned(self) -> Motion:
        """The motion with the rotation between frames removed.

        Each frame is rotated by the rotation that best fits its centre line,
        centred at the barycentre, to that of the first frame (Kabsch); the
        binormals turn with it.
        """

        points = self.vertices[:, :-1]
        points = points - points.mean(axis=1, keepdims=True)
        covariances = np.einsum("ni,fnj->fij", points[0], points)
        left, _, right = np.linalg.svd(covariances)
        # det(U Vt), not det(H): a planar centre line makes H singular.
        left[np.linalg.det(left @ right) < 0, :, -1] *= -1.0
        rotations = left @ right
        binormals = np.einsum("fij,fnj->fni", rotations, self.binormals)
        return replace(self, binormals=binormals)

    # -- drawing ------------------------------------------------------------

    def animate(self, **options: Any) -> FuncAnimation:
        """A matplotlib animation of the motion (see ``visualization.animate``)."""

        from .visualization import animate

        return animate(self, **options)

    def plot(self, **options: Any) -> Any:
        """The vertex paths over the first frame (see ``visualization.plot``)."""

        from .visualization import plot

        return plot(self, **options)

    def save(self, path: str | Path, *, fps: int = 20, **options: Any) -> None:
        """Write the animation to a GIF (Pillow) or a video file (ffmpeg)."""

        import matplotlib.pyplot as plt

        writer = "pillow" if Path(path).suffix.lower() == ".gif" else None
        figure = plt.figure()
        try:
            axes = figure.add_subplot(projection="3d")
            self.animate(ax=axes, **options).save(path, writer=writer, fps=fps)
        finally:
            plt.close(figure)

    def __repr__(self) -> str:
        label = f"{self.name!r}, " if self.name else ""
        flow = f", flow={self.flow}" if self.flow is not None else ""
        return f"Motion({label}frames={len(self)}, n={self.n}, sign={self.sign}{flow})"
