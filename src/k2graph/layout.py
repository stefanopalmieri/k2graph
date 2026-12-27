"""Where the neurons are, and which neuron each sensor and output attaches to.

A node matrix of side ``axis = 2^h`` indexes ``axis`` blocks of neurons, and
one level of refinement splits a block into ``axis``. The neuron index is a
path of digits, one per level, each digit naming one of ``axis`` blocks. A
digit's ``h`` bits are successive halvings of the space, and a *level string*
names the axis of every halving, coarsest first: ``"xyyy"`` makes a level of
16 blocks 2 wide and 8 tall, ``"xyxy"`` makes it 4 x 4, ``"xyzz"`` is 2 x 2 x 4
in three dimensions. A layout is a tuple of level strings, the founder's
first; levels beyond those written repeat the last one. The bits of the x
axis are Gray-coded, so mirroring a neuron about x = 0 flips one bit of its
index.

At a given depth the neurons are the points of a regular grid over
``[-1, 1]^dims``, end points included. Sensors and outputs are points of the
same space, at the task's own coordinates. At depth 0 a point attaches to the
nearest neuron. Deeper, it is found level by level: among the ``axis``
children of the neuron chosen so far, the one nearest the point. A point
therefore stays inside its depth-0 block whatever the depth, which neutral
growth needs.
"""

from __future__ import annotations

from collections.abc import Sequence

__all__ = ["K2Layout", "fit_points"]

Point = tuple[float, ...]


def fit_points(
    inputs: Sequence[Sequence[float]], outputs: Sequence[Sequence[float]]
) -> tuple[list[Point], list[Point]]:
    """Express a 2D task's points in grid units: x kept, the y range onto [-1, 1].

    ``y' = -1 + 2 (y - lo) / (hi - lo)`` over all inputs and outputs. This
    names the same points and moves none of them relative to another. x must
    already lie in [-1, 1].
    """
    ys = [p[1] for p in (*inputs, *outputs)]
    lo, hi = min(ys), max(ys)
    if not hi > lo:
        raise ValueError("the inputs and outputs span no y range")

    def fit(points):
        fitted = []
        for x, y in points:
            if not -1.0 <= x <= 1.0:
                raise ValueError(f"x = {x} is outside [-1, 1]")
            fitted.append((float(x), -1.0 + 2.0 * (y - lo) / (hi - lo)))
        return fitted

    return fit(inputs), fit(outputs)


def _gray_decode(gray: int) -> int:
    """Binary-reflected Gray code -> binary."""
    binary = 0
    while gray:
        binary ^= gray
        gray >>= 1
    return binary


class K2Layout:
    """A grid of neurons and the task's input and output points on it.

    Args:
        levels: Level strings, founder first, e.g. ``("xyyy", "xyxy")``. All
            the same length ``h``; the node matrices are ``2^h`` on a side.
        inputs: Sensor points in ``[-1, 1]^dims``, in the order the task
            presents its sensors.
        outputs: Output points, in the order the task reads them.
    """

    def __init__(
        self,
        levels: Sequence[str],
        inputs: Sequence[Sequence[float]],
        outputs: Sequence[Sequence[float]],
    ) -> None:
        self.levels = tuple(levels)
        self.inputs = [tuple(float(c) for c in p) for p in inputs]
        self.outputs = [tuple(float(c) for c in p) for p in outputs]
        self.dims = len(self.inputs[0])
        if self.dims not in (2, 3) or any(
            len(p) != self.dims for p in (*self.inputs, *self.outputs)
        ):
            raise ValueError("the points must all be 2D or all be 3D")
        self.halvings = len(self.levels[0])
        allowed = "xyz"[: self.dims]
        for level in self.levels:
            if len(level) != self.halvings or not level or set(level) - set(allowed):
                raise ValueError(
                    f"every level names {self.halvings} halvings with {allowed!r}, got {level!r}"
                )
        #: The written levels joined, e.g. ``"xyyyxyxy"``.
        self.axes = "".join(self.levels)
        self.axis_size = 1 << self.halvings
        self._maps: dict[int, dict[tuple[int, ...], int]] = {}
        self._positions: dict[int, list[Point]] = {}
        self._attachments: dict[tuple[bool, int], list[int]] = {}
        self.sides(self.axis_size)

    def _axis_of(self, halving: int) -> int:
        """The axis (0, 1, 2) the ``halving``-th split divides, coarsest first."""
        n, h = len(self.axes), self.halvings
        if halving >= n:
            halving = n - h + (halving - n) % h
        return "xyz".index(self.axes[halving])

    def neurons(self, depth: int) -> int:
        """Neurons of the full grid at a depth: ``axis_size^(depth + 1)``."""
        return self.axis_size ** (depth + 1)

    def sides(self, neurons: int) -> tuple[int, ...]:
        """Grid points along each axis when there are ``neurons`` neurons."""
        bits = neurons.bit_length() - 1
        if neurons < 2 or 1 << bits != neurons:
            raise ValueError(f"{neurons} neurons is not a power of two")
        per_axis = [0] * self.dims
        for j in range(bits):
            per_axis[self._axis_of(j)] += 1
        sides = tuple(1 << b for b in per_axis)
        if min(sides) < 2:
            raise ValueError(f"levels {self.levels!r} leave an axis with one grid point")
        return sides

    def _map(self, neurons: int) -> dict[tuple[int, ...], int]:
        """Grid cell (one integer per axis) -> neuron index."""
        if neurons not in self._maps:
            bits = neurons.bit_length() - 1
            cells = {}
            for index in range(neurons):
                cell = [0] * self.dims
                for j in range(bits):
                    a = self._axis_of(j)
                    cell[a] = (cell[a] << 1) | ((index >> (bits - 1 - j)) & 1)
                cell[0] = _gray_decode(cell[0])
                cells[tuple(cell)] = index
            self._maps[neurons] = cells
        return self._maps[neurons]

    def positions(self, neurons: int) -> list[Point]:
        """The coordinates of every neuron's grid point."""
        if neurons not in self._positions:
            sides = self.sides(neurons)
            positions: list[Point] = [()] * neurons
            for cell, index in self._map(neurons).items():
                positions[index] = tuple(
                    -1.0 + c * (2.0 / (s - 1)) for c, s in zip(cell, sides, strict=True)
                )
            self._positions[neurons] = positions
        return self._positions[neurons]

    def nearest(self, points: Sequence[Point], neurons: int) -> list[int]:
        """The neuron whose grid point is nearest each point.

        Each coordinate is rounded to the grid, halves to even.
        """
        cells, sides = self._map(neurons), self.sides(neurons)
        return [
            cells[tuple(round((c + 1.0) / (2.0 / (s - 1))) for c, s in zip(p, sides, strict=True))]
            for p in points
        ]

    def attach(self, points: Sequence[Point], depth: int) -> list[int]:
        """The neuron each point attaches to in the full grid of a depth.

        ``points`` is :attr:`inputs` or :attr:`outputs`. On a tie between
        children the lowest index wins.
        """
        if points is not self.inputs and points is not self.outputs:
            raise ValueError("attach takes this layout's inputs or outputs")
        key = (points is self.inputs, depth)
        if key not in self._attachments:
            axis = self.axis_size
            attached = self.nearest(points, axis)
            for level in range(1, depth + 1):
                positions = self.positions(self.neurons(level))
                for p, point in enumerate(points):
                    best, best_d2 = -1, float("inf")
                    for child in range(attached[p] * axis, (attached[p] + 1) * axis):
                        d2 = 0.0
                        for q, c in zip(positions[child], point, strict=True):
                            d2 += (q - c) * (q - c)
                        if d2 < best_d2:
                            best, best_d2 = child, d2
                    attached[p] = best
            self._attachments[key] = attached
        return list(self._attachments[key])
