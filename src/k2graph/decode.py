"""Decoding a K² genome to its network.

**Pattern.** A matrix's rows and columns index the same ``axis`` blocks of
neurons, and entry ``[r, c]`` couples block ``r`` to block ``c``. An unrefined
cell is one uniform coupling. A refined cell is ``cell value * link weight``
times the child's own pattern, one level finer; several links into one cell
add (in innovation order).

**Network.** One neuron per block, all updated together::

    next[v]  = sum_u state[u] * w[u, v]  +  sum_i signal[i] * A[in[i], v]
    w[u, v]  = A[u, v] / axis^(level of u)
    state[v] = activation(next[v])
    output j = state[out[j]]

``A`` is the composed pattern. A sensor is not a neuron: its signal is a
source inside the neuron it is attached to, sending that neuron's outgoing
pattern. A neuron below the top level is one of ``axis`` children sharing
their parent's outgoing weight, hence the division; a refined block then
delivers what the unrefined one did, and growth is neutral.

**Two strategies, one function.**

- ``adaptive``: a block subdivides only where a link refines a cell in its
  row or its column, so the neurons are the leaves of the genome's
  refinement tree (:func:`compose_leaves`). Refining one cell of a 16 x 16
  root gives 46 neurons.
- ``grid``: every block is subdivided to the genome's depth, so the neurons
  are the full grid of ``axis^(depth + 1)`` points (:func:`compose_grid`),
  256 for the same genome.

The grid pattern is the leaf pattern with every leaf repeated over the grid
points it covers, entry for entry, and the two networks compute the same
outputs up to floating-point summation order.

A genome deeper than ``max_depth`` does not decode (:func:`decode` returns
``None``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .genome import ROOT, K2Genome, K2Link
from .layout import K2Layout
from .quantize import quantize_rtn

__all__ = [
    "K2Leaves",
    "K2Network",
    "bipolar_sigmoid",
    "compose_grid",
    "compose_leaves",
    "decode",
    "steepened_sigmoid",
]

Tree = list  # a block's subdivision: one entry per child, None for a leaf


def steepened_sigmoid(z: np.ndarray) -> np.ndarray:
    """``1 / (1 + e^(-4.9 z))``, range (0, 1): the maze and dual-task neuron."""
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-4.9 * z))


def bipolar_sigmoid(z: np.ndarray) -> np.ndarray:
    """``2 / (1 + e^(-4.9 z)) - 1``, range (-1, 1): the retina neuron."""
    with np.errstate(over="ignore"):
        return 2.0 / (1.0 + np.exp(-4.9 * z)) - 1.0


def _cells(genome: K2Genome) -> dict[tuple[int, int], list[K2Link]]:
    """``(node, cell)`` -> the links refining it, in innovation order."""
    cells: dict[tuple[int, int], list[K2Link]] = {}
    for innovation in sorted(genome.links):
        link = genome.links[innovation]
        cells.setdefault((link.parent, link.cell), []).append(link)
    return cells


# -- adaptive: the leaves of the refinement tree ---------------------------


def _join(a: Tree | None, b: Tree | None) -> Tree | None:
    """The common refinement of two subdivisions of one block."""
    if a is None:
        return b
    if b is None or a is b:
        return a
    return [_join(x, y) for x, y in zip(a, b, strict=True)]


def _partition(genome: K2Genome, axis: int) -> Tree:
    """The subdivision the root's pattern needs: block ``k`` subdivides as the
    join of every child that refines a cell in row ``k`` or column ``k``."""
    children: dict[int, list[K2Link]] = {}
    for link in genome.links.values():
        children.setdefault(link.parent, []).append(link)
    memo: dict[int, Tree] = {}

    def tree(node: int) -> Tree:
        if node not in memo:
            t: Tree = [None] * axis
            for link in children.get(node, ()):
                row, col = divmod(link.cell, axis)
                sub = tree(link.child)
                t[row] = _join(t[row], sub)
                if col != row:
                    t[col] = _join(t[col], sub)
            memo[node] = t
        return memo[node]

    return tree(ROOT)


@dataclass
class K2Leaves:
    """The leaf neurons of a genome's refinement tree, in index order.

    Attributes:
        axis: Blocks per subdivision.
        digits: Leaf ``u``'s digit address, its path of blocks from the top
            (1 to ``depth + 1`` digits).
        pattern: ``pattern[u, v]`` is the composed pattern's value from leaf
            ``u`` to leaf ``v``.
    """

    axis: int
    digits: list[tuple[int, ...]]
    pattern: np.ndarray

    def __post_init__(self) -> None:
        #: Longest digit address, less one.
        self.depth = max(len(d) for d in self.digits) - 1
        full = self.axis ** (self.depth + 1)
        #: ``start[u]``: the first index of the full grid that leaf u covers.
        self.start = []
        for digits in self.digits:
            size, start = full, 0
            for d in digits:
                size //= self.axis
                start += d * size
            self.start.append(start)

    def __len__(self) -> int:
        return len(self.digits)

    def leaf_of(self, index: int) -> int:
        """The leaf covering an index of the full grid."""
        return int(np.searchsorted(self.start, index, side="right")) - 1

    def expand(self) -> np.ndarray:
        """The pattern on the full grid: every leaf repeated over its indices."""
        full = self.axis ** (self.depth + 1)
        leaf = np.repeat(np.arange(len(self)), np.diff([*self.start, full]))
        return self.pattern[np.ix_(leaf, leaf)]


def compose_leaves(genome: K2Genome) -> K2Leaves:
    """The genome's leaf neurons and the composed pattern between them."""
    axis = genome.nodes[ROOT].shape[0]
    cells = _cells(genome)
    digits: list[tuple[int, ...]] = []

    def walk(t: Tree, prefix: tuple[int, ...]) -> None:
        for k, sub in enumerate(t):
            if sub is None:
                digits.append((*prefix, k))
            else:
                walk(sub, (*prefix, k))

    walk(_partition(genome, axis), ())

    def groups(lo: int, hi: int, level: int):
        """Split leaves [lo, hi) by their digit at ``level``."""
        start = lo
        while start < hi:
            digit, end = digits[start][level], start + 1
            while end < hi and digits[end][level] == digit:
                end += 1
            yield digit, start, end
            start = end

    def pattern(node: int, level: int, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
        """The pattern of ``node`` over leaves [r0, r1) x [c0, c1), which
        share their first ``level`` digits and all go a digit deeper."""
        matrix = genome.nodes[node]
        out = np.zeros((r1 - r0, c1 - c0))
        column_groups = list(groups(c0, c1, level))
        for row, rs, re in groups(r0, r1, level):
            for col, cs, ce in column_groups:
                value = matrix[row, col]
                links = cells.get((node, row * axis + col))
                if links is None:
                    # Unrefined: one value for the whole block of leaf pairs.
                    out[rs - r0 : re - r0, cs - c0 : ce - c0] = value
                    continue
                # The join guarantees both ranges go a digit deeper.
                for link in links:
                    scale = value * link.weight
                    if scale != 0.0:
                        out[rs - r0 : re - r0, cs - c0 : ce - c0] += scale * pattern(
                            link.child, level + 1, rs, re, cs, ce
                        )
        return out

    n = len(digits)
    return K2Leaves(axis, digits, pattern(ROOT, 0, 0, n, 0, n) + 0.0)


# -- grid: every block subdivided to the genome's depth ---------------------


def compose_grid(genome: K2Genome) -> np.ndarray:
    """The composed pattern on the full grid, by Kronecker products.

    A node without links is its matrix. A node with links is its matrix with
    every cell blown up to the size of its largest child pattern: an
    unrefined cell becomes a uniform block of its value, a refined cell the
    sum over its links of ``cell value * link weight * child pattern``
    (smaller child patterns blown up to the same size).
    """
    axis = genome.nodes[ROOT].shape[0]
    cells = _cells(genome)
    refined: dict[int, list[int]] = {}
    for node, cell in cells:
        refined.setdefault(node, []).append(cell)
    memo: dict[int, np.ndarray] = {}

    def blow_up(matrix: np.ndarray, size: int) -> np.ndarray:
        factor = size // matrix.shape[0]
        return matrix if factor == 1 else np.kron(matrix, np.ones((factor, factor)))

    def sub(node: int) -> np.ndarray:
        if node in memo:
            return memo[node]
        matrix = genome.nodes[node]
        if node not in refined:
            memo[node] = matrix
            return matrix
        size = max(sub(link.child).shape[0] for cell in refined[node] for link in cells[node, cell])
        composed = np.kron(matrix, np.ones((size, size)))
        for cell in refined[node]:
            row, col = divmod(cell, axis)
            block = np.zeros((size, size))
            for link in cells[node, cell]:
                scale = matrix[row, col] * link.weight
                if scale != 0.0:
                    block += scale * blow_up(sub(link.child), size)
            composed[row * size : (row + 1) * size, col * size : (col + 1) * size] = block
        memo[node] = composed
        return composed

    return sub(ROOT) + 0.0


# -- the network ------------------------------------------------------------


class K2Network:
    """A decoded network, stepped synchronously.

    Args:
        weights: ``weights[u, v]``, the weight from neuron u to neuron v.
        input_weights: Row i is what a unit signal on sensor i sends to every
            neuron.
        output_neurons: The neuron each output reads.
        activation: The neurons' unit.
        steps: Synchronous steps per :meth:`activate`.
        activation_bits: If non-zero, every neuron state and sensor signal is
            rounded to a multiple of ``1 / (2**bits - 1)``: for a unit whose
            range is [0, 1], an unsigned fixed-point number of that many bits.
    """

    def __init__(
        self,
        weights: np.ndarray,
        input_weights: np.ndarray,
        output_neurons: Sequence[int],
        *,
        activation: Callable[[np.ndarray], np.ndarray] = steepened_sigmoid,
        steps: int = 1,
        activation_bits: int = 0,
    ) -> None:
        self.weights = weights
        self.input_weights = input_weights
        self.output_neurons = np.asarray(output_neurons, dtype=int)
        self.activation = activation
        self.steps = steps
        self.activation_bits = activation_bits
        self._levels = float((1 << activation_bits) - 1) if activation_bits else 0.0
        self.state = np.zeros(weights.shape[0])

    @property
    def neurons(self) -> int:
        return self.weights.shape[0]

    @property
    def connections(self) -> int:
        """Non-zero neuron-to-neuron weights."""
        return int(np.count_nonzero(self.weights))

    def reset(self) -> None:
        """Clear every neuron's state."""
        self.state = np.zeros(self.weights.shape[0])

    def activate(self, signals) -> np.ndarray:
        """Hold the sensors at ``signals`` for ``steps`` steps; return the outputs.

        State carries over between calls until :meth:`reset`. ``signals`` may
        be one vector or a batch of them (one row per independent copy of the
        network; call :meth:`reset` between batches of different size).
        """
        signals = np.asarray(signals, dtype=float)
        levels = self._levels
        if levels:
            signals = np.rint(signals * levels) / levels
        # The sensors' current, added sensor by sensor in order: the retina's
        # +3 and -3 stimuli often cancel exactly, and a fixed order keeps an
        # output that is exactly zero from depending on the BLAS in use.
        current = np.zeros(signals.shape[:-1] + (self.weights.shape[0],))
        for i, row in enumerate(self.input_weights):
            current += signals[..., i, None] * row
        for _ in range(self.steps):
            self.state = self.activation(self.state @ self.weights + current)
            if levels:
                self.state = np.rint(self.state * levels) / levels
        return self.state[..., self.output_neurons]


def decode(
    genome: K2Genome,
    layouts: K2Layout | Sequence[K2Layout],
    *,
    strategy: str = "adaptive",
    max_depth: int = 1,
    activation: Callable[[np.ndarray], np.ndarray] = steepened_sigmoid,
    steps: int = 1,
    weight_bits: int = 0,
    weight_scale: str = "tensor",
    activation_bits: int = 0,
) -> K2Network | None:
    """The genome's network, or ``None`` if it is deeper than ``max_depth``.

    Args:
        genome: The genome.
        layouts: The layout, or one per founder shape (indexed by
            ``genome.shape``).
        strategy: ``"adaptive"`` or ``"grid"``; see the module docstring.
        max_depth: Longest DAG path a genome may have and still decode.
        activation: The neurons' unit.
        steps: Synchronous steps per :meth:`K2Network.activate`.
        weight_bits: If non-zero, the network runs on its composed pattern
            rounded to this many bits (:func:`~k2graph.quantize.quantize_rtn`).
            The genome is untouched.
        weight_scale: ``scale_per`` for the rounding.
        activation_bits: If non-zero, fixed-point neuron states of this width.
    """
    if genome.longest_path() > max_depth:
        return None
    layout = layouts if isinstance(layouts, K2Layout) else layouts[genome.shape]
    axis = layout.axis_size
    if genome.nodes[ROOT].shape[0] != axis:
        raise ValueError("the genome's matrices do not match the layout's axis size")

    if strategy == "adaptive":
        leaves = compose_leaves(genome)
        pattern = leaves.pattern
        # share[u]: the part of its top-level block's weight that leaf u sends.
        share = np.array([float(axis) ** (1 - len(d)) for d in leaves.digits])
        inputs = [leaves.leaf_of(n) for n in layout.attach(layout.inputs, leaves.depth)]
        outputs = [leaves.leaf_of(n) for n in layout.attach(layout.outputs, leaves.depth)]
    elif strategy == "grid":
        pattern = compose_grid(genome)
        depth = 0
        while layout.neurons(depth) < pattern.shape[0]:
            depth += 1
        share = np.full(pattern.shape[0], float(axis) ** -depth)
        inputs = layout.attach(layout.inputs, depth)
        outputs = layout.attach(layout.outputs, depth)
    else:
        raise ValueError(f"strategy must be 'adaptive' or 'grid', got {strategy!r}")

    if weight_bits:
        # Rounding the pattern, not the weights, keeps the two strategies the
        # same network: a neuron's share is a power of two.
        codes, scale = quantize_rtn(pattern, weight_bits, scale_per=weight_scale)
        pattern = codes * scale
    weights = share[:, None] * pattern
    input_weights = pattern[inputs]
    return K2Network(
        weights,
        input_weights,
        outputs,
        activation=activation,
        steps=steps,
        activation_bits=activation_bits,
    )
