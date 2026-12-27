"""The K² Graph genome, as a neat-python genome type.

**Genome.** A directed acyclic graph of node genes, each an ``axis x axis``
matrix, joined by link genes ``(parent, cell, child, weight)``: the link
refines one cell of the parent's matrix with the child's matrix. Node ids and
link innovation numbers come from a run-wide registry
(:class:`K2InnovationRegistry`), so the same structural mutation has the same
number in every genome.

**Mutation.** An offspring receives exactly one mutation, its kind drawn by
roulette: a parameter edit, a link addition or a node addition. A parameter
edit is a matrix edit, a link-weight step or a cell clear. The matrix edit is
the one task-dependent operator: ``cell`` takes a Gaussian step on one cell;
``rank1`` adds ``step * u v^T`` (``u``, ``v`` standard normal) to the whole
matrix in a share of matrix edits and takes the one-cell step otherwise.

**Growth.** A node addition refines a cell with an all-ones child on a
weight-1 link. With the decode of :mod:`k2graph.decode` the grown genome's
network computes what its parent's did, so growth is neutral. A genome whose
DAG is deeper than ``max_depth`` does not decode.

**Shapes.** Generation zero is dealt evenly over the configured founder
shapes (the grid of the first level, see :mod:`k2graph.layout`). A genome
keeps its shape for life, offspring inherit it, and genomes of different
shapes are never one species.

The class implements the interface neat-python's population, species set and
reproduction expect of a genome (``parse_config``, ``configure_new``,
``configure_crossover``, ``mutate``, ``distance``, ``size``). Random numbers
come from the :mod:`random` module, as neat-python's do.
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass

import numpy as np
from neat.config import ConfigParameter, write_pretty_params

__all__ = ["ROOT", "K2Genome", "K2GenomeConfig", "K2InnovationRegistry", "K2Link"]

#: Node id of the root matrix.
ROOT = 1

MATRIX_EDITS = ("cell", "rank1")
DECODES = ("adaptive", "grid")
ROUNDINGS = ("nearest", "stochastic")


class K2InnovationRegistry:
    """Innovation numbering for a whole run.

    A node id is assigned per ``(cell, parent)`` and a link innovation per
    ``(cell, parent, child)``, both from 1 in order of first request; the
    root is node 1.
    """

    def __init__(self) -> None:
        self.nodes: dict[tuple[int, int], int] = {}
        self.links: dict[tuple[int, int, int], int] = {}

    def node_id(self, cell: int, parent: int) -> int:
        return self.nodes.setdefault((cell, parent), len(self.nodes) + 1)

    def link_innovation(self, cell: int, parent: int, child: int) -> int:
        return self.links.setdefault((cell, parent, child), len(self.links) + 1)


@dataclass
class K2Link:
    """One link gene: refine ``cell`` of node ``parent`` with node ``child``.

    ``cell`` is a row-major index into the parent's matrix. The refined cell
    contributes ``parent_matrix[cell] * weight`` times the child's pattern.
    """

    innovation: int
    parent: int
    child: int
    cell: int
    weight: float


class K2GenomeConfig:
    """The ``[K2Genome]`` section of a neat-python config file.

    The defaults are the configuration of the paper's maze and dual-task
    runs; the retina config changes ``matrix_edit`` and the two layout items.
    """

    _params = [
        # Rows (and columns) of a node matrix; a power of two.
        ConfigParameter("axis_size", int, 16),
        # One mutation per offspring, its kind drawn in these proportions.
        ConfigParameter("parameter_edit_prob", float, 0.94),
        ConfigParameter("add_link_prob", float, 0.03),
        ConfigParameter("add_node_prob", float, 0.02),
        # A parameter edit is one of these, in these proportions (the
        # link-weight step only when the genome has links).
        ConfigParameter("matrix_edit_rate", float, 0.5),
        ConfigParameter("link_weight_rate", float, 0.5),
        ConfigParameter("clear_cell_rate", float, 0.01),
        # "cell" or "rank1".
        ConfigParameter("matrix_edit", str, "rank1"),
        # rank1: share of matrix edits that are rank-1, and the edit's scale.
        ConfigParameter("rank1_share", float, 0.9),
        ConfigParameter("rank1_step", float, 1.0),
        # Standard deviation of the one-cell step, the link-weight step and
        # a new link's weight.
        ConfigParameter("weight_step", float, 0.5),
        # A genome whose DAG has a longer path than this does not decode.
        ConfigParameter("max_depth", int, 1),
        # Layout: the founder shapes (space separated first-level strings)
        # and the string every later level repeats. See k2graph.layout.
        ConfigParameter("founder_shapes", str, "xxxy xyxy xyyy"),
        ConfigParameter("later_levels", str, "xyxy"),
        # "adaptive" (one neuron per leaf of the refinement tree) or "grid"
        # (the full grid). The two networks compute the same function.
        ConfigParameter("decode", str, "adaptive"),
        # Quantized genome; 0 = off. With ``genome_bits`` non-zero every
        # matrix entry and link weight is a signed integer code of that width
        # times ``genome_step``: after each mutation the values are rounded
        # back onto that grid and clipped to +-(2**(bits-1) - 1) codes, so
        # the search runs over quantized genomes. ``genome_step`` must be
        # 1/n, so that the all-ones child and weight-1 link of neutral growth
        # are on the grid. ``genome_rounding``: "nearest", or "stochastic"
        # (round up with probability equal to the fractional part, so a step
        # smaller than half a code moves it some of the time, without bias).
        ConfigParameter("genome_bits", int, 0),
        ConfigParameter("genome_step", float, 0.125),
        ConfigParameter("genome_rounding", str, "nearest"),
        # If non-zero, the decoded network holds neuron states and sensor
        # signals in fixed point of this many bits (k2graph.decode).
        ConfigParameter("activation_bits", int, 0),
        ConfigParameter("compatibility_disjoint_coefficient", float, 2.0),
        ConfigParameter("compatibility_excess_coefficient", float, 1.0),
        ConfigParameter("compatibility_weight_coefficient", float, 0.4),
    ]

    def __init__(self, params: dict) -> None:
        unknown = set(params) - {p.name for p in self._params}
        if unknown:
            raise RuntimeError(f"unknown [K2Genome] config items: {sorted(unknown)}")
        for parameter in self._params:
            setattr(self, parameter.name, parameter.interpret(params, "K2Genome"))
        if self.matrix_edit not in MATRIX_EDITS:
            raise RuntimeError(
                f"matrix_edit must be one of {MATRIX_EDITS}, got {self.matrix_edit!r}"
            )
        if self.decode not in DECODES:
            raise RuntimeError(f"decode must be one of {DECODES}, got {self.decode!r}")
        if self.genome_rounding not in ROUNDINGS:
            raise RuntimeError(
                f"genome_rounding must be one of {ROUNDINGS}, got {self.genome_rounding!r}"
            )
        #: Largest integer code of a quantized genome; 0 when it is in floats.
        self.genome_top = 0
        if self.genome_bits:
            if not 2 <= self.genome_bits <= 16:
                raise RuntimeError(f"genome_bits must be 0 or 2..16, got {self.genome_bits}")
            self.genome_top = (1 << (self.genome_bits - 1)) - 1
            one = 1.0 / self.genome_step if self.genome_step > 0.0 else 0.0
            if one < 1.0 or one != round(one) or one > self.genome_top:
                raise RuntimeError(
                    "genome_step must be 1/n with 1.0 inside the code range, "
                    f"got {self.genome_step} at {self.genome_bits} bits"
                )
        if not 0 <= self.activation_bits <= 32:
            raise RuntimeError(f"activation_bits must be 0..32, got {self.activation_bits}")
        if self.axis_size < 2 or self.axis_size & (self.axis_size - 1):
            raise RuntimeError(f"axis_size must be a power of two, got {self.axis_size}")
        #: The founder shapes as a tuple of first-level strings.
        self.shapes: tuple[str, ...] = tuple(self.founder_shapes.split())
        halvings = self.axis_size.bit_length() - 1
        if not self.shapes or any(len(s) != halvings for s in (*self.shapes, self.later_levels)):
            raise RuntimeError(
                f"every founder shape and later_levels must name {halvings} halvings "
                f"for axis_size {self.axis_size}"
            )
        self.registry = K2InnovationRegistry()
        self._founders = 0

    @property
    def cells(self) -> int:
        return self.axis_size * self.axis_size

    def next_shape(self) -> int:
        """The shape index of the next founder: 0, 1, ... in turn."""
        shape = self._founders % len(self.shapes)
        self._founders += 1
        return shape

    def save(self, handle) -> None:
        write_pretty_params(handle, self, self._params)


class K2Genome:
    """A K² Graph genome."""

    @classmethod
    def parse_config(cls, param_dict: dict) -> K2GenomeConfig:
        return K2GenomeConfig(param_dict)

    @classmethod
    def write_config(cls, handle, config: K2GenomeConfig) -> None:
        config.save(handle)

    def __init__(self, key: int) -> None:
        self.key = key
        #: Node id -> matrix.
        self.nodes: dict[int, np.ndarray] = {}
        #: Innovation number -> link gene.
        self.links: dict[int, K2Link] = {}
        #: Index of this genome's founder shape. Inherited, never mutated.
        self.shape: int = 0
        self.fitness: float | None = None

    # -- construction ------------------------------------------------------

    def configure_new(self, config: K2GenomeConfig) -> None:
        """A founder: an all-zero root matrix, mutated once."""
        if config.registry.node_id(0, 0) != ROOT:
            raise RuntimeError("the registry's first node must be the root")
        self.nodes = {ROOT: np.zeros((config.axis_size, config.axis_size))}
        self.links = {}
        self.mutate(config)
        self.shape = config.next_shape()

    def configure_crossover(
        self,
        genome1: K2Genome,
        genome2: K2Genome,
        config: K2GenomeConfig,
        fitness_criterion: str | None = None,
    ) -> None:
        """Crossover, without mutation.

        The offspring has the fitter parent's genes (the second parent's on a
        tie); each gene the parents share takes its value from either at
        random. Parents of different shapes index different neurons, so then
        nothing is mixed. Two references to one parent give its copy.
        """
        if fitness_criterion == "min":
            first_dominant = genome1.fitness < genome2.fitness
        else:
            first_dominant = genome1.fitness > genome2.fitness
        dominant, recessive = (genome1, genome2) if first_dominant else (genome2, genome1)

        self.shape = dominant.shape
        mix = dominant.shape == recessive.shape and dominant is not recessive
        self.links = {}
        for innovation, link in dominant.links.items():
            other = recessive.links.get(innovation) if mix else None
            self.links[innovation] = copy.copy(
                other if other is not None and random.random() < 0.5 else link
            )
        self.nodes = {}
        for node_id, matrix in dominant.nodes.items():
            other = recessive.nodes.get(node_id) if mix else None
            self.nodes[node_id] = (
                other if other is not None and random.random() < 0.5 else matrix
            ).copy()

    # -- mutation ----------------------------------------------------------

    def mutate(self, config: K2GenomeConfig) -> None:
        """One mutation, its kind drawn by roulette; a quantized genome is
        then put back on its grid."""
        self._mutate_once(config)
        self.quantize(config)

    def quantize(self, config: K2GenomeConfig) -> None:
        """Put every matrix entry and link weight on the integer grid.

        A no-op unless ``genome_bits`` is set. Values already on the grid
        (and within the code range) stay exactly where they are under either
        rounding, so only what the last mutation touched moves.
        """
        top = config.genome_top
        if not top:
            return
        step = config.genome_step
        stochastic = config.genome_rounding == "stochastic"

        def snap(values: np.ndarray) -> np.ndarray:
            codes = values / step
            if stochastic:
                low = np.floor(codes)
                off = np.flatnonzero(codes != low)
                up = np.array([random.random() for _ in off]) < (codes.flat[off] - low.flat[off])
                low.flat[off] += up
                codes = low
            else:
                codes = np.rint(codes)
            return np.clip(codes, -top, top) * step + 0.0  # + 0.0: no negative zero

        for node_id in sorted(self.nodes):
            self.nodes[node_id] = snap(self.nodes[node_id])
        for innovation in sorted(self.links):
            link = self.links[innovation]
            link.weight = float(snap(np.array([link.weight]))[0])

    def codes(self, config: K2GenomeConfig) -> tuple[dict[int, np.ndarray], dict[int, int]]:
        """A quantized genome's integer codes: the node matrices by node id
        and the link weights by innovation number. Value = code * step."""
        if not config.genome_top:
            raise ValueError("the genome is not quantized (genome_bits is 0)")
        step = config.genome_step
        nodes = {n: np.rint(m / step).astype(np.int32) for n, m in self.nodes.items()}
        links = {i: int(round(link.weight / step)) for i, link in self.links.items()}
        return nodes, links

    def _mutate_once(self, config: K2GenomeConfig) -> None:
        x = random.random() * (
            config.add_node_prob + config.add_link_prob + config.parameter_edit_prob
        )
        if x < config.add_node_prob:
            self.mutate_add_node(config)
            return
        if x < config.add_node_prob + config.add_link_prob:
            self.mutate_add_link(config)
            return

        link_rate = config.link_weight_rate if self.links else 0.0
        y = random.random() * (config.matrix_edit_rate + link_rate + config.clear_cell_rate)
        if y < config.matrix_edit_rate:
            self.mutate_matrix(config)
        elif y < config.matrix_edit_rate + link_rate:
            self.mutate_link_weight(config)
        else:
            self.mutate_clear_cell(config)

    def _random_node(self) -> int:
        # Drawn in id order, so the draw does not depend on insertion order.
        return random.choice(sorted(self.nodes))

    def mutate_matrix(self, config: K2GenomeConfig) -> None:
        """Edit one random node matrix, per ``config.matrix_edit``."""
        matrix = self.nodes[self._random_node()]
        if config.matrix_edit == "rank1" and random.random() < config.rank1_share:
            # Every row moves along one column pattern, zero cells included.
            axis = config.axis_size
            u = np.array([random.gauss(0.0, 1.0) for _ in range(axis)])
            v = np.array([random.gauss(0.0, 1.0) for _ in range(axis)])
            matrix += config.rank1_step * np.outer(u, v)
        else:
            matrix.flat[random.randrange(config.cells)] += random.gauss(0.0, config.weight_step)

    def mutate_link_weight(self, config: K2GenomeConfig) -> None:
        if self.links:
            link = self.links[random.choice(sorted(self.links))]
            link.weight += random.gauss(0.0, config.weight_step)

    def mutate_add_node(self, config: K2GenomeConfig) -> None:
        """Refine a random cell of a random node without changing the network.

        The new child is all-ones on a weight-1 link, which reproduces the
        uniform block of the cell it refines; the neurons it splits each send
        ``1 / axis`` of the weight (:mod:`k2graph.decode`), so the network is
        the same function. A cell that already carries links is not a uniform
        block, so there the new link has weight 0 and contributes nothing.
        No-op if that child exists already or the addition would raise the
        genome's depth past ``max_depth``.
        """
        parent = self._random_node()
        cell = random.randrange(config.cells)
        child = config.registry.node_id(cell, parent)
        if child in self.nodes:
            return

        linked = any(link.parent == parent and link.cell == cell for link in self.links.values())
        before = self.longest_path()
        self.nodes[child] = np.ones((config.axis_size, config.axis_size))
        innovation = config.registry.link_innovation(cell, parent, child)
        self.links[innovation] = K2Link(innovation, parent, child, cell, 0.0 if linked else 1.0)
        after = self.longest_path()
        if after > before and after > config.max_depth:
            del self.nodes[child]
            del self.links[innovation]

    def mutate_add_link(self, config: K2GenomeConfig) -> None:
        """Refine a random non-zero cell with a random existing node.

        The link has a Gaussian weight (replacing that link's weight if it
        exists). No-op if it would close a cycle. It may make the genome
        deeper than ``max_depth``; such a genome does not decode.
        """
        chosen = self._choose_nonzero_cell()
        if chosen is None:
            return
        parent, cell = chosen
        child = self._random_node()
        if child == parent or self._reaches(child, parent):
            return
        innovation = config.registry.link_innovation(cell, parent, child)
        self.links[innovation] = K2Link(
            innovation, parent, child, cell, random.gauss(0.0, config.weight_step)
        )

    def mutate_clear_cell(self, config: K2GenomeConfig) -> None:
        """Set a random non-zero cell to zero."""
        chosen = self._choose_nonzero_cell()
        if chosen is not None:
            node, cell = chosen
            self.nodes[node].flat[cell] = 0.0

    def _choose_nonzero_cell(self) -> tuple[int, int] | None:
        """A node drawn uniformly from those with a non-zero cell, then one of
        its non-zero cells. ``None`` if every matrix is zero."""
        occupied = [node for node in sorted(self.nodes) if self.nodes[node].any()]
        if not occupied:
            return None
        node = random.choice(occupied)
        return node, int(random.choice(np.flatnonzero(self.nodes[node])))

    def _reaches(self, start: int, target: int) -> bool:
        """Whether ``target`` is reachable from ``start`` along links."""
        children: dict[int, list[int]] = {}
        for link in self.links.values():
            children.setdefault(link.parent, []).append(link.child)
        stack, seen = [start], set()
        while stack:
            node = stack.pop()
            if node == target:
                return True
            if node not in seen:
                seen.add(node)
                stack.extend(children.get(node, ()))
        return False

    # -- structure ---------------------------------------------------------

    def longest_path(self) -> int:
        """Longest path, in links, anywhere in the genome's DAG. A lone root is 0."""
        children: dict[int, list[int]] = {}
        for link in self.links.values():
            children.setdefault(link.parent, []).append(link.child)
        memo: dict[int, int] = {}

        def depth(node: int) -> int:
            if node not in memo:
                memo[node] = 1 + max((depth(c) for c in children.get(node, ())), default=-1)
            return memo[node]

        return max((depth(node) for node in self.nodes), default=0)

    def size(self) -> tuple[int, int]:
        """``(node genes, link genes)``."""
        return len(self.nodes), len(self.links)

    # -- speciation --------------------------------------------------------

    def distance(self, other: K2Genome, config: K2GenomeConfig) -> float:
        """NEAT's compatibility distance over the link genes.

        Disjoint and excess counts divided by the larger gene count, plus the
        mean absolute weight difference of matching links. Genomes of
        different shapes, and a linked against an unlinked genome, are
        infinitely far apart; two unlinked genomes of one shape are at
        distance 0.
        """
        if self.shape != other.shape:
            return math.inf
        if not self.links and not other.links:
            return 0.0
        if not self.links or not other.links:
            return math.inf

        threshold = min(max(self.links), max(other.links))
        disjoint = excess = matching = 0
        weight_diff = 0.0
        for innovation, link in self.links.items():
            theirs = other.links.get(innovation)
            if theirs is not None:
                matching += 1
                weight_diff += abs(link.weight - theirs.weight)
            elif innovation <= threshold:
                disjoint += 1
            else:
                excess += 1
        for innovation in other.links:
            if innovation not in self.links:
                if innovation <= threshold:
                    disjoint += 1
                else:
                    excess += 1

        normalizer = max(len(self.links), len(other.links))
        mean = weight_diff / matching if matching else 0.0
        return (
            config.compatibility_disjoint_coefficient * disjoint / normalizer
            + config.compatibility_excess_coefficient * excess / normalizer
            + config.compatibility_weight_coefficient * mean
        )

    def __str__(self) -> str:
        return (
            f"K2Genome(key={self.key}, shape={self.shape}, "
            f"nodes={len(self.nodes)}, links={len(self.links)})"
        )
