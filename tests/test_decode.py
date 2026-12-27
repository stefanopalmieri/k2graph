"""Decoding: the two strategies, neutral growth, the depth cap."""

import random

import numpy as np
import pytest
from helpers import mutated, task_layouts

from k2graph.decode import (
    bipolar_sigmoid,
    compose_grid,
    compose_leaves,
    decode,
    steepened_sigmoid,
)
from k2graph.experiments._common import load_config
from k2graph.genome import ROOT, K2Genome, K2Link


def drive(network, inputs: int, ticks: int = 8, seed: int = 0) -> np.ndarray:
    """The outputs over a few ticks of random sensor readings."""
    rng = np.random.default_rng(seed)
    network.reset()
    return np.array([network.activate(rng.random(inputs)) for _ in range(ticks)])


def decodable(task: str, count: int):
    """Mutated genomes of a task that decode, of mixed depth and shape."""
    config = load_config("k2_retina" if task == "retina" else "k2_hardmaze").genome_config
    genomes, seed = [], 0
    while len(genomes) < count:
        genome = mutated(config, seed, mutations=40 + 25 * (seed % 8), key=seed + 1)
        seed += 1
        if genome.longest_path() <= config.max_depth:
            genomes.append(genome)
    return genomes


def test_a_lone_root_decodes_to_its_matrix(maze_config, maze_layouts):
    genome = mutated(maze_config, seed=0, mutations=30)
    genome.links, genome.nodes = {}, {ROOT: genome.nodes[ROOT]}
    leaves = compose_leaves(genome)
    assert leaves.digits == [(k,) for k in range(16)] and leaves.depth == 0
    assert np.array_equal(leaves.pattern, genome.nodes[ROOT])
    assert np.array_equal(compose_grid(genome), genome.nodes[ROOT])
    network = decode(genome, maze_layouts)
    assert network.neurons == 16
    assert np.array_equal(network.weights, genome.nodes[ROOT])


def test_refining_one_cell_subdivides_its_row_and_column_blocks(maze_config):
    genome = K2Genome(1)
    child = np.arange(256.0).reshape(16, 16)
    genome.nodes = {ROOT: np.full((16, 16), 2.0), 2: child}
    genome.links = {1: K2Link(1, ROOT, 2, 3 * 16 + 5, 0.5)}  # row block 3, column block 5
    leaves = compose_leaves(genome)
    # Blocks 3 and 5 split into 16 leaves each; the other 14 stay whole.
    assert len(leaves) == 14 + 32
    assert [len(d) for d in leaves.digits].count(2) == 32
    rows = [u for u, d in enumerate(leaves.digits) if d[0] == 3]
    cols = [u for u, d in enumerate(leaves.digits) if d[0] == 5]
    # The refined cell carries cell value * link weight * the child's matrix.
    assert np.array_equal(leaves.pattern[np.ix_(rows, cols)], 2.0 * 0.5 * child)
    # Every other pair of leaves keeps the root's uniform coupling.
    mask = np.ones_like(leaves.pattern, dtype=bool)
    mask[np.ix_(rows, cols)] = False
    assert np.all(leaves.pattern[mask] == 2.0)
    assert compose_grid(genome).shape == (256, 256)


def test_links_into_one_cell_add(maze_config):
    genome = K2Genome(1)
    a, b = np.full((16, 16), 3.0), np.eye(16)
    genome.nodes = {ROOT: np.full((16, 16), 2.0), 2: a, 3: b}
    genome.links = {1: K2Link(1, ROOT, 2, 0, 0.5), 2: K2Link(2, ROOT, 3, 0, -1.0)}
    leaves = compose_leaves(genome)
    assert np.array_equal(leaves.pattern[:16, :16], 2.0 * 0.5 * a + 2.0 * -1.0 * b)


@pytest.mark.parametrize("task", ["maze", "retina"])
def test_grid_pattern_is_the_leaf_pattern_repeated(task):
    depths = set()
    for genome in decodable(task, 12):
        leaves = compose_leaves(genome)
        depths.add(leaves.depth)
        assert np.array_equal(leaves.expand(), compose_grid(genome))
    assert depths == {0, 1}


@pytest.mark.parametrize("task", ["maze", "retina"])
def test_adaptive_and_grid_networks_agree(task):
    """The same outputs, to 1e-9; the two differ only in summation order."""
    layouts = task_layouts(task)
    activation = bipolar_sigmoid if task == "retina" else steepened_sigmoid
    smaller = 0
    for genome in decodable(task, 12):
        adaptive = decode(genome, layouts, strategy="adaptive", activation=activation, steps=2)
        grid = decode(genome, layouts, strategy="grid", activation=activation, steps=2)
        assert grid.neurons in (16, 256)
        smaller += adaptive.neurons < grid.neurons
        inputs = len(layouts[0].inputs)
        assert np.allclose(drive(adaptive, inputs), drive(grid, inputs), rtol=0.0, atol=1e-9)
    assert smaller > 0


def test_adding_a_node_does_not_change_the_network(maze_config, maze_layouts):
    """Neutral growth, to 1e-12, under both strategies and from depth 0 and 1."""
    grown = 0
    for seed in range(40):
        genome = mutated(maze_config, seed, mutations=30 + 10 * (seed % 5))
        if genome.longest_path() > maze_config.max_depth:
            continue
        before = {
            s: drive(decode(genome, maze_layouts, strategy=s), 9) for s in ("adaptive", "grid")
        }
        nodes = len(genome.nodes)
        random.seed(seed)
        genome.mutate_add_node(maze_config)
        if len(genome.nodes) == nodes:
            continue
        grown += 1
        for strategy, outputs in before.items():
            after = drive(decode(genome, maze_layouts, strategy=strategy), 9)
            assert np.allclose(after, outputs, rtol=0.0, atol=1e-12)
    assert grown > 10


def test_a_genome_deeper_than_max_depth_does_not_decode(maze_config, maze_layouts):
    genome = mutated(maze_config, seed=0, mutations=20)
    genome.nodes = {ROOT: genome.nodes[ROOT], 2: np.ones((16, 16)), 3: np.ones((16, 16))}
    genome.links = {1: K2Link(1, ROOT, 2, 0, 1.0), 2: K2Link(2, 2, 3, 0, 1.0)}
    assert genome.longest_path() == 2
    assert decode(genome, maze_layouts) is None
    assert decode(genome, maze_layouts, strategy="grid") is None
    # Block 0 splits into 16, and its own block 0 into 16 again.
    assert decode(genome, maze_layouts, max_depth=2).neurons == 15 + 15 + 16


def test_network_state_persists_until_reset(maze_config, maze_layouts):
    network = decode(mutated(maze_config, seed=4, mutations=40), maze_layouts, steps=2)
    signals = np.linspace(0.0, 1.0, 9)
    first = network.activate(signals)
    second = network.activate(signals)
    assert not np.array_equal(first, second)
    network.reset()
    assert np.array_equal(network.activate(signals), first)


def test_a_batch_is_independent_copies_of_the_network(retina_config, retina_layouts):
    genome = mutated(retina_config, seed=3, mutations=150)
    network = decode(genome, retina_layouts, activation=bipolar_sigmoid, steps=4)
    batch = np.random.default_rng(0).random((5, 9))
    together = network.activate(batch)
    for row, expected in zip(batch, together, strict=True):
        network.reset()
        assert np.allclose(network.activate(row), expected, rtol=0.0, atol=1e-12)


def test_unknown_strategy_is_refused(maze_config, maze_layouts):
    with pytest.raises(ValueError):
        decode(mutated(maze_config, 0, 5), maze_layouts, strategy="cube")
