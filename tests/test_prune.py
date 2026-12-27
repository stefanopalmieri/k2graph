"""Reachability pruning: the sets, the counts and identical outputs."""

import numpy as np
import pytest
from helpers import task_layouts

from k2graph.decode import K2Network, bipolar_sigmoid, decode, steepened_sigmoid
from k2graph.files import read_genome, read_population
from k2graph.prune import closure, prune

FIXTURES = {
    "maze": ["maze_pop.xml", "maze_mutated.xml", "maze_champion.xml"],
    "dual": ["dual_pop.xml", "dual_champion.xml"],
    "retina": [
        "retina_mutated.xml",
        "retina_champion_g0.xml",
        "retina_champion_g44.xml",
        "retina_champion_g119.xml",
    ],
}


def warshall(adjacency: np.ndarray) -> np.ndarray:
    """reach[u, v]: a path of one or more edges from u to v."""
    reach = adjacency.copy()
    for k in range(len(reach)):
        reach |= np.outer(reach[:, k], reach[k])
    return reach


def brute_force(network: K2Network):
    edges = network.weights != 0.0
    reach = warshall(edges) | np.eye(len(edges), dtype=bool)
    sensed = (network.input_weights != 0.0).any(axis=0)
    read = np.zeros(len(edges), dtype=bool)
    read[network.output_neurons] = True
    return reach[sensed].any(axis=0), reach[:, read].any(axis=1)


def test_the_sweeps_equal_a_warshall_closure_on_random_networks():
    rng = np.random.default_rng(0)
    partial = 0
    for _ in range(300):
        n = int(rng.integers(2, 13))
        weights = rng.normal(size=(n, n)) * (rng.random((n, n)) < rng.uniform(0.05, 0.4))
        input_weights = rng.normal(size=(2, n)) * (rng.random((2, n)) < 0.2)
        outputs = rng.choice(n, size=min(n, 2), replace=False)
        network = K2Network(weights, input_weights, outputs)
        result = prune(network)
        driven, reaches_output = brute_force(network)
        assert np.array_equal(result.driven, driven)
        assert np.array_equal(result.reaches_output, reaches_output)
        assert np.array_equal(result.effective, driven & reaches_output)
        partial += 0 < result.effective_neurons < n
    assert partial > 100


def test_closure_follows_edges_from_the_seeds():
    chain = np.zeros((5, 5), dtype=bool)
    chain[0, 1] = chain[1, 2] = chain[3, 4] = True
    assert list(closure(chain, np.array([1, 0, 0, 0, 0]))) == [True, True, True, False, False]
    assert list(closure(chain.T, np.array([0, 0, 1, 0, 0]))) == [True, True, True, False, False]
    assert not closure(chain, np.zeros(5)).any()


def hand_built(activation):
    """Seven neurons; the sensor drives neuron 0 and neuron 3 is the output.

    0 -> 1 -> 3            the path from the sensor to the output
         1 <-> 2           a cycle on that path, and 2 has a self-loop
    1 -> 4                 a dead end: nothing leads from 4 to the output
    5 -> 3                 5 has no source: no sensor reaches it
    6                      isolated
    """
    weights = np.zeros((7, 7))
    for u, v, w in (
        (0, 1, 1.5),
        (1, 3, -2.0),
        (1, 2, 0.7),
        (2, 1, -0.4),
        (2, 2, 0.3),
        (1, 4, 1.0),
        (5, 3, 0.9),
    ):
        weights[u, v] = w
    input_weights = np.zeros((1, 7))
    input_weights[0, 0] = 2.0
    return K2Network(weights, input_weights, [3], activation=activation, steps=2)


def run(network, signals):
    network.reset()
    return np.array([network.activate(s) for s in signals])


@pytest.mark.parametrize("activation", [steepened_sigmoid, bipolar_sigmoid])
def test_dead_end_source_less_neuron_and_cycle(activation):
    network = hand_built(activation)
    result = prune(network)
    assert list(np.flatnonzero(result.driven)) == [0, 1, 2, 3, 4]
    assert list(np.flatnonzero(result.reaches_output)) == [0, 1, 2, 3, 5]
    assert list(np.flatnonzero(result.effective)) == [0, 1, 2, 3]  # the cycle counts
    assert (result.neurons, result.connections) == (7, 7)
    assert (result.effective_neurons, result.effective_connections) == (4, 5)

    signals = np.random.default_rng(1).uniform(-1, 1, size=(12, 1))
    expected = run(network, signals)
    assert np.array_equal(run(result.network, signals), expected)
    compact, index = result.compact()
    assert np.allclose(run(compact, signals), expected, rtol=0.0, atol=1e-12)
    assert list(index) == list(np.flatnonzero(result.kept))

    # The source-less neuron 5: a constant 0.5 into the output under the
    # sigmoid whose value at zero is 0.5, nothing under the one that is zero
    # at zero. Dropping it changes the first network and not the second.
    without = network.weights.copy()
    without[5, 3] = 0.0
    dropped = K2Network(without, network.input_weights, [3], activation=activation, steps=2)
    if activation is steepened_sigmoid:
        assert result.constant_sources and result.kept[5]
        assert (result.kept_neurons, result.kept_connections) == (5, 6)
        assert np.abs(run(dropped, signals) - expected).max() > 0.05
    else:
        assert not result.constant_sources and not result.kept[5]
        assert (result.kept_neurons, result.kept_connections) == (4, 5)
        assert np.array_equal(run(dropped, signals), expected)


def fixture_genomes(data, task):
    layouts = task_layouts(task)
    for name in FIXTURES[task]:
        if "champion" in name:
            yield read_genome(data / name, layouts)
        else:
            yield from read_population(data / name, layouts)[0]


@pytest.mark.parametrize("strategy", ["adaptive", "grid"])
@pytest.mark.parametrize("task", ["maze", "dual", "retina"])
def test_pruned_networks_give_identical_outputs(data, task, strategy):
    """Twelve calls of several steps each, state carried over: the cleared
    network bit for bit, the compacted one to 1e-12."""
    layouts = task_layouts(task)
    activation, steps = (bipolar_sigmoid, 4) if task == "retina" else (steepened_sigmoid, 2)
    rng = np.random.default_rng(3)
    checked = smaller = 0
    for genome in fixture_genomes(data, task):
        network = decode(genome, layouts, strategy=strategy, activation=activation, steps=steps)
        if network is None:
            continue
        result = prune(network)
        inputs = len(layouts[0].inputs)
        signals = (
            rng.uniform(-3, 3, size=(12, inputs)) if task == "retina" else rng.random((12, inputs))
        )
        expected = run(network, signals)
        assert np.array_equal(run(result.network, signals), expected)
        compact, _ = result.compact()
        assert np.allclose(run(compact, signals), expected, rtol=0.0, atol=1e-12)

        assert result.constant_sources == (task != "retina")
        assert np.all(result.effective <= result.kept)
        assert result.effective_connections <= result.kept_connections <= result.connections
        assert result.neurons == network.neurons and result.connections == network.connections
        assert result.summary()["effective_neurons"] == int(result.effective.sum())
        checked += 1
        smaller += result.kept_neurons < result.neurons
    assert checked >= 9
    # Rank-1 edits fill the maze and dual-task matrices, so nothing there is
    # prunable; the retina's one-cell edits leave sparse networks.
    assert (smaller > 0) == (task == "retina")


def test_pruning_keeps_fixed_point_states(data):
    layouts = task_layouts("maze")
    genome = read_genome(data / "maze_champion.xml", layouts)
    network = decode(genome, layouts, steps=2, activation_bits=16)
    result = prune(network)
    assert result.network.activation_bits == 16 and result.compact()[0].activation_bits == 16
    signals = np.random.default_rng(0).random((10, 9))
    assert np.array_equal(run(result.network, signals), run(network, signals))
