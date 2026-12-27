"""The genome: mutation operators, crossover, distance, founders."""

import math
import random

import numpy as np
import pytest
from helpers import mutated

from k2graph.genome import ROOT, K2Genome, K2GenomeConfig, K2Link


def founder(config, seed=0):
    random.seed(seed)
    genome = K2Genome(1)
    genome.configure_new(config)
    return genome


def snapshot(genome):
    return (
        {k: m.copy() for k, m in genome.nodes.items()},
        {k: (link.parent, link.child, link.cell, link.weight) for k, link in genome.links.items()},
    )


def changes(before, after):
    """How many genes differ between two snapshots."""
    nodes = sum(
        1
        for k in before[0].keys() | after[0].keys()
        if k not in before[0] or k not in after[0] or not np.array_equal(before[0][k], after[0][k])
    )
    links = sum(
        1 for k in before[1].keys() | after[1].keys() if before[1].get(k) != after[1].get(k)
    )
    return nodes, links


def test_config_rejects_unknown_items_and_bad_choices():
    with pytest.raises(RuntimeError):
        K2GenomeConfig({"sticky_zeros": "1"})
    with pytest.raises(RuntimeError):
        K2GenomeConfig({"matrix_edit": "dense"})
    with pytest.raises(RuntimeError):
        K2GenomeConfig({"founder_shapes": "xy"})  # 16 x 16 matrices need 4 halvings


def test_founder_is_a_zero_root_mutated_once(maze_config):
    for seed in range(20):
        genome = founder(maze_config, seed)
        # One mutation of a lone zero root: at most the root changed, or one
        # all-ones child was added on a weight-1 link.
        assert set(genome.nodes) in ({ROOT}, {ROOT, 2})
        assert len(genome.links) == len(genome.nodes) - 1
        assert genome.longest_path() <= 1


def test_founders_are_dealt_over_the_shapes_in_turn(maze_config):
    assert maze_config.shapes == ("xxxy", "xyxy", "xyyy")
    shapes = [founder(maze_config, seed).shape for seed in range(7)]
    assert shapes == [0, 1, 2, 0, 1, 2, 0]


def test_one_mutation_changes_at_most_one_thing(maze_config):
    genome = mutated(maze_config, seed=3, mutations=40)
    random.seed(99)
    for _ in range(300):
        before = snapshot(genome)
        genome.mutate(maze_config)
        nodes, links = changes(before, snapshot(genome))
        # A matrix edit or cell clear touches one node; a weight step or a
        # link addition one link; a node addition one node and its link.
        assert (nodes, links) in ((0, 0), (1, 0), (0, 1), (1, 1))


def test_mutation_kinds_follow_the_roulette(maze_config, monkeypatch):
    genome = mutated(maze_config, seed=1, mutations=60)
    counts = dict.fromkeys(("node", "link", "matrix", "weight", "clear"), 0)
    for kind, method in (
        ("node", "mutate_add_node"),
        ("link", "mutate_add_link"),
        ("matrix", "mutate_matrix"),
        ("weight", "mutate_link_weight"),
        ("clear", "mutate_clear_cell"),
    ):
        monkeypatch.setattr(
            K2Genome,
            method,
            lambda self, config, kind=kind: counts.__setitem__(kind, counts[kind] + 1),
        )
    assert genome.links  # the link-weight step is in the mix
    random.seed(5)
    n = 20000
    for _ in range(n):
        genome.mutate(maze_config)
    assert sum(counts.values()) == n
    assert counts["node"] / n == pytest.approx(0.02 / 0.99, abs=0.004)
    assert counts["link"] / n == pytest.approx(0.03 / 0.99, abs=0.004)
    edits = counts["matrix"] + counts["weight"] + counts["clear"]
    assert edits / n == pytest.approx(0.94 / 0.99, abs=0.006)
    assert counts["matrix"] / edits == pytest.approx(0.5 / 1.01, abs=0.012)
    assert counts["weight"] / edits == pytest.approx(0.5 / 1.01, abs=0.012)
    assert counts["clear"] / edits == pytest.approx(0.01 / 1.01, abs=0.004)


def test_rank1_edit_is_a_rank_one_change_of_the_whole_matrix(maze_config):
    maze_config.rank1_share = 1.0
    genome = founder(maze_config)
    before = genome.nodes[ROOT].copy()
    genome.mutate_matrix(maze_config)
    delta = genome.nodes[ROOT] - before
    assert np.linalg.matrix_rank(delta) == 1
    assert np.count_nonzero(delta) == delta.size


def test_rank1_share_mixes_in_the_one_cell_step(maze_config):
    genome = founder(maze_config)
    random.seed(2)
    touched = []
    for _ in range(400):
        before = genome.nodes[ROOT].copy()
        genome.mutate_matrix(maze_config)
        touched.append(np.count_nonzero(genome.nodes[ROOT] - before))
    assert set(touched) == {1, 256}
    assert touched.count(256) / 400 == pytest.approx(0.9, abs=0.05)


def test_cell_edit_steps_one_cell(retina_config):
    assert retina_config.matrix_edit == "cell"
    genome = founder(retina_config)
    random.seed(4)
    steps = []
    for _ in range(2000):
        before = genome.nodes[ROOT].copy()
        genome.mutate_matrix(retina_config)
        delta = genome.nodes[ROOT] - before
        assert np.count_nonzero(delta) == 1
        steps.append(delta.sum())
    assert np.std(steps) == pytest.approx(0.5, rel=0.1)


def test_add_node_adds_an_all_ones_child_on_a_weight_one_link(maze_config):
    genome = K2Genome(1)
    genome.nodes = {ROOT: np.arange(256.0).reshape(16, 16)}
    maze_config.registry.node_id(0, 0)
    random.seed(0)
    genome.mutate_add_node(maze_config)
    (link,) = genome.links.values()
    assert link.parent == ROOT and link.weight == 1.0
    assert np.array_equal(genome.nodes[link.child], np.ones((16, 16)))
    assert link.child == maze_config.registry.node_id(link.cell, ROOT)


def test_add_node_on_a_linked_cell_gets_weight_zero(maze_config):
    registry = maze_config.registry
    registry.node_id(0, 0)
    genome = K2Genome(1)
    other = registry.node_id(7, ROOT)  # node 2, the child of cell 7
    genome.nodes = {ROOT: np.ones((16, 16)), other: np.ones((16, 16))}
    # Node 2 already refines cell 5, so cell 5's own child joins at weight 0.
    genome.links = {1: K2Link(registry.link_innovation(5, ROOT, other), ROOT, other, 5, 0.3)}
    for seed in range(4000):
        random.seed(seed)
        genome.mutate_add_node(maze_config)
        if len(genome.nodes) == 3:
            break
    new = [link for link in genome.links.values() if link.child != other]
    assert len(new) == 1
    assert new[0].weight == (0.0 if new[0].cell == 5 else 1.0)


def test_add_node_declines_past_max_depth(maze_config):
    assert maze_config.max_depth == 1
    genome = mutated(maze_config, seed=7, mutations=0)
    random.seed(1)
    for _ in range(3000):
        genome.mutate_add_node(maze_config)
    assert len(genome.nodes) > 5
    assert genome.longest_path() == 1
    assert all(link.parent == ROOT for link in genome.links.values())


def test_add_link_never_closes_a_cycle_but_may_pass_max_depth(maze_config):
    deepest = 0
    for seed in range(30):
        genome = mutated(maze_config, seed=seed, mutations=20)
        random.seed(seed)
        for _ in range(200):
            genome.mutate_add_node(maze_config)
            genome.mutate_add_link(maze_config)
        deepest = max(deepest, genome.longest_path())  # terminates: no cycle
        for link in genome.links.values():
            assert link.parent != link.child
            assert not genome._reaches(link.child, link.parent)
    assert deepest > maze_config.max_depth


def test_clear_cell_zeroes_one_nonzero_cell(maze_config):
    genome = mutated(maze_config, seed=2, mutations=10)
    before = sum(np.count_nonzero(m) for m in genome.nodes.values())
    assert before > 0
    genome.mutate_clear_cell(maze_config)
    assert sum(np.count_nonzero(m) for m in genome.nodes.values()) == before - 1


def linked(shape, links):
    genome = K2Genome(1)
    genome.shape = shape
    genome.links = {i: K2Link(i, ROOT, 2, 0, w) for i, w in links.items()}
    return genome


def test_distance(maze_config):
    a = linked(0, {1: 1.0, 2: 0.5, 4: 0.0})
    b = linked(0, {1: 0.0, 3: 0.0, 5: 0.0, 6: 0.0})
    # Matching: 1 (|dw| = 1). Disjoint (<= min(4, 6) = 4): 2, 4 of a and 3 of
    # b. Excess: 5, 6. Normalised by the larger gene count, 4.
    expected = 2.0 * 3 / 4 + 1.0 * 2 / 4 + 0.4 * 1.0
    assert a.distance(b, maze_config) == pytest.approx(expected)
    assert b.distance(a, maze_config) == pytest.approx(expected)
    assert a.distance(a, maze_config) == 0.0


def test_distance_separates_shapes_and_linked_from_unlinked(maze_config):
    assert linked(0, {}).distance(linked(0, {}), maze_config) == 0.0
    assert linked(0, {}).distance(linked(1, {}), maze_config) == math.inf
    assert linked(0, {1: 1.0}).distance(linked(0, {}), maze_config) == math.inf
    assert linked(0, {1: 1.0}).distance(linked(1, {1: 1.0}), maze_config) == math.inf


def test_crossover_keeps_the_fitter_parents_genes(maze_config):
    strong = mutated(maze_config, seed=11, mutations=120, key=1)
    weak = mutated(maze_config, seed=12, mutations=120, key=2)
    weak.shape = strong.shape
    strong.fitness, weak.fitness = 2.0, 1.0
    random.seed(0)
    child = K2Genome(3)
    child.configure_crossover(weak, strong, maze_config)
    assert child.shape == strong.shape
    assert set(child.nodes) == set(strong.nodes) and set(child.links) == set(strong.links)
    for node, matrix in child.nodes.items():
        assert any(
            np.array_equal(matrix, parent.nodes[node])
            for parent in (strong, weak)
            if node in parent.nodes
        )
    # Some shared gene came from the weaker parent, and the child owns its copies.
    assert not np.array_equal(child.nodes[ROOT], strong.nodes[ROOT]) or len(child.nodes) > 1
    child.nodes[ROOT][0, 0] += 1.0
    assert child.nodes[ROOT][0, 0] != strong.nodes[ROOT][0, 0]


def test_crossover_mixes_nothing_between_shapes(maze_config):
    strong = mutated(maze_config, seed=11, mutations=60, key=1)
    weak = mutated(maze_config, seed=12, mutations=60, key=2)
    strong.shape, weak.shape = 0, 2
    strong.fitness, weak.fitness = 2.0, 1.0
    child = K2Genome(3)
    child.configure_crossover(strong, weak, maze_config)
    assert child.shape == 0
    assert all(np.array_equal(child.nodes[n], strong.nodes[n]) for n in strong.nodes)
    assert {k: link.weight for k, link in child.links.items()} == {
        k: link.weight for k, link in strong.links.items()
    }
