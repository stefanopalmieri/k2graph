"""Genome and population files."""

import numpy as np
import pytest
from helpers import mutated

from k2graph.files import read_genome, read_population, write_genome


def test_read_a_csharp_champion(data, maze_layouts):
    genome = read_genome(data / "maze_champion.xml", maze_layouts)
    assert genome.key == 195 and genome.shape == 1
    assert genome.fitness == 3.773484470863453
    assert set(genome.nodes) == {1, 2} and genome.nodes[1].shape == (16, 16)
    (link,) = genome.links.values()
    assert (link.innovation, link.parent, link.child) == (1, 1, 2)


def test_read_a_csharp_population(data, maze_layouts):
    genomes, registry, generation = read_population(data / "maze_pop.xml", maze_layouts)
    assert generation == 30 and len(genomes) == 14
    assert registry.nodes[0, 0] == 1
    # Every gene of every genome is numbered by the saved registry.
    for genome in genomes:
        for link in genome.links.values():
            assert registry.links[link.cell, link.parent, link.child] == link.innovation
    # New structure continues the numbering.
    assert registry.node_id(999, 1) == len(registry.nodes)


def test_a_file_must_be_of_the_right_kind_and_layout(data, maze_layouts, retina_layouts):
    with pytest.raises(ValueError):
        read_genome(data / "maze_pop.xml")
    with pytest.raises(ValueError):
        read_population(data / "maze_champion.xml")
    with pytest.raises(ValueError):
        read_genome(data / "maze_champion.xml", retina_layouts)
    assert read_genome(data / "maze_champion.xml").shape == 1  # unchecked without layouts


def test_write_then_read_gives_the_same_genome(tmp_path, maze_config, maze_layouts):
    genome = mutated(maze_config, seed=8, mutations=200, key=42)
    genome.fitness = 1.0 / 3.0
    assert genome.links
    path = tmp_path / "genome.xml"
    write_genome(genome, path, maze_layouts)
    back = read_genome(path, maze_layouts)
    assert (back.key, back.shape, back.fitness) == (42, genome.shape, genome.fitness)
    assert back.nodes.keys() == genome.nodes.keys()
    assert all(np.array_equal(back.nodes[n], genome.nodes[n]) for n in genome.nodes)
    assert back.links == genome.links


def test_a_csharp_file_survives_a_python_round_trip(tmp_path, data, maze_layouts):
    genome = read_genome(data / "maze_champion.xml", maze_layouts)
    write_genome(genome, tmp_path / "copy.xml", maze_layouts)
    copy = read_genome(tmp_path / "copy.xml", maze_layouts)
    assert all(np.array_equal(copy.nodes[n], genome.nodes[n]) for n in genome.nodes)
    assert copy.links == genome.links
