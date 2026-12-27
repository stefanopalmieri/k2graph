"""The neat-python side: config loading, speciation, spawn adjustment."""

import random

import neat
import pytest

from k2graph.experiments._common import CONFIG_DIR, load_config
from k2graph.genome import K2Genome
from k2graph.neat_compat import BalancedReproduction, K2SpeciesSet


def test_shipped_configs_hold_the_paper_configuration():
    for name, edit, shapes, later in (
        ("k2_hardmaze", "rank1", ("xxxy", "xyxy", "xyyy"), "xyxy"),
        ("k2_dualtask", "rank1", ("xxxy", "xyxy", "xyyy"), "xyxy"),
        ("k2_retina", "cell", ("xyzz",), "xyzx"),
    ):
        config = load_config(name)
        assert config.genome_type is K2Genome
        assert config.reproduction_type is BalancedReproduction
        assert config.species_set_type is K2SpeciesSet
        assert config.pop_size == 300
        g = config.genome_config
        assert (g.parameter_edit_prob, g.add_link_prob, g.add_node_prob) == (0.94, 0.03, 0.02)
        assert (g.matrix_edit_rate, g.link_weight_rate, g.clear_cell_rate) == (0.5, 0.5, 0.01)
        assert (g.matrix_edit, g.rank1_share, g.rank1_step, g.weight_step) == (edit, 0.9, 1.0, 0.5)
        assert (g.axis_size, g.max_depth, g.decode) == (16, 1, "adaptive")
        assert (g.shapes, g.later_levels) == (shapes, later)
        assert (
            g.compatibility_disjoint_coefficient,
            g.compatibility_excess_coefficient,
            g.compatibility_weight_coefficient,
        ) == (2.0, 1.0, 0.4)
        assert config.species_set_config.compatibility_threshold == 1.0
        assert config.species_set_config.representative == "random"


def test_the_defaults_of_the_genome_config_are_the_maze_config():
    shipped = load_config("k2_hardmaze").genome_config
    default = K2Genome.parse_config({})
    for parameter in default._params:
        assert getattr(default, parameter.name) == getattr(shipped, parameter.name)


def test_load_config_takes_a_path_and_a_population_size(tmp_path):
    path = tmp_path / "mine.ini"
    path.write_text((CONFIG_DIR / "k2_retina.ini").read_text())
    config = load_config(path, pop_size=17)
    assert config.pop_size == 17 and config.genome_config.matrix_edit == "cell"
    with pytest.raises(FileNotFoundError):
        load_config("no_such_config")


def test_initial_population_is_split_by_shape():
    config = load_config("k2_hardmaze", pop_size=30)
    population = neat.Population(config, seed=0)
    shapes = [g.shape for g in population.population.values()]
    assert [shapes.count(s) for s in (0, 1, 2)] == [10, 10, 10]
    for species in population.species.species.values():
        assert len({g.shape for g in species.members.values()}) == 1
        assert len({bool(g.links) for g in species.members.values()}) == 1


def speciated(representative: str):
    config = load_config("k2_hardmaze", pop_size=60)
    config.species_set_config.representative = representative
    population = neat.Population(config, seed=3)
    return population.species.species


def test_representative_is_a_member_and_random_when_asked():
    closest, drawn = speciated("closest"), speciated("random")
    assert closest.keys() == drawn.keys()
    for key in closest:
        # Same seed, same founders, same partition; only the representative differs.
        assert closest[key].members.keys() == drawn[key].members.keys()
        assert drawn[key].representative in drawn[key].members.values()
    # First-generation species are represented by their first genome unless drawn.
    assert all(s.representative.key == min(s.members) for s in closest.values())
    assert any(s.representative.key != min(s.members) for s in drawn.values())
    with pytest.raises(RuntimeError):
        K2SpeciesSet.parse_config({"compatibility_threshold": "1.0", "representative": "champion"})


@pytest.mark.parametrize(
    "amounts, pop_size",
    [([296, 2, 2, 2, 2, 2, 2], 300), ([1, 1, 1], 10), ([4, 4, 4], 12), ([100, 3, 2], 20)],
)
def test_spawn_adjustment_always_reaches_the_population_size(amounts, pop_size):
    reproduction = BalancedReproduction.__new__(BalancedReproduction)
    adjusted = reproduction._adjust_spawn_exact(list(amounts), pop_size, 2)
    assert sum(adjusted) == pop_size
    assert all(a >= min(2, b) for a, b in zip(adjusted, amounts, strict=True))


def test_spawn_adjustment_removes_more_than_one_per_species():
    """The case stock neat-python gives up on: the excess exceeds the species count."""
    from neat.reproduction import DefaultReproduction

    amounts = [306, 2, 2, 2]
    stock = DefaultReproduction.__new__(DefaultReproduction)
    with pytest.raises(RuntimeError):
        stock._adjust_spawn_exact(list(amounts), 300, 2)
    ours = BalancedReproduction.__new__(BalancedReproduction)
    assert ours._adjust_spawn_exact(list(amounts), 300, 2) == [294, 2, 2, 2]
    with pytest.raises(RuntimeError):
        ours._adjust_spawn_exact([2, 2, 2], 5, 2)


def test_reproduction_keeps_shapes_and_population_size():
    config = load_config("k2_hardmaze", pop_size=30)
    population = neat.Population(config, seed=1)
    random.seed(1)
    for generation in range(5):
        for genome in population.population.values():
            genome.fitness = random.random()
        population.population = population.reproduction.reproduce(
            config, population.species, config.pop_size, generation
        )
        population.species.speciate(config, population.population, generation)
        assert len(population.population) == 30
        for species in population.species.species.values():
            assert len({g.shape for g in species.members.values()}) == 1
