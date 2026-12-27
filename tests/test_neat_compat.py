"""The SharpNEAT generation step under neat-python: configs, offspring,
elitism, selection, speciation and the compatibility threshold."""

import random
from collections import Counter
from types import SimpleNamespace

import neat
import numpy as np
import pytest

from k2graph.experiments._common import CONFIG_DIR, load_config
from k2graph.genome import K2Genome
from k2graph.neat_compat import (
    MIN_GENOME_FITNESS,
    K2SpeciesSet,
    SharpNeatReproduction,
    SharpNeatStagnation,
)


def test_shipped_configs_hold_the_paper_configuration():
    for name, edit, shapes, later, elitism, species in (
        ("k2_hardmaze", "rank1", ("xxxy", "xyxy", "xyyy"), "xyxy", 0.1, (48, 50)),
        ("k2_dualtask", "rank1", ("xxxy", "xyxy", "xyyy"), "xyxy", 0.1, (48, 50)),
        ("k2_retina", "cell", ("xyzz",), "xyzx", 0.2, (28, 30)),
    ):
        config = load_config(name)
        assert config.genome_type is K2Genome
        assert config.reproduction_type is SharpNeatReproduction
        assert config.species_set_type is K2SpeciesSet
        assert config.stagnation_type is SharpNeatStagnation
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
        s = config.species_set_config
        assert (s.compatibility_threshold, s.representative) == (1.0, "random")
        assert (s.target_species_min, s.target_species_max) == species
        r = config.reproduction_config
        assert (r.elitism_proportion, r.selection_proportion) == (elitism, 0.8)
        assert (r.offspring_asexual, r.offspring_sexual, r.interspecies_mating) == (0.5, 0.5, 0.01)
        assert config.stagnation_config.dropoff_age == 200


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


def test_config_choices_are_checked():
    with pytest.raises(RuntimeError):
        K2SpeciesSet.parse_config({"compatibility_threshold": "1.0", "representative": "closest"})
    with pytest.raises(RuntimeError):
        K2SpeciesSet.parse_config(
            {"compatibility_threshold": "1.0", "target_species_min": "9", "target_species_max": "8"}
        )


def scored(name="k2_hardmaze", pop_size=200, seed=0, generations=0, **reproduction):
    """A population with random fitness, after some generations of the loop."""
    config = load_config(name, pop_size=pop_size)
    for item, value in reproduction.items():
        setattr(config.reproduction_config, item, value)
    population = neat.Population(config, seed=seed)
    for _ in range(generations):
        score(population)
        step(population)
    score(population)
    return population


def score(population):
    for genome in population.population.values():
        if genome.fitness is None:
            genome.fitness = 0.1 + random.random()


def step(population):
    config = population.config
    population.population = population.reproduction.reproduce(
        config, population.species, config.pop_size, population.generation
    )
    population.species.speciate(config, population.population, population.generation)
    population.generation += 1


def genes(genome):
    return (
        {key: matrix.copy() for key, matrix in genome.nodes.items()},
        {
            key: (link.parent, link.child, link.cell, link.weight)
            for key, link in genome.links.items()
        },
    )


def differences(a, b):
    """How many node genes and link genes differ between two genomes."""
    (nodes_a, links_a), (nodes_b, links_b) = genes(a), genes(b)
    nodes = sum(
        1
        for key in nodes_a.keys() | nodes_b.keys()
        if key not in nodes_a
        or key not in nodes_b
        or not np.array_equal(nodes_a[key], nodes_b[key])
    )
    links = sum(
        1 for key in links_a.keys() | links_b.keys() if links_a.get(key) != links_b.get(key)
    )
    return nodes, links


def test_initial_population_is_split_by_shape():
    population = scored(pop_size=30)
    shapes = [g.shape for g in population.population.values()]
    assert [shapes.count(s) for s in (0, 1, 2)] == [10, 10, 10]
    for species in population.species.species.values():
        assert len({g.shape for g in species.members.values()}) == 1
        assert len({bool(g.links) for g in species.members.values()}) == 1


def test_half_the_offspring_are_one_mutation_and_the_rest_are_unmutated_crossovers():
    asexual = sexual = 0
    for seed in range(3):
        population = scored(seed=seed, generations=3)
        parents = dict(population.population)
        step(population)
        ancestors = population.reproduction.ancestors
        for key, child in population.population.items():
            if key in parents:
                continue
            assert child.fitness is None
            lineage = [parents[k] for k in ancestors[key]]
            if len(lineage) == 1:
                asexual += 1
                # A copy of the parent with one mutation: at most one node
                # gene, or one link gene, or a new node with its link.
                assert child.shape == lineage[0].shape
                assert differences(child, lineage[0]) in ((0, 0), (1, 0), (0, 1), (1, 1))
            else:
                sexual += 1
                first, second = lineage
                assert first is not second
                dominant = first if first.fitness > second.fitness else second
                assert child.shape == dominant.shape
                assert child.nodes.keys() == dominant.nodes.keys()
                assert child.links.keys() == dominant.links.keys()
                # No mutation: every gene is one of the parents', unchanged.
                for node, matrix in child.nodes.items():
                    assert any(
                        np.array_equal(matrix, p.nodes[node]) for p in lineage if node in p.nodes
                    )
                for innovation, link in child.links.items():
                    assert any(link == p.links.get(innovation) for p in lineage)
    total = asexual + sexual
    assert total > 450
    # Half and half, plus the asexual offspring that stand in where a species
    # is too small to mate or rounds up to its one guaranteed offspring.
    assert 0.5 <= asexual / total < 0.62


@pytest.mark.parametrize("name, proportion", [("k2_hardmaze", 0.1), ("k2_retina", 0.2)])
def test_each_species_keeps_its_fittest_as_elite(name, proportion):
    population = scored(name, generations=3)
    before = {key: dict(s.members) for key, s in population.species.species.items()}
    config = population.config
    assert config.reproduction_config.elitism_proportion == proportion
    new = population.reproduction.reproduce(config, population.species, 200, population.generation)

    table = population.species.species
    targets = [s.target_size for s in table.values()]
    assert abs(sum(targets) - 200) <= len(before)
    elites = 0
    for key, species in table.items():
        expected = min(len(before[key]), int(species.target_size * proportion))
        if expected == 0 and species.target_size > 1:
            expected = 1
        assert len(species.members) == species.elite_size == expected > 0
        ranked = sorted(before[key].values(), key=lambda g: -g.fitness)
        assert [g.fitness for g in species.members.values()] == [
            g.fitness for g in ranked[:expected]
        ]
        assert all(new[k] is g and g.fitness is not None for k, g in species.members.items())
        elites += expected
    offspring = [g for g in new.values() if g.fitness is None]
    assert elites + len(offspring) == len(new)
    assert elites >= 0.5 * proportion * 200
    # Offspring per species: half its spare places each way, at least one asexual.
    expected = sum(
        max(1, round((s.target_size - s.elite_size) * 0.5))
        + round((s.target_size - s.elite_size) * 0.5)
        for s in table.values()
    )
    lost = [key for key in before if key not in table]
    assert len(offspring) >= expected and len(offspring) - expected <= len(lost)


def test_species_are_sized_by_mean_fitness():
    population = scored(pop_size=120)
    table = population.species.species
    favoured = next(iter(table))
    for key, species in table.items():
        for genome in species.members.values():
            genome.fitness = 3.0 if key == favoured else 1.0
    reproduction = population.reproduction
    reproduction._update_stats(population.species, 120)
    total = 3.0 + (len(table) - 1)
    for key, species in table.items():
        share = (3.0 if key == favoured else 1.0) / total
        assert species.target_size == round(share * 120)


def test_parents_are_drawn_by_fitness_from_the_top_of_the_species():
    reproduction = SharpNeatReproduction.__new__(SharpNeatReproduction)
    reproduction.reproduction_config = SimpleNamespace(selection_proportion=0.8)
    genomes = [SimpleNamespace(key=i, fitness=float(10 - i)) for i in range(10)]
    species = SimpleNamespace(members={g.key: g for g in genomes})
    species.selection_total = sum(g.fitness for g in genomes[:8])
    random.seed(0)
    draws = Counter(reproduction._select(species).key for _ in range(40000))
    assert set(draws) == set(range(8))  # the weakest fifth is never a parent
    for genome in genomes[:8]:
        expected = genome.fitness / species.selection_total
        assert draws[genome.key] / 40000 == pytest.approx(expected, abs=0.01)


def crossings(population):
    """The parents' species of each sexual offspring of one generation."""
    species_of = dict(population.species.genome_to_species)
    step(population)
    return [
        tuple(species_of[parent] for parent in population.reproduction.ancestors[key])
        for key, child in population.population.items()
        if child.fitness is None and len(population.reproduction.ancestors[key]) == 2
    ]


def test_interspecies_mating_takes_the_second_parent_from_anywhere():
    always = crossings(scored(generations=2, interspecies_mating=1.0))
    assert any(first != second for first, second in always)
    never = crossings(scored(generations=2, interspecies_mating=0.0))
    assert never and all(first == second for first, second in never)


def test_reproduction_needs_positive_fitness():
    population = scored(pop_size=20)
    next(iter(population.population.values())).fitness = 0.0
    with pytest.raises(ValueError):
        step(population)
    assert MIN_GENOME_FITNESS == 1e-7


def test_every_genome_is_in_one_species_through_the_generations():
    population = scored(pop_size=120, seed=2)
    sizes = set()
    for _ in range(12):
        step(population)
        score(population)
        species_set = population.species
        members = [key for s in species_set.species.values() for key in s.members]
        assert sorted(members) == sorted(population.population)
        assert all(s.members for s in species_set.species.values())
        for key, species in species_set.species.items():
            assert species.key == key
            assert all(species_set.genome_to_species[k] == key for k in species.members)
            assert len({g.shape for g in species.members.values()}) == 1
        assert species_set.parent_species.keys() <= population.population.keys()
        sizes.add(len(population.population))
    # The size is a baseline: it moves by a few genomes with the rounding.
    assert all(100 <= size <= 140 for size in sizes)


def test_the_threshold_is_steered_toward_the_species_range():
    config = K2SpeciesSet.parse_config(
        {"compatibility_threshold": "1.0", "target_species_min": "4", "target_species_max": "6"}
    )
    species_set = K2SpeciesSet(config, None)

    def adjust(count):
        species_set.species = dict.fromkeys(range(count))
        return species_set._adjust_threshold(), species_set.compatibility_threshold

    assert adjust(5) == (False, 1.0)
    assert adjust(2) == (True, pytest.approx(0.9))  # too few: down by 0.1
    assert adjust(3) == (True, pytest.approx(0.9 - 0.105))  # still too few: 5 % faster
    assert adjust(9) == (True, pytest.approx(0.795 + 0.0525))  # overshot: half, reversed
    assert adjust(7) == (True, pytest.approx(0.8475 + 0.0525 * 1.05))
    assert adjust(6) == (False, pytest.approx(0.902625))  # in range: the phase ends
    assert adjust(7) == (True, pytest.approx(1.002625))  # a new phase starts at 0.1
    species_set.compatibility_threshold, species_set._adjusting = 50.0, False
    assert adjust(8) == (True, pytest.approx(50.5))  # a new phase far out starts at 1 %
    species_set.compatibility_threshold, species_set._adjusting = 0.05, False
    assert adjust(1) == (True, 0.01)  # never below 0.01


def test_a_changed_threshold_speciates_the_population_again():
    population = scored(pop_size=120, seed=1, generations=4)
    species_set = population.species
    # 48 to 50 species are wanted and there are fewer: the threshold has fallen.
    assert len(species_set.species) < 48
    assert species_set.compatibility_threshold < 1.0
    ages = {key: s.age for key, s in species_set.species.items()}
    assert max(ages.values()) == 4  # a species keeps its age through respeciation
    step(population)
    assert all(s.age <= 5 for s in species_set.species.values())


def test_a_species_that_stops_improving_is_sized_down_unless_it_is_the_champion():
    population = scored(pop_size=60)
    population.config.stagnation_config.dropoff_age = 2
    species_set, reproduction = population.species, population.reproduction
    table = species_set.species
    assert len(table) >= 2
    champion = max(table, key=lambda k: max(g.fitness for g in table[k].members.values()))
    for _ in range(3):
        reproduction._update_stats(species_set, 60)
        assert not any(s.cull_candidate for s in table.values())
        for species in table.values():
            species.age += 1
    reproduction._update_stats(species_set, 60)
    for key, species in table.items():
        mean = sum(g.fitness for g in species.members.values()) / len(species.members)
        assert species.cull_candidate == (key != champion)
        assert species.mean_fitness == pytest.approx(mean * (1.0 if key == champion else 0.01))
    assert table[champion].target_size > 50
