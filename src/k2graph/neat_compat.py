"""SharpNEAT's generation step as neat-python reproduction, species and
stagnation classes.

The paper's runs use the evolution loop of SharpNEAT 1 (``EvolutionAlgorithm``
and ``Population`` in the C# repository). neat-python's own loop makes
offspring differently, so the experiments plug these three classes into
``neat.Config`` instead of neat-python's defaults:

- :class:`SharpNeatStagnation` marks species that have not improved for
  ``dropoff_age`` generations.
- :class:`SharpNeatReproduction` sizes the species, keeps each one's elite and
  makes the offspring: an asexual offspring is a copy of one parent with one
  mutation, a sexual offspring a crossover without mutation.
- :class:`K2SpeciesSet` places the offspring in species and steers the
  compatibility threshold toward a range of species counts.

One generation, as ``neat.Population`` and :func:`k2graph.runner.evolve` drive
it: score every genome, call ``reproduce`` (species sizes, offspring, trim to
the elite), then ``speciate`` (place the offspring, adjust the threshold).
Fitness must be positive; the runner floors it at
:data:`MIN_GENOME_FITNESS`.

The population size is a baseline: species sizes are rounded one by one, so
the actual size varies by a few genomes from generation to generation.
"""

from __future__ import annotations

import random
from itertools import count

from neat.config import ConfigParameter, DefaultClassConfig
from neat.species import Species

__all__ = [
    "MIN_GENOME_FITNESS",
    "K2SpeciesSet",
    "SharpNeatReproduction",
    "SharpNeatStagnation",
]

#: The least fitness a genome can have, given to genomes that do not decode.
MIN_GENOME_FITNESS = 1e-7

REPRESENTATIVES = ("random", "first")


def _ordered(species: Species) -> list:
    """A species' genomes, fittest first (its members are kept in that order)."""
    return list(species.members.values())


class SharpNeatStagnation(DefaultClassConfig):
    """Species drop-off.

    A species whose best fitness has not risen for more than ``dropoff_age``
    generations becomes a cull candidate, and a cull candidate's mean fitness
    counts for a hundredth when the species are sized. The mark stays unless
    the species holds the population's best fitness: a lone champion species
    is pardoned, and when every champion species is marked one of them, drawn
    at random, is.
    """

    @classmethod
    def parse_config(cls, param_dict):
        return DefaultClassConfig(
            param_dict, [ConfigParameter("dropoff_age", int, 200)], "SharpNeatStagnation"
        )

    def __init__(self, config, reporters):
        self.stagnation_config = config
        self.reporters = reporters

    def update(self, species_set) -> None:
        """Mark and pardon cull candidates. Members must be fittest first."""
        marked = False
        best = float("-inf")
        for species in species_set.species.values():
            fitness = _ordered(species)[0].fitness
            best = max(best, fitness)
            if fitness > species.max_fitness_ever:
                species.max_fitness_ever = fitness
                species.age_at_last_improvement = species.age
            elif species.age - species.age_at_last_improvement > self.stagnation_config.dropoff_age:
                species.cull_candidate = True
                marked = True
        if not marked:
            return
        champions = [s for s in species_set.species.values() if _ordered(s)[0].fitness == best]
        if len(champions) == 1:
            pardoned = champions[0] if champions[0].cull_candidate else None
        elif all(s.cull_candidate for s in champions):
            pardoned = champions[int(random.random() * len(champions))]
        else:
            pardoned = None
        if pardoned is not None:
            pardoned.cull_candidate = False
            pardoned.age_at_last_improvement = pardoned.age


class SharpNeatReproduction(DefaultClassConfig):
    """Species sizes, elitism and offspring, as SharpNEAT makes them.

    Each species gets a target size in proportion to its mean fitness. Its
    elite, the fittest ``floor(target * elitism_proportion)`` genomes (at
    least one if the target is above one), survives unchanged. For the rest
    of its target it makes ``offspring_asexual`` of the difference as asexual
    offspring (at least one) and ``offspring_sexual`` as sexual offspring:

    - asexual: a copy of one parent, mutated once;
    - sexual: a crossover of two different parents, not mutated. With
      probability ``interspecies_mating`` the second parent is drawn from the
      whole population. A species of one genome makes an asexual offspring
      instead, and so does a pair of draws that gives the same genome five
      times; a species of two mates its two genomes.

    Parents are drawn by roulette wheel, in proportion to fitness, from the
    fittest ``selection_proportion`` of the species. A species whose target
    is zero is removed before any offspring is made.
    """

    @classmethod
    def parse_config(cls, param_dict):
        return DefaultClassConfig(
            param_dict,
            [
                ConfigParameter("elitism_proportion", float, 0.1),
                ConfigParameter("selection_proportion", float, 0.8),
                ConfigParameter("offspring_asexual", float, 0.5),
                ConfigParameter("offspring_sexual", float, 0.5),
                ConfigParameter("interspecies_mating", float, 0.01),
            ],
            "SharpNeatReproduction",
        )

    def __init__(self, config, reporters, stagnation):
        self.reproduction_config = config
        self.reporters = reporters
        self.stagnation = stagnation
        self.genome_indexer = count(1)
        self.ancestors: dict[int, tuple[int, ...]] = {}
        # The population in list order: the elites species by species, then
        # the offspring. The interspecies roulette wheel walks it.
        self._order: list[int] = []
        self._selection_total = 0.0

    def create_new(self, genome_type, genome_config, num_genomes):
        genomes = {}
        for _ in range(num_genomes):
            key = next(self.genome_indexer)
            genome = genome_type(key)
            genome.configure_new(genome_config)
            genomes[key] = genome
            self.ancestors[key] = ()
        self._order = list(genomes)
        return genomes

    # -- sizing --------------------------------------------------------------

    def _update_stats(self, species_set, pop_size: int) -> None:
        """Sort every species, total its fitness and set its target and elite."""
        settings = self.reproduction_config
        table = species_set.species
        for species in table.values():
            members = sorted(species.members.values(), key=lambda g: -g.fitness)
            if members[-1].fitness <= 0.0:
                raise ValueError("fitness must be positive; floor it at MIN_GENOME_FITNESS")
            species.members = {g.key: g for g in members}
        self.stagnation.update(species_set)

        total_mean = 0.0
        self._selection_total = 0.0
        structure = genomes = 0
        for species in table.values():
            members = _ordered(species)
            selected = int(max(1.0, round(len(members) * settings.selection_proportion)))
            species.selection_total = sum(g.fitness for g in members[:selected])
            species.mean_fitness = sum(g.fitness for g in members) / len(members)
            if species.cull_candidate:
                species.mean_fitness *= 0.01
            total_mean += species.mean_fitness
            self._selection_total += species.selection_total
            structure += sum(sum(g.size()) for g in members)
            genomes += len(members)
        species_set.complexity = structure / genomes

        for species in table.values():
            target = int(round(species.mean_fitness / total_mean * pop_size))
            elite = min(len(species.members), int(target * settings.elitism_proportion))
            if elite == 0 and target > 1:
                elite = 1
            species.target_size, species.elite_size = target, elite

    def _genome_list(self, species_set) -> list:
        """The living genomes in list order."""
        living = {g.key: g for s in species_set.species.values() for g in _ordered(s)}
        order = [key for key in self._order if key in living]
        if len(order) != len(living):
            order = list(living)
        return [living[key] for key in order]

    # -- selection -----------------------------------------------------------

    @staticmethod
    def _roulette(genomes: list, total: float):
        """The first genome at which the running fitness reaches a draw in
        [0, total)."""
        value = random.random() * total
        running = 0.0
        for genome in genomes:
            running += genome.fitness
            if value <= running:
                return genome
        return genomes[-1]

    def _select(self, species: Species):
        return self._roulette(_ordered(species), species.selection_total)

    # -- offspring -----------------------------------------------------------

    def _asexual(self, parent, config):
        child = config.genome_type(next(self.genome_indexer))
        child.configure_crossover(parent, parent, config.genome_config)
        child.mutate(config.genome_config)
        self.ancestors[child.key] = (parent.key,)
        return child

    def _sexual(self, parent1, parent2, config):
        child = config.genome_type(next(self.genome_indexer))
        child.configure_crossover(parent1, parent2, config.genome_config)
        self.ancestors[child.key] = (parent1.key, parent2.key)
        return child

    def reproduce(self, config, species_set, pop_size, generation):
        """Replace the scored population by its elites and their offspring.

        The species keep their elites; the offspring are returned with them,
        unplaced, and their parents' species are noted in
        ``species_set.parent_species`` for :meth:`K2SpeciesSet.speciate`.
        """
        settings = self.reproduction_config
        table = species_set.species
        species_of = species_set.genome_to_species

        self._update_stats(species_set, pop_size)
        for species in table.values():
            species.age += 1
        extinct = [key for key, species in table.items() if species.target_size == 0]
        if extinct:
            for key in extinct:
                del table[key]
            self._order = []
            self._update_stats(species_set, pop_size)
        population = self._genome_list(species_set)

        offspring = []
        for key, species in table.items():
            spare = species.target_size - species.elite_size
            for _ in range(max(1, int(round(spare * settings.offspring_asexual)))):
                offspring.append((self._asexual(self._select(species), config), key, -1))

        for key, species in table.items():
            members = _ordered(species)
            spare = species.target_size - species.elite_size
            for _ in range(int(round(spare * settings.offspring_sexual))):
                if random.random() < settings.interspecies_mating:
                    parent1 = members[0] if len(members) == 1 else self._select(species)
                    pool, total = population, self._selection_total
                elif len(members) == 1:
                    offspring.append((self._asexual(members[0], config), key, -1))
                    continue
                elif len(members) == 2:
                    offspring.append((self._sexual(members[0], members[1], config), key, key))
                    continue
                else:
                    parent1 = self._select(species)
                    pool, total = members, species.selection_total
                parent2 = self._roulette(pool, total)
                for _ in range(4):
                    if parent2 is not parent1:
                        break
                    parent2 = self._roulette(pool, total)
                if parent2 is parent1:
                    offspring.append((self._asexual(parent1, config), species_of[parent1.key], -1))
                else:
                    child = self._sexual(parent1, parent2, config)
                    offspring.append((child, species_of[parent1.key], species_of[parent2.key]))

        # Trim every species back to its elite; one without an elite goes.
        for key in [key for key, species in table.items() if species.elite_size == 0]:
            del table[key]
        new_population = {}
        for species in table.values():
            species.members = dict(list(species.members.items())[: species.elite_size])
            new_population.update(species.members)
        for child, first, second in offspring:
            new_population[child.key] = child
            species_set.parent_species[child.key] = (first, second)
        self._order = list(new_population)
        return new_population


class K2SpeciesSet(DefaultClassConfig):
    """Speciation, as SharpNEAT does it.

    A genome joins the first species it is compatible with, trying its
    parents' species first and then the others in order; if there is none it
    founds a species. It is compatible with a species if its distance to one
    member is below the compatibility threshold: a member drawn at random for
    each test (``representative = random``, the paper's setting) or the
    species' first member (``first``).

    After the offspring are placed the threshold is adjusted to keep the
    number of species within ``target_species_min`` to ``target_species_max``:
    it steps by 0.1 (or 1 % of the threshold if larger) toward the range, the
    step growing by 5 % for each further generation out of range on the same
    side and halving and reversing when the count crosses to the other side.
    Whenever the threshold changes, and whenever the mean genome size has
    moved by more than 5 % since the last time, the whole population is
    speciated again from scratch.
    """

    @classmethod
    def parse_config(cls, param_dict):
        config = DefaultClassConfig(
            param_dict,
            [
                ConfigParameter("compatibility_threshold", float),
                ConfigParameter("target_species_min", int, 6),
                ConfigParameter("target_species_max", int, 10),
                ConfigParameter("representative", str, "random"),
            ],
            "K2SpeciesSet",
        )
        if config.representative not in REPRESENTATIVES:
            raise RuntimeError(
                f"representative must be one of {REPRESENTATIVES}, got {config.representative!r}"
            )
        if config.target_species_min > config.target_species_max:
            raise RuntimeError("target_species_min is above target_species_max")
        return config

    def __init__(self, config, reporters):
        self.species_set_config = config
        self.reporters = reporters
        self.indexer = count(1)
        self.species: dict[int, Species] = {}
        self.genome_to_species: dict[int, int] = {}
        #: The species of each genome's parents, (-1, -1) for a founder.
        self.parent_species: dict[int, tuple[int, int]] = {}
        #: The current threshold; the configured one is where it starts.
        self.compatibility_threshold = config.compatibility_threshold
        #: Mean nodes + links per genome of the last scored population, set
        #: by the reproduction.
        self.complexity: float | None = None
        self._complexity_at_last_speciation: float | None = None
        self._adjusting = False
        self._delta = 0.0

    def get_species_id(self, individual_id):
        return self.genome_to_species[individual_id]

    def get_species(self, individual_id):
        return self.species[self.genome_to_species[individual_id]]

    # -- placing genomes -----------------------------------------------------

    def _new_species(self, key: int) -> Species:
        species = Species(key, 0)
        species.age = 0
        species.age_at_last_improvement = 0
        species.max_fitness_ever = 0.0
        species.cull_candidate = False
        return species

    def _compatible(self, genome, species: Species, genome_config) -> bool:
        members = _ordered(species)
        if self.species_set_config.representative == "random":
            other = members[random.randrange(len(members))]
        else:
            other = members[0]
        return genome.distance(other, genome_config) < self.compatibility_threshold

    def _find_species(self, genome, genome_config) -> Species | None:
        parents = []
        for key in self.parent_species.get(genome.key, (-1, -1)):
            species = self.species.get(key) if key != -1 else None
            if species is not None:
                if self._compatible(genome, species, genome_config):
                    return species
                parents.append(species)
        for species in self.species.values():
            if not any(species is parent for parent in parents) and self._compatible(
                genome, species, genome_config
            ):
                return species
        return None

    def _place(self, genome, species: Species) -> None:
        self.species[species.key] = species
        species.members[genome.key] = genome
        self.genome_to_species[genome.key] = species.key

    def _respeciate(self, population, genome_config) -> None:
        """Speciate everything again. A species survives, with its age and
        record, if one of its genomes founds a species before that species'
        number is taken."""
        old = self.species
        for species in old.values():
            species.members = {}
        self.species = {}
        for genome in population.values():
            species = self._find_species(genome, genome_config)
            if species is None:
                key = self.genome_to_species[genome.key]
                species = self._new_species(next(self.indexer)) if key in self.species else old[key]
            self._place(genome, species)

    # -- the threshold -------------------------------------------------------

    def _adjust_threshold(self) -> bool:
        """Step the threshold toward the target range. True if it moved."""
        settings = self.species_set_config
        if len(self.species) < settings.target_species_min:
            direction = -1.0
        elif len(self.species) > settings.target_species_max:
            direction = 1.0
        else:
            self._adjusting = False
            return False
        if not self._adjusting:
            self._adjusting = True
            self._delta = direction * max(0.1, self.compatibility_threshold * 0.01)
        elif self._delta * direction > 0.0:
            self._delta *= 1.05
        else:
            self._delta *= -0.5
        self.compatibility_threshold += self._delta
        if direction < 0.0:
            self.compatibility_threshold = max(0.01, self.compatibility_threshold)
        return True

    def speciate(self, config, population, generation):
        """Place the genomes that have no species, then adjust the threshold."""
        genome_config = config.genome_config
        first = not self.species
        placed = {key for species in self.species.values() for key in species.members}
        self.genome_to_species = {
            key: value for key, value in self.genome_to_species.items() if key in placed
        }
        for key, genome in population.items():
            if key not in placed:
                species = self._find_species(genome, genome_config)
                if species is None:
                    species = self._new_species(next(self.indexer))
                self._place(genome, species)
        self.parent_species = {
            key: value for key, value in self.parent_species.items() if key in population
        }
        if first:
            sizes = [sum(genome.size()) for genome in population.values()]
            self.complexity = self._complexity_at_last_speciation = sum(sizes) / len(sizes)
            return

        again = self._adjust_threshold()
        if not again:
            last = self._complexity_at_last_speciation
            change = abs(self.complexity - last)
            if change > 0.05 * last:
                again = True
                self._complexity_at_last_speciation = self.complexity
        if again:
            self._respeciate(population, genome_config)
