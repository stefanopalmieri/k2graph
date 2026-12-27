"""The two places where the K² experiments depart from stock neat-python.

:class:`K2SpeciesSet` adds the choice of a random species representative.
:class:`BalancedReproduction` replaces a spawn-count adjustment that can fail
on very uneven species. Everything else (fitness sharing, spawn allocation,
stagnation, the dynamic compatibility threshold, parent selection) is
neat-python's own, configured in the experiments' ``.ini`` files.
"""

from __future__ import annotations

import random

from neat.config import ConfigParameter, DefaultClassConfig
from neat.reproduction import DefaultReproduction
from neat.species import DefaultSpeciesSet

__all__ = ["BalancedReproduction", "K2SpeciesSet"]

REPRESENTATIVES = ("closest", "random")


class K2SpeciesSet(DefaultSpeciesSet):
    """``DefaultSpeciesSet`` with a configurable species representative.

    neat-python carries a species into the next generation through its
    representative: the new genome closest to the old representative becomes
    the new one, and every other genome joins the species whose
    representative is nearest, if within the compatibility threshold.

    ``representative = closest`` is that behaviour unchanged. With
    ``representative = random`` the representative a species hands to the
    next generation is a member drawn at random after each speciation, so a
    species is located by a random member instead of by a lineage of nearest
    neighbours.
    """

    @classmethod
    def parse_config(cls, param_dict):
        config = DefaultClassConfig(
            param_dict,
            [
                ConfigParameter("compatibility_threshold", float),
                ConfigParameter("target_num_species", str, "none"),
                ConfigParameter("threshold_adjust_rate", float, 0.1),
                ConfigParameter("threshold_min", float, 0.1),
                ConfigParameter("threshold_max", float, 100.0),
                ConfigParameter("representative", str, "closest"),
            ],
            "K2SpeciesSet",
        )
        if config.representative not in REPRESENTATIVES:
            raise RuntimeError(
                f"representative must be one of {REPRESENTATIVES}, got {config.representative!r}"
            )
        return config

    def speciate(self, config, population, generation):
        super().speciate(config, population, generation)
        if self.species_set_config.representative == "random":
            for key in sorted(self.species):
                species = self.species[key]
                species.representative = species.members[random.choice(sorted(species.members))]


class BalancedReproduction(DefaultReproduction):
    """``DefaultReproduction`` with a spawn adjustment that always terminates.

    After allocating offspring to species, neat-python adjusts the counts to
    sum to the population size. When it has to remove offspring it takes at
    most one from each species in a single pass and then raises
    ``RuntimeError`` if the total still does not match. A single pass is not
    enough when one species holds nearly the whole allocation and the others
    sit at ``min_species_size``, which early K² generations produce: founders
    are split over shapes that can never share a species, and most of them
    score the same.

    This override keeps removing from the largest species above the minimum
    (and adding to the smallest) until the total matches, which always
    succeeds when ``species * min_species_size <= pop_size``.
    """

    def _adjust_spawn_exact(self, spawn_amounts, pop_size, min_species_size):
        count = len(spawn_amounts)
        if count * min_species_size > pop_size:
            raise RuntimeError(
                f"population size {pop_size} is less than {count} species * "
                f"min_species_size {min_species_size}"
            )
        total = sum(spawn_amounts)
        while total < pop_size:
            index = min(range(count), key=lambda i: spawn_amounts[i])
            spawn_amounts[index] += 1
            total += 1
        while total > pop_size:
            index = max(
                (i for i in range(count) if spawn_amounts[i] > min_species_size),
                key=lambda i: spawn_amounts[i],
            )
            spawn_amounts[index] -= 1
            total -= 1
        return spawn_amounts
