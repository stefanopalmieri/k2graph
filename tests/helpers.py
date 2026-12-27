"""Helpers shared by the tests."""

import random

from k2graph.experiments._common import DecodeSettings, load_config
from k2graph.experiments.hardmaze import robot_points
from k2graph.experiments.retina import INPUT_POINTS, OUTPUT_POINTS
from k2graph.genome import K2Genome


def task_layouts(task: str):
    """The layouts of a task: ``maze``, ``dual`` or ``retina``."""
    if task == "retina":
        settings = DecodeSettings.from_config(load_config("k2_retina").genome_config)
        return settings.layouts(INPUT_POINTS, OUTPUT_POINTS)
    settings = DecodeSettings.from_config(load_config("k2_hardmaze").genome_config)
    return settings.layouts(*robot_points())


def mutated(config, seed: int, mutations: int, key: int = 1) -> K2Genome:
    """A founder mutated ``mutations`` more times."""
    random.seed(seed)
    genome = K2Genome(key)
    genome.configure_new(config)
    for _ in range(mutations):
        genome.mutate(config)
    return genome
