"""Parity with the C# implementation.

The files in ``tests/data`` were produced with the C# build of the
k2-es-hyperneat repository:

- ``maze_pop.xml``, ``maze_champion.xml``: the generation-30 population and a
  champion of ``agents_k2.exe -experiment hardmaze_exp.xml -rng_seed 7
  -generations 30 -populationSize 12 --pop-every 30``.
- ``dual_pop.xml``, ``dual_champion.xml``: the same for
  ``-experiment dualtask_exp.xml -rng_seed 3``.
- ``retina_champion_g*.xml``: champions of
  ``retina_k2.exe 2 --generations 120 --population 60``.
- ``maze_mutated.xml``, ``retina_mutated.xml``: founders of the task's
  configuration mutated 30 to 230 times with ``K2Genome.Mutate`` and saved
  with ``K2Genome.WritePopulation``, to cover all three founder shapes,
  cells with several links and genomes too deep to decode.
- ``maze.json``, ``dual.json``, ``retina.json``: what the C# code computes
  for every genome above, written by ``K2Dump.cs`` (compiled against
  ``k2/K2Genome.cs``, ``agents/AgentsK2.cs``, ``retina/RetinaTask.cs`` and
  ``retina/RetinaK2.cs``): the task's sensor and output points, the neurons
  they attach to at depths 0 to 2, and per genome the leaf neurons, the
  attachment, sums of the composed pattern and the network's outputs.

The C# runtime's parse of a saved number can differ from the correctly
rounded one in the last bit, so patterns are compared to a relative 1e-10
and network outputs to an absolute 1e-9 rather than bit for bit.
"""

import json

import numpy as np
import pytest
from helpers import task_layouts

from k2graph.decode import bipolar_sigmoid, compose_leaves, decode, steepened_sigmoid
from k2graph.experiments._common import DecodeSettings, load_config
from k2graph.experiments.retina import NETWORK_STEPS, K2RetinaEvaluator
from k2graph.files import read_genome, read_population
from k2graph.neat_compat import MIN_GENOME_FITNESS

TASKS = ("maze", "dual", "retina")
PATTERN_RTOL = 1e-10
OUTPUT_ATOL = 1e-9


def recorded(data, task):
    return json.loads((data / f"{task}.json").read_text())


def genomes(data, task):
    """Every recorded genome of a task with the C# record of it."""
    layouts = task_layouts(task)
    files = {}
    for record in recorded(data, task)["genomes"]:
        name = record["file"]
        if name not in files:
            path = data / name
            if "champion" in name:
                files[name] = [read_genome(path, layouts)]
            else:
                files[name] = read_population(path, layouts)[0]
        yield files[name][record["index"]], record


def robot_signals(key: int, ticks: int = 6, sensors: int = 9):
    """K2Dump.cs's pseudo-random sensor readings, multiples of 1/1024."""
    x = key + 1
    for _ in range(ticks):
        signals = []
        for _ in range(sensors):
            x = (x * 1103515245 + 12345) % 2147483648
            signals.append(((x >> 8) % 1024) / 1024.0)
        yield signals


@pytest.mark.parametrize("task", TASKS)
def test_sensor_and_output_points_are_the_csharp_ones(data, task):
    record = recorded(data, task)
    for layout in task_layouts(task):
        assert layout.inputs == [tuple(p) for p in record["inputs"]]
        assert layout.outputs == [tuple(p) for p in record["outputs"]]


@pytest.mark.parametrize("task", TASKS)
def test_attachment_matches(data, task):
    layouts = task_layouts(task)
    record = recorded(data, task)
    assert [layout.axes for layout in layouts] == [r["axes"] for r in record["layouts"]]
    for layout, expected in zip(layouts, record["layouts"], strict=True):
        for depth in (0, 1, 2):
            assert layout.attach(layout.inputs, depth) == expected[f"in{depth}"]
            assert layout.attach(layout.outputs, depth) == expected[f"out{depth}"]


@pytest.mark.parametrize(
    "task, count, decoding", [("maze", 24, 22), ("dual", 14, 14), ("retina", 11, 9)]
)
def test_genomes_read_and_decode_or_not_as_in_csharp(data, task, count, decoding):
    layouts = task_layouts(task)
    seen = decoded = 0
    for genome, record in genomes(data, task):
        seen += 1
        assert genome.key == record["id"] and genome.shape == record["shape"]
        assert genome.size() == (record["nodes"], record["links"])
        assert genome.longest_path() == record["longest_path"]
        assert (decode(genome, layouts) is not None) == record["decodes"]
        decoded += record["decodes"]
    assert (seen, decoded) == (count, decoding)


@pytest.mark.parametrize("task", TASKS)
def test_composed_patterns_match(data, task):
    layouts = task_layouts(task)
    for genome, record in genomes(data, task):
        if not record["decodes"]:
            continue
        leaves = compose_leaves(genome)
        layout = layouts[genome.shape]
        assert len(leaves) == record["neurons"] and leaves.depth == record["leaf_depth"]
        assert [len(d) for d in leaves.digits] == record["digit_lengths"]
        attach_in = layout.attach(layout.inputs, leaves.depth)
        attach_out = layout.attach(layout.outputs, leaves.depth)
        assert [leaves.leaf_of(n) for n in attach_in] == record["in_leaf"]
        assert [leaves.leaf_of(n) for n in attach_out] == record["out_leaf"]

        pattern = leaves.pattern
        assert np.count_nonzero(pattern) == record["connections"]
        index = np.arange(1, len(leaves) + 1)
        sums = {
            "a_sum": pattern.sum(),
            "a_abs_sum": np.abs(pattern).sum(),
            "a_row_moment": (index[:, None] * pattern).sum(),
            "a_col_moment": (index[None, :] * pattern).sum(),
        }
        tolerance = PATTERN_RTOL * max(1.0, record["a_abs_sum"])
        for name, value in sums.items():
            assert abs(value - record[name]) <= tolerance, (record["file"], record["index"], name)


@pytest.mark.parametrize("strategy", ["adaptive", "grid"])
@pytest.mark.parametrize("task", ["maze", "dual"])
def test_robot_network_outputs_match(data, task, strategy):
    """Six control ticks of two network steps each, state carried over."""
    layouts = task_layouts(task)
    for genome, record in genomes(data, task):
        if not record["decodes"]:
            continue
        network = decode(genome, layouts, strategy=strategy, activation=steepened_sigmoid, steps=2)
        outputs = np.concatenate([network.activate(s) for s in robot_signals(genome.key)])
        assert np.allclose(outputs, record["net_outputs"], rtol=0.0, atol=OUTPUT_ATOL)


@pytest.mark.parametrize("strategy", ["adaptive", "grid"])
def test_retina_network_outputs_and_fitness_match(data, strategy):
    """Every eighth pattern's two readings, and the fitness over all 256."""
    config = load_config("k2_retina").genome_config
    evaluator = K2RetinaEvaluator(DecodeSettings.from_config(config, strategy))
    for genome, record in genomes(data, "retina"):
        if not record["decodes"]:
            assert evaluator(genome).fitness == MIN_GENOME_FITNESS
            continue
        network = decode(
            genome,
            evaluator.layouts,
            strategy=strategy,
            activation=bipolar_sigmoid,
            steps=NETWORK_STEPS,
        )
        outputs = evaluator.outputs(network)[::8].ravel()
        assert np.allclose(outputs, record["net_outputs"], rtol=0.0, atol=OUTPUT_ATOL)
        evaluation = evaluator(genome)
        assert evaluation.fitness == pytest.approx(record["fitness"], rel=1e-9)
        assert round(evaluation.accuracy * 256) == record["correct"]


def test_retina_champions_score_the_fitness_the_csharp_run_gave_them(data):
    config = load_config("k2_retina").genome_config
    evaluator = K2RetinaEvaluator(DecodeSettings.from_config(config))
    for generation in (0, 44, 119):
        genome = read_genome(data / f"retina_champion_g{generation}.xml", evaluator.layouts)
        assert evaluator(genome).fitness == pytest.approx(genome.fitness, rel=1e-9)
