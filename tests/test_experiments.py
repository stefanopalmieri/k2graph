"""Each experiment end to end at a tiny size, and the runner."""

import json

import pytest

from k2graph.experiments import dualtask, hardmaze, quantized_maze, retina
from k2graph.experiments._common import DecodeSettings, load_config
from k2graph.files import read_genome, read_population

EXPERIMENTS = {"k2-hardmaze": hardmaze, "k2-dualtask": dualtask, "k2-retina": retina}


@pytest.mark.parametrize("variant", EXPERIMENTS)
def test_two_generations_at_a_tiny_population(variant, tmp_path):
    module = EXPERIMENTS[variant]
    result = module.run(
        seed=0, generations=2, pop_size=6, output_dir=str(tmp_path), progress_every=0
    )
    assert result.variant == variant and result.generations_run == 2
    assert not result.solved and not result.extinct
    assert len(result.history) == 2 and result.history[0].best_neurons >= 16
    assert result.best_fitness > 0.0

    record = json.loads((tmp_path / f"{variant}_seed0.json").read_text())
    assert record["best_fitness"] == result.best_fitness
    assert record["config_summary"]["strategy"] == "adaptive"
    assert record["config_summary"]["max_depth"] == 1

    # The saved champion decodes and scores the fitness the run recorded.
    settings = DecodeSettings.from_config(
        load_config(record["config_summary"]["config"]).genome_config
    )
    evaluator = module.__dict__[
        next(name for name in module.__all__ if name.endswith("Evaluator"))
    ](settings, 0)
    champion = read_genome(tmp_path / f"{variant}_seed0_champion.xml", evaluator.layouts)
    assert champion.fitness == result.best_fitness
    assert evaluator(champion).fitness == pytest.approx(result.best_fitness, rel=1e-12)
    evaluator.close()


def test_command_line(tmp_path, capsys):
    arguments = ["--seed", "3", "--generations", "2", "--population", "8"]
    assert retina.main([*arguments, "--output-dir", str(tmp_path), "--decode", "grid"]) == 0
    printed = capsys.readouterr().out
    assert "[k2-retina] seed=3 pop=8 generations=2 decode=grid" in printed
    assert "RESULT k2-retina seed=3 NOT SOLVED after 2 generations" in printed
    assert (tmp_path / "k2-retina_seed3.json").exists()
    assert (tmp_path / "k2-retina_seed3_champion.xml").exists()


def retina_history(**kwargs):
    result = retina.run(seed=5, generations=6, pop_size=24, progress_every=0, **kwargs)
    return [(r.best_fitness, r.mean_fitness, r.species) for r in result.history]


def test_a_run_repeats_from_its_seed_and_strategies_agree():
    first = retina_history()
    assert retina_history() == first
    grid = retina_history(decode="grid")
    assert [h[2] for h in grid] == [h[2] for h in first]
    assert [h[0] for h in grid] == pytest.approx([h[0] for h in first], rel=1e-9)


def test_pooled_scoring_gives_the_same_run():
    assert retina_history(workers=2) == retina_history()


def test_quantized_maze_rescores_champions(data, capsys):
    files = quantized_maze.champion_files([str(data / "maze_champion.xml")])
    solved = quantized_maze.rescore(files)
    assert list(solved) == [label for label, *_ in quantized_maze.SETTINGS]
    assert all(len(row) == 1 for row in solved.values())

    assert quantized_maze.main([str(data / "maze_champion.xml")]) == 0
    printed = capsys.readouterr().out
    assert "1 champions" in printed and "int4, a16" in printed


def test_champion_files_expands_directories(data):
    files = quantized_maze.champion_files([str(data)])
    assert all(path.suffix == ".xml" for path in files) and len(files) == 9


def test_robot_turns_at_most_18_degrees_per_step():
    import math

    import gymnasium as gym
    import numpy as np

    env = gym.make("HardMaze-v0")
    env.reset(seed=0)
    robot = env.unwrapped.env.robot
    before = robot.heading
    env.step(hardmaze.robot_action(np.array([1.0, 0.0, 0.0])))
    assert math.degrees(abs(robot.heading - before)) == pytest.approx(18.0, abs=1e-5)
    env.close()


def test_fitness_is_floored_and_a_genome_too_deep_scores_the_floor(data, retina_layouts):
    import neat

    from k2graph.neat_compat import MIN_GENOME_FITNESS
    from k2graph.runner import Evaluation, evolve

    config = load_config("k2_retina", pop_size=12)
    result, _ = evolve(
        neat.Population(config, seed=0),
        lambda genome, config: Evaluation(fitness=0.0),
        generations=3,
        variant="floor",
        seed=0,
    )
    assert result.generations_run == 3 and not result.extinct
    assert [record.best_fitness for record in result.history] == [MIN_GENOME_FITNESS] * 3

    evaluator = retina.K2RetinaEvaluator(DecodeSettings.from_config(config.genome_config))
    deep = [g for g in read_population(data / "retina_mutated.xml")[0] if g.longest_path() > 1]
    assert deep and all(evaluator(g).fitness == MIN_GENOME_FITNESS for g in deep)
