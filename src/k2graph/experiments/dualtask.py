"""The dual task (Risi & Stanley, Artificial Life 18(4), section 6).

Two independent scenarios share the maze robot: drive through a walled
corridor to a goal using the rangefinders alone, and gather four food items
in sequence in a walled room using the pie slices as a compass to the
current item. A genome is scored on both and its fitness is their average;
the task is solved when both score 1 (goal reached and all four items
eaten). Both scenarios are ``gymnasium-hardmaze``'s ``DualTask-v0``.

The environment is set up as the paper's dual-task runs were in the C#
implementation: the pie slices follow the original simulator's sensor model
(``radar_model="reference"``), the robot turns up to 18 degrees per step
(:func:`~k2graph.experiments.hardmaze.robot_action`), and the food positions
are drawn at random inside the room once per run (``food_placement="random"``
with the run's seed), so every genome of a run faces the same food circuit
and fitness is noiseless within a run.

The robot, its sensor and output points, the network steps and the K²
settings are the hard maze's (:mod:`k2graph.experiments.hardmaze`,
``configs/k2_dualtask.ini``).
"""

from __future__ import annotations

import gymnasium as gym
import gymnasium_hardmaze  # noqa: F401  (registers DualTask-v0)

from ..decode import steepened_sigmoid
from ..neat_compat import MIN_GENOME_FITNESS
from ..runner import Evaluation, RunResult
from . import _common
from ._common import DecodeSettings
from .hardmaze import NET_ACTIVATION_STEPS, robot_action, robot_points

__all__ = ["K2DualTaskEvaluator", "main", "run"]

SCENARIOS = ("navigation", "food_gathering")
#: A scenario's fitness is exactly 1 on success; the comparison gets a hair
#: of slack because the environment reports it as a sum of per-step rewards.
SOLVED = 1.0 - 1e-9


class K2DualTaskEvaluator:
    """Scores a genome's controller on both scenarios and averages."""

    def __init__(self, settings: DecodeSettings, seed: int = 0) -> None:
        self.settings = settings
        self.seed = seed
        self.layouts = settings.layouts(*robot_points())
        self.env = gym.make("DualTask-v0", food_placement="random", radar_model="reference")

    def _run_scenario(self, network, scenario: str) -> float:
        # The same seed every time: one food circuit for the whole run.
        observation, _info = self.env.reset(seed=self.seed, options={"scenario": scenario})
        network.reset()
        fitness = 0.0
        while True:
            action = robot_action(network.activate(observation))
            observation, reward, terminated, truncated, _info = self.env.step(action)
            fitness += float(reward)
            if terminated or truncated:
                return fitness

    def __call__(self, genome, config=None) -> Evaluation:
        network = self.settings.decode(
            genome, self.layouts, steepened_sigmoid, NET_ACTIVATION_STEPS
        )
        if network is None:
            return Evaluation(fitness=MIN_GENOME_FITNESS)
        scores = [self._run_scenario(network, scenario) for scenario in SCENARIOS]
        return Evaluation(
            fitness=sum(scores) / len(scores),
            neurons=network.neurons,
            connections=network.connections,
            solved=all(score >= SOLVED for score in scores),
        )

    def close(self) -> None:
        self.env.close()


def run(
    *,
    seed: int = 0,
    generations: int = 500,
    pop_size: int | None = None,
    output_dir: str | None = None,
    workers: int = 1,
    progress_every: int = 10,
    decode: str | None = None,
    config_name: str = "k2_dualtask",
) -> RunResult:
    """Evolve a dual-task controller; the paper's budget is 500 generations
    at population 300. The run stops when a genome solves both scenarios."""
    return _common.run_experiment(
        variant="k2-dualtask",
        config_name=config_name,
        make_evaluator=K2DualTaskEvaluator,
        seed=seed,
        generations=generations,
        pop_size=pop_size,
        output_dir=output_dir,
        workers=workers,
        progress_every=progress_every,
        decode=decode,
        summary={
            "network_steps": NET_ACTIVATION_STEPS,
            "food_placement": "random, one draw per run",
            "radar_model": "reference",
        },
    )


def main(argv: list[str] | None = None) -> int:
    return _common.main(
        argv,
        description="K² Graph on the dual task",
        run=run,
        generations=500,
        output_dir="results/k2-dualtask",
    )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
