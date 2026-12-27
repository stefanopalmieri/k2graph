"""The hard maze (Risi & Stanley, Artificial Life 18(4), section 7).

A wheeled robot with five rangefinders and four goal-direction pie slices
must reach the goal of a deceptive maze. The world is ``gymnasium-hardmaze``'s
``HardMaze-v0``: the pie slices report the goal's bearing, an episode lasts
455 steps, and the reward sums to the task's fitness (10 on reaching the
goal). The robot turns up to 18 degrees per step, the paper's figure; the
environment's own rate is higher, so the two turn outputs are scaled down to
it (:func:`robot_action`).

The robot's sensors and outputs are at the coordinates the task's substrate
gives them, and none is moved: five rangefinders along y = -1, four pie
slices along y = -1.2, three outputs (left, forward, right) at y = 1. The
neuron grid spans x in [-1, 1] and the points' own y range
(:func:`k2graph.layout.fit_points`). The decoded network is the controller
directly; it takes two synchronous steps per simulation step and keeps its
state through an episode.

The K² settings are in ``configs/k2_hardmaze.ini``: 16 x 16 matrices,
``rank1`` matrix edits, generation zero dealt over three founder grids
(8 x 2, 4 x 4 and 2 x 8, wide x tall) with 4 x 4 later levels.
"""

from __future__ import annotations

import math

import gymnasium as gym
import gymnasium_hardmaze  # noqa: F401  (registers HardMaze-v0)
import numpy as np

from ..decode import steepened_sigmoid
from ..layout import fit_points
from ..neat_compat import MIN_GENOME_FITNESS
from ..runner import Evaluation, RunResult
from . import _common
from ._common import DecodeSettings

__all__ = ["K2MazeEvaluator", "main", "robot_action", "robot_points", "run"]

#: Simulation steps per episode: 45 s of simulated time at 0.099 s per step.
MAX_STEPS = 455
#: Network steps per simulation step.
NET_ACTIVATION_STEPS = 2
#: The environment turns the robot by (left - right) * 4.28 rad/s * 0.099 s,
#: 24.3 degrees per step at most. Scaling both turn outputs by this factor
#: makes that 18 degrees.
TURN_SCALE = math.radians(18.0) / (4.28 * 0.099)


def _row(count: int, y: float) -> list[tuple[float, float]]:
    """``count`` points from x = -1 to x = 1 at height ``y``.

    x is rounded to 6 decimals, as the C# implementation rounds the
    single-precision coordinates of its substrate file, so both put the
    points on the same grid neurons.
    """
    return [(round(-1.0 + 2.0 * i / (count - 1), 6), y) for i in range(count)]


def robot_points() -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """The robot's sensor and output points in grid units.

    Sensors in observation order: rangefinders left to right, then the pie
    slices. Outputs in action order: left, forward, right.
    """
    return fit_points(_row(5, -1.0) + _row(4, -1.2), _row(3, 1.0))


def robot_action(outputs: np.ndarray) -> np.ndarray:
    """The environment's action for the network's (left, forward, right)
    outputs, with the turn rate brought to 18 degrees per step."""
    left, forward, right = outputs
    return np.array([left * TURN_SCALE, forward, right * TURN_SCALE], dtype=np.float32)


class K2MazeEvaluator:
    """Runs a genome's controller through one maze episode."""

    def __init__(self, settings: DecodeSettings, seed: int = 0, max_steps: int = MAX_STEPS) -> None:
        self.settings = settings
        self.seed = seed
        self.max_steps = max_steps
        self.layouts = settings.layouts(*robot_points())
        self.env = gym.make("HardMaze-v0")

    def __call__(self, genome, config=None) -> Evaluation:
        network = self.settings.decode(
            genome, self.layouts, steepened_sigmoid, NET_ACTIVATION_STEPS
        )
        if network is None:
            return Evaluation(fitness=MIN_GENOME_FITNESS)
        # The maze has no randomness; the seed only pins the environment's
        # generator.
        observation, _info = self.env.reset(seed=self.seed)
        fitness = 0.0
        reached_goal = False
        for _ in range(self.max_steps):
            action = robot_action(network.activate(observation))
            observation, reward, terminated, _truncated, _info = self.env.step(action)
            fitness += float(reward)
            if terminated:
                reached_goal = True
                break
        return Evaluation(
            fitness=fitness,
            neurons=network.neurons,
            connections=network.connections,
            solved=reached_goal,
        )

    def close(self) -> None:
        self.env.close()


def run(
    *,
    seed: int = 0,
    generations: int = 1000,
    pop_size: int | None = None,
    output_dir: str | None = None,
    workers: int = 1,
    progress_every: int = 10,
    decode: str | None = None,
    config_name: str = "k2_hardmaze",
) -> RunResult:
    """Evolve a maze navigator; the paper's budget is 1000 generations at
    population 300. The run stops when a genome reaches the goal."""
    return _common.run_experiment(
        variant="k2-hardmaze",
        config_name=config_name,
        make_evaluator=K2MazeEvaluator,
        seed=seed,
        generations=generations,
        pop_size=pop_size,
        output_dir=output_dir,
        workers=workers,
        progress_every=progress_every,
        decode=decode,
        summary={"max_steps": MAX_STEPS, "network_steps": NET_ACTIVATION_STEPS},
    )


def main(argv: list[str] | None = None) -> int:
    return _common.main(
        argv,
        description="K² Graph on the hard maze",
        run=run,
        generations=1000,
        output_dir="results/k2-hardmaze",
    )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
