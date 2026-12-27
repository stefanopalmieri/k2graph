"""The left & right retina task (Risi & Stanley, Artificial Life 18(4),
section 8).

A 4 x 2 retina shows one of 256 patterns; one output must say whether the
left 2 x 2 half holds one of its eight valid patterns, the other the same
for the right half. The patterns and their labels come from
``gymnasium-retinatask``. An on pixel is presented as +3, an off pixel as
-3, and a bias input is held at 1. Targets are +1 (valid) and -1; with ``E``
the summed absolute distance of the 512 output readings from their targets,
fitness is ``1000 / (1 + E^2)``. The task is solved when both outputs have
the target's sign on all 256 patterns.

The neurons lie on a 3D grid over [-1, 1]^3. The eight pixels have the x and
z of the paper's figure 17 and sit on the y = -1 face, the bias is at that
face's centre, and the two outputs are on the y = +1 face. Node matrices are
16 x 16: the first level is a 2 x 2 x 4 grid (x, y, z) and every later level
splits a block 4 x 2 x 2. A pattern is presented by clearing the network,
setting the inputs and taking four synchronous steps. The neuron is the
bipolar sigmoid, range (-1, 1).

The K² settings are in ``configs/k2_retina.ini``; the matrix edit is ``cell``.
"""

from __future__ import annotations

import gymnasium as gym
import gymnasium_retinatask  # noqa: F401  (registers RetinaTask-v0)
import numpy as np
from gymnasium_retinatask import RetinaPatterns

from ..decode import bipolar_sigmoid
from ..neat_compat import MIN_GENOME_FITNESS
from ..runner import Evaluation, RunResult
from . import _common
from ._common import DecodeSettings

__all__ = ["INPUT_POINTS", "OUTPUT_POINTS", "K2RetinaEvaluator", "main", "run"]

PATTERNS = 256
INPUT_ON, INPUT_OFF, BIAS = 3.0, -3.0, 1.0
#: Synchronous network steps per pattern.
NETWORK_STEPS = 4

_T = 1.0 / 3.0
#: Pixels 0-3 are the left 2 x 2 retina, 4-7 the right; within each side the
#: z = +1 row comes first, each row left to right. The ninth input is the bias.
INPUT_POINTS = (
    (-1.0, -1.0, 1.0), (-_T, -1.0, 1.0), (-1.0, -1.0, -1.0), (-_T, -1.0, -1.0),
    (_T, -1.0, 1.0), (1.0, -1.0, 1.0), (_T, -1.0, -1.0), (1.0, -1.0, -1.0),
    (0.0, -1.0, 0.0),
)  # fmt: skip
#: Output 0 classifies the left retina, output 1 the right.
OUTPUT_POINTS = ((-1.0, 1.0, 0.0), (1.0, 1.0, 0.0))


def load_patterns() -> tuple[np.ndarray, np.ndarray]:
    """All 256 patterns from the environment, in pattern order.

    Returns:
        ``(stimuli, targets)``: stimuli of shape (256, 9), the pixels as
        +/-3 and the bias column; targets of shape (256, 2), +/-1.
    """
    env = gym.make("RetinaTask-v0", mode="full_evaluation")
    pixels, labels = [], []
    observation, info = env.reset(seed=0)
    terminated = False
    while not terminated:
        pixels.append(observation)
        labels.append(RetinaPatterns.get_labels(info["pattern"]))
        observation, _reward, terminated, _truncated, info = env.step(np.zeros(2, dtype=np.float32))
    env.close()
    stimuli = np.where(np.asarray(pixels) > 0.5, INPUT_ON, INPUT_OFF)
    stimuli = np.hstack([stimuli, np.full((len(pixels), 1), BIAS)])
    return stimuli, np.asarray(labels, dtype=float) * 2.0 - 1.0


class K2RetinaEvaluator:
    """Scores a genome's network on all 256 patterns at once."""

    def __init__(self, settings: DecodeSettings, seed: int = 0) -> None:
        self.settings = settings
        self.layouts = settings.layouts(INPUT_POINTS, OUTPUT_POINTS)
        self.stimuli, self.targets = load_patterns()

    def outputs(self, network) -> np.ndarray:
        """The network's readings, shape (256, 2)."""
        network.reset()
        return network.activate(self.stimuli)

    def __call__(self, genome, config=None) -> Evaluation:
        network = self.settings.decode(genome, self.layouts, bipolar_sigmoid, NETWORK_STEPS)
        if network is None:
            return Evaluation(fitness=MIN_GENOME_FITNESS, accuracy=0.0)
        outputs = self.outputs(network)
        error = float(np.abs(outputs - self.targets).sum())
        # An output of exactly 0 counts as negative.
        correct = int(((outputs > 0.0) == (self.targets > 0.0)).all(axis=1).sum())
        return Evaluation(
            fitness=1000.0 / (1.0 + error * error),
            accuracy=correct / PATTERNS,
            neurons=network.neurons,
            connections=network.connections,
            solved=correct == PATTERNS,
        )

    def close(self) -> None:
        pass


def run(
    *,
    seed: int = 0,
    generations: int = 2000,
    pop_size: int | None = None,
    output_dir: str | None = None,
    workers: int = 1,
    progress_every: int = 10,
    decode: str | None = None,
    config_name: str = "k2_retina",
) -> RunResult:
    """Evolve a retina classifier; the paper's budget is 2000 generations at
    population 300. The run stops when a genome classifies every pattern."""
    return _common.run_experiment(
        variant="k2-retina",
        config_name=config_name,
        make_evaluator=K2RetinaEvaluator,
        seed=seed,
        generations=generations,
        pop_size=pop_size,
        output_dir=output_dir,
        workers=workers,
        progress_every=progress_every,
        decode=decode,
        summary={"network_steps": NETWORK_STEPS},
    )


def main(argv: list[str] | None = None) -> int:
    return _common.main(
        argv,
        description="K² Graph on the left & right retina task",
        run=run,
        generations=2000,
        output_dir="results/k2-retina",
    )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
