"""The runner's optional evaluator hooks, on a made-up task."""

import neat

from k2graph.experiments._common import load_config
from k2graph.runner import Evaluation, evolve


class Evaluator:
    """Fitness is the genome's key; the score says which generation scored it."""

    def __init__(self, passes_at: int | None = None) -> None:
        self.generation = None
        self.passes_at = passes_at
        self.confirmed: list[tuple[int, int]] = []

    def start_generation(self, generation: int) -> None:
        self.generation = generation

    def __call__(self, genome, config) -> Evaluation:
        return Evaluation(
            fitness=float(genome.key), score=float(self.generation), solved=genome.key % 2 == 0
        )

    def double(self, value: int) -> int:
        return 2 * value

    def confirm(self, genome, run) -> dict:
        self.confirmed.append((self.generation, genome.key))
        assert run("double", [(1,), (2,)]) == [2, 4]
        return {"passed": self.generation == self.passes_at, "mean_return": 1.5}


def population():
    return neat.Population(load_config("k2_hardmaze", pop_size=8), seed=0)


def test_every_generation_is_announced_and_scores_are_recorded():
    evaluator = Evaluator()
    result, _ = evolve(population(), evaluator, generations=3, variant="hooks", seed=0)
    assert [r.best_score for r in result.history] == [0.0, 1.0, 2.0]
    assert [r.mean_score for r in result.history] == [0.0, 1.0, 2.0]


def test_solved_waits_for_the_confirmation():
    evaluator = Evaluator(passes_at=2)
    result, champion = evolve(population(), evaluator, generations=5, variant="hooks", seed=0)
    assert result.solved and result.solved_at == 2 and result.generations_run == 3
    # One confirmation a generation, of the fittest genome that claimed it.
    assert [g for g, _ in evaluator.confirmed] == [0, 1, 2]
    assert all(key % 2 == 0 for _, key in evaluator.confirmed)
    assert champion.key == evaluator.confirmed[-1][1]
    assert [c["passed"] for c in result.confirmations] == [False, False, True]
    assert result.confirmations[0] == {
        "generation": 0, "genome": evaluator.confirmed[0][1], "passed": False, "mean_return": 1.5
    }  # fmt: skip

    never = Evaluator()
    result, _ = evolve(population(), never, generations=2, variant="hooks", seed=0)
    assert not result.solved and len(result.confirmations) == 2
