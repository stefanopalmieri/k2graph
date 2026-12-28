"""The evolution loop shared by the experiments.

The config's reproduction and species classes (:mod:`k2graph.neat_compat`)
make each generation; this module drives them one generation at a time, with
fitness floored at ``MIN_GENOME_FITNESS``, so that a run can stop the moment a genome solves the
task, records one line of statistics per generation, and scores genomes in a
process pool when asked. Scoring a genome draws no random numbers, so a
pooled run produces the same generations as a serial one.

An evaluator may define two more methods, both optional:

- ``start_generation(generation)`` is called before a generation is scored,
  in whichever process does the scoring, for a task whose episodes change
  from one generation to the next. Every genome is scored every generation,
  elites included, so none keeps a fitness earned on other episodes.
- ``confirm(genome, run)`` is called on the fittest genome of a generation
  that reported ``solved``, for a task whose success is decided by a longer
  test than one scoring. It returns a dict with a ``passed`` item; the run
  counts as solved only if that is true. ``run(method, arguments)`` calls
  the named evaluator method once per argument tuple, across the pool's
  workers when there is a pool, and returns the results in order.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import neat
import numpy as np

from .neat_compat import MIN_GENOME_FITNESS

__all__ = ["Evaluation", "GenerationRecord", "RunResult", "evolve", "set_global_seed"]


def set_global_seed(seed: int) -> None:
    """Seed the generators a run draws from: ``random`` (neat-python and the
    genome) and numpy's global one."""
    random.seed(seed)
    np.random.seed(seed)


@dataclass
class Evaluation:
    """What an evaluator reports for one genome."""

    fitness: float
    accuracy: float | None = None
    neurons: int = 0
    connections: int = 0
    solved: bool = False
    #: The task's own measure when fitness is a transform of it (an episode
    #: return, say); recorded and printed alongside the fitness.
    score: float | None = None


@dataclass
class GenerationRecord:
    """One generation's summary; ``best_*`` describe its fittest genome."""

    generation: int
    best_fitness: float
    mean_fitness: float
    best_accuracy: float | None = None
    species: int = 0
    best_neurons: int = 0
    best_connections: int = 0
    best_genome_nodes: int = 0
    best_genome_links: int = 0
    elapsed_seconds: float = 0.0
    #: The fittest genome's ``score`` and the generation's mean, if reported.
    best_score: float | None = None
    mean_score: float | None = None


@dataclass
class RunResult:
    """Everything one run produced, apart from the champion genome.

    ``solved_fitness`` and ``solved_accuracy`` belong to the genome that met
    the task's success criterion, which need not be the fittest: the retina's
    fitness scores summed error while success is a sign test.
    """

    variant: str
    seed: int
    generations_run: int
    solved: bool
    solved_at: int | None
    best_fitness: float
    best_accuracy: float | None
    extinct: bool = False
    solved_fitness: float | None = None
    solved_accuracy: float | None = None
    history: list[GenerationRecord] = field(default_factory=list)
    config_summary: dict = field(default_factory=dict)
    #: What every ``confirm`` returned, with its generation and genome key.
    confirmations: list[dict] = field(default_factory=list)

    @property
    def stem(self) -> str:
        return f"{self.variant}_seed{self.seed}"

    def verdict(self) -> str:
        """One line stating how the run ended."""
        if self.solved:
            return (
                f"RESULT {self.variant} seed={self.seed} SOLVED at generation "
                f"{self.solved_at} (fitness {self.best_fitness:.5g})"
            )
        reason = "extinct" if self.extinct else f"{self.generations_run} generations"
        return (
            f"RESULT {self.variant} seed={self.seed} NOT SOLVED after {reason} "
            f"(best fitness {self.best_fitness:.5g})"
        )

    def save(self, directory: str | Path) -> Path:
        """Write the run record as ``<variant>_seed<seed>.json``."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.stem}.json"
        path.write_text(json.dumps(asdict(self), indent=2))
        return path


_WORKER_EVALUATOR = None
_WORKER_CONFIG = None


def _worker_init(factory, config) -> None:
    global _WORKER_EVALUATOR, _WORKER_CONFIG
    _WORKER_EVALUATOR = factory()
    _WORKER_CONFIG = config


def _worker_eval(item) -> Evaluation:
    generation, genome = item
    _start_generation(_WORKER_EVALUATOR, generation)
    return _WORKER_EVALUATOR(genome, _WORKER_CONFIG)


def _worker_call(method: str, arguments: tuple):
    return getattr(_WORKER_EVALUATOR, method)(*arguments)


def _start_generation(evaluator, generation: int) -> None:
    start = getattr(evaluator, "start_generation", None)
    if start is not None:
        start(generation)


class _Evaluators:
    """In-process or pooled evaluation of a list of genomes."""

    def __init__(self, evaluate, factory, config, workers: int) -> None:
        self.evaluate = evaluate
        self.config = config
        self.pool = None
        if workers > 1:
            import multiprocessing as mp

            self.pool = mp.get_context("spawn").Pool(
                processes=workers, initializer=_worker_init, initargs=(factory, config)
            )

    def __call__(self, genomes: list, generation: int) -> list[Evaluation]:
        _start_generation(self.evaluate, generation)
        if self.pool is None:
            return [self.evaluate(genome, self.config) for genome in genomes]
        return self.pool.map(_worker_eval, [(generation, g) for g in genomes], chunksize=4)

    def run(self, method: str, arguments: list[tuple]) -> list:
        """Call an evaluator method once per argument tuple."""
        if self.pool is None:
            return [getattr(self.evaluate, method)(*a) for a in arguments]
        return self.pool.starmap(_worker_call, [(method, a) for a in arguments], chunksize=1)

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
            self.pool.join()


def evolve(
    population: neat.Population,
    evaluate: Callable[[object, neat.Config], Evaluation],
    *,
    generations: int,
    variant: str,
    seed: int,
    stop_when_solved: bool = True,
    progress_every: int = 0,
    config_summary: dict | None = None,
    workers: int = 1,
    evaluator_factory: Callable[[], object] | None = None,
    on_generation: Callable[[int, object, Evaluation, bool], None] | None = None,
) -> tuple[RunResult, object | None]:
    """Run an evolutionary search.

    Args:
        population: A ``neat.Population``.
        evaluate: Takes ``(genome, config)`` and returns an
            :class:`Evaluation`. Called once per genome per generation.
        generations: Maximum number of generations.
        variant: Label recorded in the result.
        seed: The run's seed, recorded in the result.
        stop_when_solved: Stop as soon as an evaluation reports ``solved``.
        progress_every: Print a line every N generations; 0 disables.
        config_summary: Metadata stored alongside the result.
        workers: Processes to score genomes with. 1 evaluates in-process.
        evaluator_factory: Zero-argument callable building an evaluator,
            required when ``workers > 1``: each worker builds its own.
        on_generation: Called after every generation with ``(generation,
            that generation's best genome, its evaluation, whether it is
            the fittest seen so far)``.

    Returns:
        The run record, and the genome to keep: the first to report
        ``solved`` if any did, otherwise the fittest seen.
    """
    if workers > 1 and evaluator_factory is None:
        raise ValueError("workers > 1 requires an evaluator_factory")

    config = population.config
    history: list[GenerationRecord] = []
    best_genome = None
    best_fitness = float("-inf")
    best_accuracy: float | None = None
    solved_genome = None
    solved_evaluation: Evaluation | None = None
    solved_at: int | None = None
    extinct = False
    confirmations: list[dict] = []
    confirm = getattr(evaluate, "confirm", None)

    evaluators = _Evaluators(evaluate, evaluator_factory, config, workers)
    try:
        for generation in range(generations):
            started = time.perf_counter()
            genomes = list(population.population.values())

            gen_best: Evaluation | None = None
            gen_best_genome = None
            total = 0.0
            scores: list[float] = []
            candidates: list[tuple] = []
            for genome, evaluation in zip(genomes, evaluators(genomes, generation), strict=True):
                if evaluation.fitness < MIN_GENOME_FITNESS:
                    evaluation = replace(evaluation, fitness=MIN_GENOME_FITNESS)
                genome.fitness = evaluation.fitness
                total += evaluation.fitness
                if evaluation.score is not None:
                    scores.append(evaluation.score)
                if gen_best is None or evaluation.fitness > gen_best.fitness:
                    gen_best, gen_best_genome = evaluation, genome
                if evaluation.solved:
                    candidates.append((genome, evaluation))

            if candidates and confirm is not None:
                # One confirmation a generation, of the fittest candidate.
                genome, evaluation = max(candidates, key=lambda c: c[1].fitness)
                outcome = dict(confirm(genome, evaluators.run))
                confirmations.append({"generation": generation, "genome": genome.key, **outcome})
                print(f"  gen {generation:5d}  confirm genome {genome.key}: {outcome}", flush=True)
                candidates = [(genome, evaluation)] if outcome.get("passed") else []
            solved_this_gen = bool(candidates)
            if solved_this_gen and solved_genome is None:
                solved_genome, solved_evaluation = candidates[0]

            if on_generation is not None:
                on_generation(
                    generation, gen_best_genome, gen_best, gen_best.fitness > best_fitness
                )
            if gen_best.fitness > best_fitness:
                best_fitness = gen_best.fitness
                best_accuracy = gen_best.accuracy
                best_genome = gen_best_genome

            nodes, links = gen_best_genome.size()
            record = GenerationRecord(
                generation=generation,
                best_fitness=gen_best.fitness,
                mean_fitness=total / len(genomes),
                best_accuracy=gen_best.accuracy,
                species=len(population.species.species),
                best_neurons=gen_best.neurons,
                best_connections=gen_best.connections,
                best_genome_nodes=nodes,
                best_genome_links=links,
                elapsed_seconds=time.perf_counter() - started,
                best_score=gen_best.score,
                mean_score=sum(scores) / len(scores) if scores else None,
            )
            history.append(record)

            if progress_every and (generation % progress_every == 0 or solved_this_gen):
                accuracy = (
                    "" if record.best_accuracy is None else f"acc {record.best_accuracy:6.2%}  "
                )
                if record.best_score is not None:
                    accuracy += f"score {record.best_score:8.2f} (mean {record.mean_score:8.2f})  "
                print(
                    f"  gen {generation:5d}  best {record.best_fitness:>10.5g}  "
                    f"mean {record.mean_fitness:>10.5g}  {accuracy}"
                    f"species {record.species:3d}  "
                    f"net {record.best_neurons:3d}n/{record.best_connections:5d}c  "
                    f"genome {nodes}n/{links}l  {record.elapsed_seconds:5.1f}s",
                    flush=True,
                )

            if solved_this_gen:
                solved_at = generation
                if stop_when_solved:
                    break

            # The order of neat.Population.run: reproduce and speciate both
            # see the current generation number, and only then does it advance.
            population.population = population.reproduction.reproduce(
                config, population.species, config.pop_size, population.generation
            )
            if not population.population:
                extinct = True
                break
            population.species.speciate(config, population.population, population.generation)
            population.generation += 1
    finally:
        evaluators.close()

    result = RunResult(
        variant=variant,
        seed=seed,
        generations_run=len(history),
        solved=solved_at is not None,
        solved_at=solved_at,
        best_fitness=best_fitness,
        best_accuracy=best_accuracy,
        extinct=extinct,
        solved_fitness=None if solved_evaluation is None else solved_evaluation.fitness,
        solved_accuracy=None if solved_evaluation is None else solved_evaluation.accuracy,
        history=history,
        config_summary=config_summary or {},
        confirmations=confirmations,
    )
    return result, (solved_genome if solved_genome is not None else best_genome)
