"""What the three experiments share: config loading, decode settings, the
run procedure and the command line."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path

import neat
import numpy as np

from ..decode import K2Network, decode
from ..files import write_genome
from ..genome import DECODES, K2Genome, K2GenomeConfig
from ..layout import K2Layout
from ..neat_compat import K2SpeciesSet, SharpNeatReproduction, SharpNeatStagnation
from ..runner import RunResult, evolve, set_global_seed

CONFIG_DIR = Path(__file__).parent / "configs"


def load_config(name_or_path: str | Path, *, pop_size: int | None = None) -> neat.Config:
    """Load a config by path, or by name from the shipped ``configs/``."""
    path = Path(name_or_path)
    if not path.exists():
        path = (CONFIG_DIR / path.name).with_suffix(".ini")
    if not path.exists():
        raise FileNotFoundError(f"no such config: {name_or_path}")
    config = neat.Config(
        K2Genome, SharpNeatReproduction, K2SpeciesSet, SharpNeatStagnation, str(path)
    )
    if pop_size is not None:
        config.pop_size = pop_size
    return config


@dataclass(frozen=True)
class DecodeSettings:
    """How genomes become networks in one run; plain data, so it pickles."""

    shapes: tuple[str, ...]
    later_levels: str
    max_depth: int
    strategy: str
    weight_bits: int = 0
    weight_scale: str = "tensor"
    activation_bits: int = 0

    @classmethod
    def from_config(cls, config: K2GenomeConfig, strategy: str | None = None) -> DecodeSettings:
        return cls(
            config.shapes,
            config.later_levels,
            config.max_depth,
            strategy or config.decode,
            activation_bits=config.activation_bits,
        )

    def layouts(
        self, inputs: Sequence[Sequence[float]], outputs: Sequence[Sequence[float]]
    ) -> list[K2Layout]:
        """One layout per founder shape, on the task's points."""
        return [K2Layout((shape, self.later_levels), inputs, outputs) for shape in self.shapes]

    def decode(
        self,
        genome: K2Genome,
        layouts: Sequence[K2Layout],
        activation: Callable[[np.ndarray], np.ndarray],
        steps: int,
    ) -> K2Network | None:
        return decode(
            genome,
            layouts,
            strategy=self.strategy,
            max_depth=self.max_depth,
            activation=activation,
            steps=steps,
            weight_bits=self.weight_bits,
            weight_scale=self.weight_scale,
            activation_bits=self.activation_bits,
        )

    def quantized(
        self, weight_bits: int, weight_scale: str, activation_bits: int
    ) -> DecodeSettings:
        return replace(
            self,
            weight_bits=weight_bits,
            weight_scale=weight_scale,
            activation_bits=activation_bits,
        )


def run_experiment(
    *,
    variant: str,
    config_name: str,
    make_evaluator: Callable,
    seed: int,
    generations: int,
    pop_size: int | None,
    output_dir: str | None,
    workers: int,
    progress_every: int,
    decode: str | None,
    summary: dict | None = None,
) -> RunResult:
    """Evolve one population on one task and save what it produced.

    ``make_evaluator(settings, seed)`` builds the task's evaluator. With
    ``output_dir`` the run record goes to ``<variant>_seed<seed>.json`` and
    the champion (the solver if the run solved, else the fittest genome) to
    ``<variant>_seed<seed>_champion.xml``.
    """
    set_global_seed(seed)
    config = load_config(config_name, pop_size=pop_size)
    settings = DecodeSettings.from_config(config.genome_config, decode)
    factory = partial(make_evaluator, settings, seed)
    evaluator = factory()
    population = neat.Population(config, seed=seed)

    print(
        f"[{variant}] seed={seed} pop={config.pop_size} generations={generations} "
        f"decode={settings.strategy}",
        flush=True,
    )

    def checkpoint(generation, genome, evaluation, record_best) -> None:
        """Keep every record-setting genome and every 25th generation's best."""
        if record_best or generation % 25 == 0:
            directory = Path(output_dir) / "checkpoints"
            directory.mkdir(parents=True, exist_ok=True)
            write_genome(genome, directory / f"gen{generation:05d}.xml", evaluator.layouts)

    try:
        result, champion = evolve(
            population,
            evaluator,
            generations=generations,
            variant=variant,
            seed=seed,
            progress_every=progress_every,
            workers=workers,
            evaluator_factory=factory,
            on_generation=checkpoint if output_dir else None,
            config_summary={"config": str(config_name), **asdict(settings), **(summary or {})},
        )
    finally:
        evaluator.close()

    print(result.verdict(), flush=True)
    if output_dir:
        record = result.save(output_dir)
        if champion is not None:
            write_genome(
                champion, record.with_name(f"{result.stem}_champion.xml"), evaluator.layouts
            )
        print(f"wrote {record}")
    return result


def main(
    argv: list[str] | None,
    *,
    description: str,
    run: Callable[..., RunResult],
    generations: int,
    output_dir: str,
) -> int:
    """The experiments' shared command line."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--seed", type=int, default=0, help="Random seed of the run.")
    parser.add_argument("--generations", type=int, default=generations, help="Generation budget.")
    parser.add_argument(
        "--population", type=int, default=None, help="Population size (default: the config's)."
    )
    parser.add_argument("--output-dir", default=output_dir, help="Where to write the results.")
    parser.add_argument("--config", default=None, help="A config name or path.")
    parser.add_argument(
        "--decode", choices=DECODES, default=None, help="Decode strategy (default: the config's)."
    )
    parser.add_argument("--workers", type=int, default=1, help="Processes for genome scoring.")
    parser.add_argument(
        "--progress-every", type=int, default=10, help="Generations between progress lines."
    )
    args = parser.parse_args(argv)
    options = {} if args.config is None else {"config_name": args.config}
    run(
        seed=args.seed,
        generations=args.generations,
        pop_size=args.population,
        output_dir=args.output_dir,
        decode=args.decode,
        workers=args.workers,
        progress_every=args.progress_every,
        **options,
    )
    return 0
