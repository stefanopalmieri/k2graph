"""Re-score saved maze champions at reduced precision.

The champions were evolved in floats. Here each is decoded again with its
network's weights rounded to a few bits (:func:`k2graph.quantize.quantize_rtn`)
and its neuron states held in fixed point, and driven through the same maze
episode. Nothing is retrained.

    k2-quantized-maze results/k2-hardmaze

Each argument is a ``k2-genome`` file or a directory of them (the
``*_champion.xml`` files ``k2-hardmaze`` writes, or champions saved by the C#
maze driver). One line is printed per precision setting: how many of the
champions still reach the goal.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ..files import read_genome
from ._common import DecodeSettings, load_config
from .hardmaze import K2MazeEvaluator

__all__ = ["SETTINGS", "main", "rescore"]

#: (label, weight_bits, weight_scale, activation_bits); 0 bits means floats.
SETTINGS = [
    ("float", 0, "tensor", 0),
    ("float w, a16", 0, "tensor", 16),
    ("float w, a8", 0, "tensor", 8),
    ("int8, a32", 8, "tensor", 32),
    ("int8, a16", 8, "tensor", 16),
    ("int8, a8", 8, "tensor", 8),
    ("int8/neuron, a16", 8, "neuron", 16),
    ("int4, a32", 4, "tensor", 32),
    ("int4, a16", 4, "tensor", 16),
    ("int4, a8", 4, "tensor", 8),
    ("int4/neuron, a16", 4, "neuron", 16),
    ("ternary, a16", 2, "tensor", 16),
    ("ternary/neuron, a16", 2, "neuron", 16),
]


def champion_files(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for path in map(Path, paths):
        files.extend(sorted(path.glob("*.xml")) if path.is_dir() else [path])
    return files


def rescore(files: list[Path], config_name: str = "k2_hardmaze") -> dict[str, list[bool]]:
    """Whether each champion reaches the goal under each precision setting."""
    base = DecodeSettings.from_config(load_config(config_name).genome_config)
    solved: dict[str, list[bool]] = {}
    for label, weight_bits, weight_scale, activation_bits in SETTINGS:
        evaluator = K2MazeEvaluator(base.quantized(weight_bits, weight_scale, activation_bits))
        genomes = [read_genome(path, evaluator.layouts) for path in files]
        solved[label] = [evaluator(genome).solved for genome in genomes]
        evaluator.close()
    return solved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Re-score maze champions at reduced precision")
    parser.add_argument("paths", nargs="+", help="k2-genome files or directories of them")
    parser.add_argument("--config", default="k2_hardmaze", help="A config name or path.")
    args = parser.parse_args(argv)

    files = champion_files(args.paths)
    print(f"{len(files)} champions")
    for label, solved in rescore(files, args.config).items():
        lost = " ".join(path.stem for path, ok in zip(files, solved, strict=True) if not ok)
        print(f"  {label:22s} {sum(solved):3d}/{len(files)} solve   lost: {lost}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
