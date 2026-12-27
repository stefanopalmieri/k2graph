"""K² Graph: an indirect encoding for neuroevolution.

A genome is a directed acyclic graph of small matrices; composing them by
Kronecker product gives the weight matrix of a recurrent network whose
neurons lie on a regular grid.

- :mod:`k2graph.genome`: the genome and its mutation, crossover and
  compatibility distance, as a neat-python genome type.
- :mod:`k2graph.layout`: the neuron grid and where sensors and outputs attach.
- :mod:`k2graph.decode`: the genome's network, by the adaptive or the grid
  strategy.
- :mod:`k2graph.quantize`: post-hoc weight quantization.
- :mod:`k2graph.prune`: the neurons and connections that can affect an output.
- :mod:`k2graph.visualize`: figures of a network and of a genome (needs
  matplotlib; not imported here).
- :mod:`k2graph.files`: genome and population files, shared with the C#
  implementation.
- :mod:`k2graph.neat_compat`: SharpNEAT's generation step for neat-python.
- :mod:`k2graph.runner`: the generation loop and run records.
- :mod:`k2graph.experiments`: the hard maze, the dual task and the retina.
"""

import os as _os

# A decoded network is at most a few hundred neurons, and genomes are scored
# in parallel by processes; BLAS threads on top of that only contend.
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    _os.environ.setdefault(_var, "1")

from .decode import K2Leaves, K2Network, compose_grid, compose_leaves, decode  # noqa: E402
from .files import read_genome, read_population, write_genome  # noqa: E402
from .genome import K2Genome, K2GenomeConfig, K2InnovationRegistry, K2Link  # noqa: E402
from .layout import K2Layout, fit_points  # noqa: E402
from .prune import Pruned, prune  # noqa: E402
from .quantize import quantize_rtn  # noqa: E402

__all__ = [
    "K2Genome",
    "K2GenomeConfig",
    "K2InnovationRegistry",
    "K2Layout",
    "K2Leaves",
    "K2Link",
    "K2Network",
    "Pruned",
    "compose_grid",
    "compose_leaves",
    "decode",
    "fit_points",
    "prune",
    "quantize_rtn",
    "read_genome",
    "read_population",
    "write_genome",
]
