# K² Graph

K² Graph is an indirect encoding for neuroevolution. A genome is a directed
acyclic graph of small matrices. Each matrix couples blocks of neurons to
blocks of neurons, and a link in the graph refines one cell of a matrix with
another matrix, one level finer; composing the graph from its root (by
Kronecker product) gives the weight matrix of a recurrent network whose
neurons lie on a regular grid. Sensors and outputs sit at the task's own
coordinates and attach to the nearest neuron. Evolution edits the matrices,
the link weights and the graph, and a new node enters without changing what
the network computes.

This package is the Python reference implementation that accompanies the
paper comparing K² Graph with ES-HyperNEAT (Risi & Stanley, 2012) on the
hard maze, the dual task and the left & right retina task. The genome is a
[neat-python](https://github.com/CodeReclaimers/neat-python) genome type, and
the tasks are the
[gymnasium-hardmaze](https://github.com/Teaspoon-AI/gymnasium-hardmaze) and
[gymnasium-retinatask](https://github.com/Teaspoon-AI/gymnasium-retinatask)
environments.

## Install

The project uses [uv](https://docs.astral.sh/uv/). neat-python and the two
environments are installed from pinned git revisions (see `pyproject.toml`).

```bash
uv sync
uv run pytest
```

## Run the experiments

```bash
uv run k2-hardmaze --seed 0     # hard maze, up to 1000 generations
uv run k2-dualtask --seed 0     # dual task, up to 500 generations
uv run k2-retina   --seed 0     # retina, up to 2000 generations
```

Every experiment takes the same options:

| option | meaning | default |
| --- | --- | --- |
| `--seed` | random seed of the run | 0 |
| `--generations` | generation budget | 1000 / 500 / 2000 |
| `--population` | population size | 300 (from the config) |
| `--output-dir` | where results are written | `results/k2-<task>` |
| `--config` | a config name or path | the task's shipped config |
| `--decode` | `adaptive` or `grid` | `adaptive` (from the config) |
| `--workers` | processes that score genomes | 1 |
| `--progress-every` | generations between progress lines | 10 |

A run stops when a genome solves the task. It writes
`<variant>_seed<seed>.json`, the per-generation record, and
`<variant>_seed<seed>_champion.xml`, the solving genome (or the fittest one
if the run did not solve). A run repeats exactly from its seed, with any
number of workers.

To score saved maze champions again with their weights rounded to a few bits
and their neuron states in fixed point:

```bash
uv run k2-quantized-maze results/k2-hardmaze
```

## Configuration

The shipped configs (`src/k2graph/experiments/configs/`) hold the paper's
configuration. The `[K2Genome]` section is the encoding's side:

| setting | value | config item |
| --- | --- | --- |
| node matrices | 16 x 16 | `axis_size` |
| mutations per offspring | one, drawn by roulette | |
| parameter edit / add link / add node | 0.94 / 0.03 / 0.02 | `parameter_edit_prob`, `add_link_prob`, `add_node_prob` |
| within a parameter edit: matrix edit / link weight / clear cell | 0.5 / 0.5 / 0.01 | `matrix_edit_rate`, `link_weight_rate`, `clear_cell_rate` |
| matrix edit, maze and dual task | `rank1`: share 0.9, scale 1.0, otherwise a one-cell step | `matrix_edit`, `rank1_share`, `rank1_step` |
| matrix edit, retina | `cell`: a one-cell step | `matrix_edit` |
| one-cell step, link-weight step, new link weight | Gaussian, standard deviation 0.5 | `weight_step` |
| maximum depth | 1 | `max_depth` |
| growth | neutral: an all-ones child on a weight-1 link | |
| layout, maze and dual task | 2D; founder shapes `xxxy`, `xyxy`, `xyyy` (8 x 2, 4 x 4, 2 x 8), later levels `xyxy` | `founder_shapes`, `later_levels` |
| layout, retina | 3D; `xyzz` then `xyzx` (2 x 2 x 4, then 4 x 2 x 2 per block) | `founder_shapes`, `later_levels` |
| distance coefficients (disjoint / excess / weight) | 2.0 / 1.0 / 0.4 | `compatibility_*_coefficient` |
| initial compatibility threshold | 1.0 | `[K2SpeciesSet] compatibility_threshold` |
| species representative | a random member | `[K2SpeciesSet] representative` |
| decode | `adaptive` | `decode` |
| population | 300 | `[NEAT] pop_size` |
| generations: maze / dual task / retina | 1000 / 500 / 2000 | `--generations` |
| network steps | 2 per simulation step (maze, dual task); 4 per pattern (retina) | fixed by the task |

The matrix edit is the one setting that differs between tasks. Sensor and
output coordinates are the tasks' own.

### Decode strategies

`adaptive` gives one neuron per leaf of the genome's refinement tree: a
block of neurons is subdivided only where a link refines a cell in its row
or column. `grid` subdivides every block to the genome's depth. The grid
pattern is the leaf pattern repeated, entry for entry, and the two networks
compute the same outputs up to floating-point summation order (the tests
hold them to 1e-9). The adaptive network is smaller: refining one cell of a
16 x 16 root gives 46 neurons against the grid's 256.

## Relation to the C# implementation

The paper's results were produced by a C# implementation of the same
encoding (`k2/K2Genome.cs` and its drivers in the `k2-es-hyperneat`
repository), running in the simulator and SharpNEAT loop of the original
ES-HyperNEAT release. This package mirrors that implementation's genome,
mutation operators, compatibility distance, layout and decode, and reads its
files:

```python
from k2graph import read_genome, read_population, decode

genome = read_genome("champion.xml")  # a k2-genome document
genomes, registry, generation = read_population("pop_g0100.xml")
```

`tests/test_csharp_parity.py` checks the two against each other on genomes
saved by the C# build: the same sensor attachment, the same leaf neurons, the
same composed pattern (to a relative 1e-10) and the same network outputs (to
1e-9), and for the retina the same fitness.

What is the same and what is not:

- **Same:** the genome, the mutation operators and their rates, crossover,
  the distance, the layouts, the decoded network, the retina task.
- **The evolution loop differs.** The C# runs use SharpNEAT: an offspring is
  either one parent's copy with one mutation or a crossover without mutation,
  parents are drawn in proportion to fitness, elitism is a proportion of each
  species (0.1 on the maze and the dual task, 0.2 on the retina), and the
  compatibility threshold is steered toward 48 to 50 species on the maze and
  the dual task and 28 to 30 on the retina. Here the loop is neat-python's: every
  offspring is a crossover of two parents drawn uniformly from the top fifth
  of a species (a copy when both draws are the same genome) followed by one
  mutation, two elites per species survive, and the threshold is steered
  toward 10 species. The population settings are in the configs' sections
  other than `[K2Genome]`.
- **Random numbers differ**, so a seed does not give the same run in the two
  implementations.
- **The robot simulator differs.** `gymnasium-hardmaze` is a separate
  implementation of the maze and dual-task worlds. The experiments scale the
  turn outputs so the robot turns at most 18 degrees per step, as in the C#
  runs. The two simulators still do not agree step for step, and a recurrent
  controller can amplify a small difference, so a genome's fitness in one is
  not exactly its fitness in the other. In the dual task the C# runs keep the
  first food item at a fixed position and draw the other three once per run;
  here all four are drawn once per run.
- **Arithmetic.** The C# network sums a neuron's inputs in a fixed pairwise
  order, which makes neutral growth and the agreement of its results exact
  to the bit. Here the sums are numpy's, and both hold to rounding. The C#
  implementation has the adaptive network only; the grid strategy is this
  package's.
- **Files.** The C# runtime's reading of a saved number can differ from the
  correctly rounded value in the last bit, so a genome read here can differ
  from the one the C# program holds by that much.

## Layout of the code

| module | contents |
| --- | --- |
| `k2graph.genome` | the genome: mutation, crossover, distance; the innovation registry |
| `k2graph.layout` | the neuron grid; attachment of sensors and outputs |
| `k2graph.decode` | the composed pattern and the network, adaptive and grid |
| `k2graph.quantize` | round-to-nearest weight quantization |
| `k2graph.files` | genome and population files, in the C# format |
| `k2graph.neat_compat` | the species set and reproduction classes used with neat-python |
| `k2graph.runner` | the generation loop and run records |
| `k2graph.experiments` | the three tasks, their configs, and the quantized maze re-scoring |

## License

Apache License 2.0; see `LICENSE`.
