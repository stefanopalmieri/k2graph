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
[neat-python](https://github.com/CodeReclaimers/neat-python) genome type,
evolved with the generation step of SharpNEAT (the loop the paper's runs
use) written as neat-python reproduction and species classes. The tasks are
the [gymnasium-hardmaze](https://github.com/Teaspoon-AI/gymnasium-hardmaze)
and [gymnasium-retinatask](https://github.com/Teaspoon-AI/gymnasium-retinatask)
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

## Quantized evolution

A genome can be evolved on an integer grid instead of in floats. With
`genome_bits` set in `[K2Genome]`, every matrix entry and link weight is a
signed integer code of that many bits times `genome_step`. After each
mutation the genome is rounded back onto the grid and clipped to the largest
code, so selection only ever sees quantized genomes; values already on the
grid are not touched, and crossover of two quantized genomes is quantized.
`genome_rounding` is `nearest`, or `stochastic` (round up with probability
equal to the fractional part, so a mutation smaller than half a code still
moves it some of the time, without bias). The step must be 1/n, which keeps
the all-ones child and the weight-1 link of neutral growth on the grid, so
growth stays neutral. The decoded weights are products of the codes and are
not rounded again; `activation_bits` holds neuron states and sensor signals
in fixed point.

Four maze configs are shipped, each the float maze config plus four lines:

| config | codes | step | value range | rounding | activations |
| --- | --- | --- | --- | --- | --- |
| `k2_hardmaze_q8` | INT8 | 1/8 | ±15.875 | nearest | 16 bit |
| `k2_hardmaze_q4` | INT4 | 1/2 | ±3.5 | nearest | 16 bit |
| `k2_hardmaze_q4s` | INT4 | 1/2 | ±3.5 | stochastic | 16 bit |
| `k2_hardmaze_q4w` | INT4 | 1 | ±7 | stochastic | 16 bit |

```bash
uv run k2-hardmaze --config k2_hardmaze_q4s --seed 0
```

The four correspond to the cells of an earlier experiment run with the
previous Python port; no results of this code are reported here. The same
lines work in a copy of the dual-task or retina config, passed to `--config`
by path. The champion file holds a quantized genome exactly, and
`K2Genome.codes` gives its integer codes.

This is separate from `k2-quantized-maze` above, which rounds the weights of
champions that were evolved in floats.

## CarRacing from pixels (exploratory)

Not one of the paper's tasks: K² Graph driving Gymnasium's `CarRacing-v3`
from the image, with settings that are ours and still changing.

```bash
uv sync --extra carracing                  # Box2D, pygame, Pillow
uv run --extra carracing k2-carracing --seed 0 --population 150 --workers 8
uv run --extra carracing k2-carracing --replay champion.xml --episodes 10 --video drive.gif
uv run --extra carracing k2-carracing --benchmark   # steps per second, cost of a generation
```

The frame, without its indicator bar, is averaged down to 8 x 8 per colour
channel. The neurons are a 3D grid whose founder level is four layers of
2 x 2; the red, green and blue images sit on the first three layers and the
four outputs (left, right, gas, brake) on the last. A pixel's signal is
divided by the number of pixels on its founder neuron, so growth stays
neutral. Every genome of a generation drives the same tracks, new ones each
generation; an episode ends early when no new tile has come for 100 steps.
A genome whose score reaches 900 is driven on 100 fresh full-length tracks,
and the run is solved if that mean reaches 900 (Gymnasium's bar). The task's
settings are the `[CarRacing]` section of `configs/k2_carracing.ini` and
options of `k2-carracing`; the module docstring
(`k2graph/experiments/carracing.py`) has the details.

On x86-64 the extra installs from wheels. On aarch64 Box2D has no wheel: it
is built from the `box2d-py` source, which needs `swig`, a C++ compiler and
the Python headers (on Debian or Ubuntu: `swig build-essential python3-dev`).
The environment draws its frames off screen and needs no display.

## Pruning

`k2graph.prune` finds the neurons of a decoded network that can matter. It
is an analysis tool and plays no part in scoring.

```python
from k2graph import decode, prune

result = prune(decode(genome, layouts))
result.summary()  # neurons, connections, effective_*, kept_*
result.network  # same outputs, everything else cleared
```

`effective` is the set of neurons on some path from a sensor to an output
(a forward sweep from the sensors and a backward sweep from the outputs;
cycles and self-connections on such paths count). `kept` is what the pruned
network needs to give the same outputs. The two differ when a neuron's value
at zero input is not zero: the maze and dual-task unit gives 0.5, so a neuron
no sensor reaches still feeds a constant to whatever it connects to, and it
is kept if it reaches an output. The retina unit is zero at zero, and there
`kept` is `effective`. `result.compact()` removes the dropped neurons.

## Drawing

The figures need matplotlib: `uv sync --extra viz` (or
`pip install k2graph[viz]`).

```bash
uv run k2-draw champion.xml --task maze -o network.pdf            # the network on its layout
uv run k2-draw champion.xml --task retina --pruned -o pruned.png  # only what can affect an output
uv run k2-draw a.xml b.xml c.xml --task maze -o panels.pdf        # side by side as (a), (b), (c)
uv run k2-draw champion.xml --task maze --genome -o genome.svg    # the matrices and their links
uv run k2-draw champ_g6.xml champ_g21.xml --task maze --composite -o lineage.pdf
```

`--task` is `maze`, `dual` or `retina`; a file is a champion saved by this
package or a genome file of the C# implementation; the output is a PDF, an
SVG or a PNG by its extension. The figures follow the network figures of the
ES-HyperNEAT paper (its Figures 10, 13 and 19):

- White page, no axes or legend. A neuron is a small open circle at its
  layout position, with a smaller circle inside it if it connects to itself.
  A connection is a straight line, black if positive and red if negative, as
  wide as it is strong.
- Sensors and outputs are filled black dots at the task's own coordinates.
  They are not neurons: each attaches to one, and the attachment is a thin
  black line of fixed width (0.5 pt). On the robot tasks their rows lie on
  grey bands named Outputs, Rangefinders and Radar in the margin at the left.
- Every connection is drawn. The strongest is 2 pt wide up to 250
  connections and thinner beyond that, in proportion to the square root of
  their number (0.69 pt for the 2116 connections of a depth-1 maze
  champion), so that a dense network stays a drawing of lines.
  `--min-strength 0.1` leaves out connections under a tenth of the strongest
  and `--max-edges N` keeps the N strongest; both are off by default.
- The retina's layout is three-dimensional and is drawn flat: across the page
  is the layout's x (left retina on the left), up the page its y (inputs at
  the bottom, outputs at the top), and a unit of z moves a neuron 0.09 to the
  right and 0.07 up, so that neurons differing only in z sit side by side.
  Sensors are drawn a row below their coordinates and outputs a row above,
  clear of the neurons.
- The caption gives the network drawn (`ANN: 46 n, 2116 c`; with `--pruned`,
  the neurons and connections kept) and the genome (`K²: 2 nodes, 1 link`).
- `--blocks` outlines in light grey the grid region each neuron stands for
  (robot tasks), and `--decode grid` draws the full grid instead of the
  adaptive network.

`--genome` draws each node matrix as a picture (black positive, red negative,
white zero) and each link as an arrow from the cell it refines to its child.
`--composite` (maze) stacks, per file, the genome, the network and the
robot's path through the maze from one episode of `HardMaze-v0`, over a
caption with the generation (from a file name ending `_g<N>`), the sizes and
that episode's fitness. In Python: `k2graph.visualize.load`, `draw_network`,
`draw_genome`, `draw_panels`, `draw_trajectory` and `draw_composite`, each
returning the matplotlib figure.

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
| quantized genome | off | `genome_bits`, `genome_step`, `genome_rounding`, `activation_bits` |
| population | 300 (a baseline; the size varies by a few genomes) | `[NEAT] pop_size` |
| offspring | half asexual (a copy with one mutation), half sexual (a crossover, no mutation) | `[SharpNeatReproduction] offspring_asexual`, `offspring_sexual` |
| elitism, per species | 0.1 of its target size on the maze and the dual task, 0.2 on the retina | `[SharpNeatReproduction] elitism_proportion` |
| parents | roulette wheel over the fittest 0.8 of the species | `[SharpNeatReproduction] selection_proportion` |
| interspecies mating | 0.01 of sexual offspring | `[SharpNeatReproduction] interspecies_mating` |
| species count steered toward | 48 to 50 on the maze and the dual task, 28 to 30 on the retina | `[K2SpeciesSet] target_species_min`, `target_species_max` |
| species drop-off | 200 generations without improvement | `[SharpNeatStagnation] dropoff_age` |
| fitness of a genome that does not decode | 1e-7, the floor of every fitness | `k2graph.neat_compat.MIN_GENOME_FITNESS` |
| generations: maze / dual task / retina | 1000 / 500 / 2000 | `--generations` |
| network steps | 2 per simulation step (maze, dual task); 4 per pattern (retina) | fixed by the task |

The matrix edit, the layout, the elitism proportion and the species range
are what differ between tasks; the last two are the C# drivers' values as
they stand. The species range is a pair of numbers in the config and does
not follow `--population` (the C# retina driver uses a tenth of the
population, less two, to a tenth). Sensor and output coordinates are the
tasks' own.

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
- **The evolution loop follows SharpNEAT's**, the one the C# runs use
  (`k2graph.neat_compat`): species sized by mean fitness, an elite kept per
  species, offspring half asexual (one mutation) and half sexual (crossover,
  no mutation), roulette-wheel parents from the fittest 0.8 of a species,
  interspecies mating, offspring placed in their parents' species first and
  compared against a random member, the compatibility threshold steered
  toward a range of species counts with an accelerating step, and species
  drop-off. What still differs:
  - Random numbers: the generators and the order of draws differ, so a seed
    does not give the same run in the two implementations.
  - Order: C# walks its species table in hash-table order and sorts a
    species with an unstable sort; here species are walked in order of
    creation and genomes of equal fitness keep their previous order. This
    changes which of several equal genomes is an elite, which species a
    genome joins when it fits several, and the walk of the interspecies
    roulette wheel.
  - Scoring: C# scores a genome once and elites keep their fitness; here
    every genome is scored every generation. Scoring is deterministic, so
    the fitness is the same.
  - The check for a 5 % change in mean genome size is done in double
    precision here and in single precision in C#.
  - SharpNEAT's pruning phase, which the C# drivers switch off, is absent.
- **The robot simulator differs.** The maze and the dual task run in
  `gymnasium-hardmaze`, not the C# engine, with the robot's turn rate set
  to the C# runs' 18 degrees per step. A genome's fitness here is close to
  its C# fitness but not the same: the two simulators differ in the last
  digits of the robot's heading, and a pie-slice sensor that switches one
  step earlier or later can send a trajectory elsewhere. In the dual task
  the C# runs keep the first food item at a fixed position and draw the
  other three once per run; here all four are drawn once per run.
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
| `k2graph.prune` | the neurons and connections that can affect an output |
| `k2graph.visualize` | figures of a network and of a genome (needs matplotlib) |
| `k2graph.files` | genome and population files, in the C# format |
| `k2graph.neat_compat` | SharpNEAT's generation step as neat-python reproduction, species and stagnation classes |
| `k2graph.runner` | the generation loop and run records |
| `k2graph.experiments` | the three tasks, their configs, the quantized maze re-scoring, and CarRacing |

## License

Apache License 2.0; see `LICENSE`.
