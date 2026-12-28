# K² Graph

K² Graph is an indirect encoding for neuroevolution. A genome is a directed
acyclic graph of small matrices. Each matrix couples blocks of neurons to
blocks of neurons, and a link in the graph refines one cell of a matrix with
another matrix, one level finer; composing the graph from its root (by
Kronecker product) gives the weight matrix of a recurrent network whose
neurons lie on a regular grid. Sensors and outputs sit at the task's own
coordinates and attach to the nearest neuron. Evolution edits the matrices,
the link weights and the graph, and a new node enters without changing what
the network computes. The equations are in
[The mathematics](#the-mathematics).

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

## The mathematics

What the code computes, as equations. Indices start at 0, $`J_m`$ is the
$`m \times m`$ matrix of ones, $`E_{rc}`$ the $`a \times a`$ matrix with a
one at $`(r, c)`$ and zeros elsewhere, $`\otimes`$ the Kronecker product and
$`\circ`$ the entrywise product.

### Genome

A genome is a set of nodes and a set of links. Node $`n`$ carries a matrix
$`M_n \in \mathbb{R}^{a \times a}`$, with $`a = 2^h`$ the same for every node
(`axis_size`). A link $`(p, (r, c), k, w)`$ refines cell $`(r, c)`$ of
parent $`p`$ with child $`k`$, at weight $`w`$; the code stores the cell as
the row-major index $`ra + c`$. Write $`\Lambda_n(r, c)`$ for the set of
pairs $`(k, w)`$ of the links that refine cell $`(r, c)`$ of node $`n`$; the
cell is *refined* if this set is not empty. A cell can carry several links,
to different children. The links form a directed acyclic graph, and the
*root* is node 1. A genome also carries the index of its founder shape (see
Layout), which never changes.

The *height* of a node is the longest chain of links below it, and the
*depth* of the genome is the largest height:

```math
h(n) = \begin{cases} 0 & \text{if no link has parent } n \\ 1 + \max\limits_{\text{links } (n,\,\cdot\,,\,k,\,\cdot)} h(k) & \text{otherwise} \end{cases}
\qquad\qquad D = \max_n h(n)
```

The code takes the maximum over all nodes, not only over paths from the
root; the operators below keep every node reachable from the root, so
$`D = h(1)`$. A genome with $`D`$ greater than `max_depth` does not decode.
Node ids and link innovation numbers come from a registry shared by the
whole run: a node id is a function of (cell, parent), an innovation number
of (cell, parent, child).

### Composed pattern

Each node has a pattern $`P_n`$, a square matrix of side $`a \cdot s_n`$
with $`s_n = a^{h(n)}`$. Cell $`(r, c)`$ of $`M_n`$ becomes an
$`s_n \times s_n`$ block: a uniform block if the cell is unrefined, and
otherwise the sum over its links of cell value times link weight times the
child's pattern:

```math
P_n = \sum_{r=0}^{a-1} \sum_{c=0}^{a-1} E_{rc} \otimes B_n^{rc},
\qquad
B_n^{rc} = \begin{cases}
M_n[r,c] \; J_{s_n} & \text{if } \Lambda_n(r,c) = \emptyset \\
\sum\limits_{(k,w) \in \Lambda_n(r,c)} M_n[r,c] \; w \; \bigl( P_k \otimes J_{s_n / (a s_k)} \bigr) & \text{otherwise}
\end{cases}
```

A node without links has $`P_n = M_n`$. A child whose pattern is smaller
than the block (its height is less than $`h(n) - 1`$) is brought to size by
the factor $`\otimes\, J_{s_n/(a s_k)}`$, which repeats each of its entries
over a square. With $`U_n`$ the 0/1 matrix that marks the unrefined cells of
$`M_n`$, the same definition in one line is

```math
P_n = (M_n \circ U_n) \otimes J_{s_n} \; + \sum_{\text{links } (n,(r,c),k,w)} w \, M_n[r,c] \;\, E_{rc} \otimes P_k \otimes J_{s_n/(a s_k)}
```

The *grid pattern* is $`G = P_1`$, of side $`N = a^{D+1}`$
(`compose_grid`). Entry by entry: write a grid index $`i`$ in base $`a`$ as
digits $`(i_0, \dots, i_D)`$, most significant first. Then
$`G[i,j] = F_1^0(i,j)`$ with

```math
F_n^{\ell}(i,j) = \begin{cases}
M_n[i_\ell, j_\ell] & \text{if } \Lambda_n(i_\ell, j_\ell) = \emptyset \\
\sum\limits_{(k,w) \in \Lambda_n(i_\ell, j_\ell)} M_n[i_\ell, j_\ell] \; w \; F_k^{\ell+1}(i,j) & \text{otherwise}
\end{cases}
```

Digit $`\ell`$ of the row index and digit $`\ell`$ of the column index pick
a cell of the matrix at level $`\ell`$; the recursion stops at the first
unrefined cell and ignores the remaining digits. The links of one cell are
added in order of innovation number, so the floating-point sum does not
depend on the order in which the genome acquired them; a term whose factor
$`M_n[r,c]\,w`$ is exactly zero is skipped.

### Adaptive decode

The adaptive decode keeps one neuron for every run of grid indices that the
pattern cannot tell apart. A digit string $`d = (d_0, \dots, d_m)`$ names a
block of neurons at level $`m`$. Rows and columns of a matrix index the same
blocks, so a link that refines cell $`(r, c)`$ subdivides block $`r`$ and
block $`c`$, each as its child is subdivided. The set $`S_n`$ of subdivided
blocks under node $`n`$ is

```math
S_n = \bigcup_{\text{links } (n,(r,c),k,w)} \;\; \bigcup_{b \in \{r,\, c\}} \Bigl( \{ (b) \} \cup \{ (b, t) : t \in S_k \} \Bigr)
```

The union is the *join* of the code (`_join`): where several children
subdivide one block, the block gets their common refinement. A link
subdivides whatever its weight and its cell's value, zero included. The
*leaves* are the strings not in $`S_1`$ whose proper prefixes all are, in
lexicographic order; $`\mathrm{level}(u)`$ is the length of leaf $`u`$ less
one, between 0 and $`D`$. Leaf $`u`$ *covers* the $`a^{D - \mathrm{level}(u)}`$
grid indices whose digits begin with $`u`$; these are consecutive, and
$`\lambda(i)`$ denotes the leaf covering index $`i`$.

The *leaf pattern* is $`L[u,v] = F_1^0(u,v)`$, the recursion above on the
leaves' digits (`compose_leaves`). It is well defined: when the cell
$`(u_\ell, v_\ell)`$ is refined, both blocks are subdivided, so both leaves
have a digit $`\ell + 1`$. The grid pattern is the leaf pattern with every
leaf repeated over the indices it covers:

```math
G[i,j] = L[\lambda(i), \lambda(j)] \qquad \text{for all } 0 \le i, j < a^{D+1}
```

### Network

There is one neuron per leaf (adaptive) or per grid index (grid). Let
$`A`$ be the pattern, $`L`$ or $`G`$. A neuron at level $`\ell`$ is one of
$`a^{\ell}`$ that stand where one founder-level neuron would, and sends that
share of its row of the pattern:

```math
W[u,v] = a^{-\mathrm{level}(u)} \, A[u,v]
```

In the grid network every neuron has level $`D`$. Sensor $`i`$ is attached
to neuron $`m_i`$ and output $`j`$ reads neuron $`o_j`$ (see Layout). A
sensor is not a neuron: its signal $`\sigma_i`$ is a source that sends row
$`m_i`$ of the pattern, without the share. All neurons update together,
from $`x^0 = 0`$:

```math
x^{t+1}_v = \varphi\Bigl( \sum_u x^t_u \, W[u,v] \; + \; \sum_i \sigma_i \, A[m_i, v] \Bigr), \qquad y_j = x_{o_j}
```

One call of `activate` holds the signals for a fixed number of steps (2 on
the maze and the dual task, 4 on the retina) and the state carries over to
the next call. The unit $`\varphi`$ is

```math
\varphi(z) = \frac{1}{1 + e^{-4.9 z}} \;\; \text{(maze, dual task)}, \qquad \varphi(z) = \frac{2}{1 + e^{-4.9 z}} - 1 \;\; \text{(retina)}
```

The two networks compute the same outputs. If the grid state is the leaf
state repeated, $`x_i = x_{\lambda(i)}`$, then the input to grid neuron
$`j`$ is

```math
\sum_i x_{\lambda(i)} \, a^{-D} \, L[\lambda(i), \lambda(j)] = \sum_u a^{D - \mathrm{level}(u)} \, a^{-D} \, x_u \, L[u, \lambda(j)] = \sum_u x_u \, W[u, \lambda(j)]
```

which is the input to leaf $`\lambda(j)`$, so the states stay equal; the
sensor terms agree because the adaptive network attaches a sensor to the
leaf covering its grid neuron. In floating point the two sums are taken in
different orders and agree to rounding.

### Neutral growth

*Add node* draws a node $`p`$ and a cell $`(r, c)`$ of it, both uniformly
(zero cells included). The child's id is the registry's for that cell and
parent; if the genome already has that node, nothing happens. Otherwise the
genome gains a child $`k`$ with $`M_k = J_a`$ and a link
$`(p, (r,c), k, w)`$, where $`w = 1`$ if the cell was unrefined and
$`w = 0`$ if it already carried a link. The addition is undone if it raised
the depth to a value above `max_depth`.

**Proposition.** Let $`g'`$ be $`g`$ after an add-node, with grid patterns
$`G'`$ and $`G`$ and depths $`D'`$ and $`D`$. Then $`D' - D \in \{0, 1\}`$,
$`G' = G \otimes J_{a^{D'-D}}`$, and for every sequence of sensor signals
the networks of $`g'`$ and $`g`$ give the same outputs, under either decode.

*Sketch.* The new child has height 0 and $`P_k = J_a`$, so heights rise by
at most one. If the cell was unrefined, its block changes from
$`M_p[r,c]\,J_{s_p}`$ to
$`M_p[r,c] \cdot 1 \cdot (J_a \otimes J_{s'_p/a}) = M_p[r,c]\,J_{s'_p}`$;
if it was refined, the new link adds zero. Every other block of $`P_p`$ is
uniform or a sum of terms $`P_q \otimes J`$, and a block of either kind at the
new size $`s'_p`$ is the old block $`\otimes\, J_{s'_p/s_p}`$. Hence
$`P'_p = P_p \otimes J_{s'_p/s_p}`$, and by the same step
$`P'_n = P_n \otimes J_{s'_n/s_n}`$ for every ancestor $`n`$ up to the
root. If $`D' = D`$ the grid network is unchanged. If $`D' = D + 1`$, index
the new grid by pairs $`(i, e)`$, $`0 \le e < a`$, so that
$`G'[(i,e),(j,f)] = G[i,j]`$, and suppose $`x'_{(i,e)} = x_i`$. The input
to neuron $`(j, f)`$ is

```math
\sum_{i} \sum_{e=0}^{a-1} x_i \, a^{-(D+1)} \, G[i,j] \; + \; \sum_i \sigma_i \, G[m_i, j] \; = \; \sum_i x_i \, a^{-D} \, G[i,j] \; + \; \sum_i \sigma_i \, G[m_i, j]
```

the input to neuron $`j`$ of the old network: the $`a`$ children of a
neuron each send $`1/a`$ of what it sent. The sensor term uses the fact
that attachment descends level by level (Layout), so a sensor's new neuron
is $`(m_i, e)`$ for some $`e`$, and likewise for the outputs. The states
therefore stay equal and so do the outputs. The adaptive networks follow by
the equivalence of the previous section. $`\square`$

The statement is exact in real arithmetic; in floating point the outputs
agree to rounding. Growth changes what later mutations can reach, not what
the network computes: the child's entries and the link weight are new
parameters, and in the adaptive network the blocks of row and column
$`r`$ and $`c`$ of $`p`$ become separate neurons.

### Layout

A layout places the grid neurons of each depth in $`[-1, 1]^{\mathrm{dims}}`$,
dims 2 or 3. The index of a neuron at depth $`d`$ has $`(d+1)\,h`$ bits,
$`h`$ per digit; write them $`\beta_0, \beta_1, \dots`$ from the most
significant. Each bit halves the space along one axis. A *level string* of
$`h`$ letters names the axes of one digit's bits, coarsest first (`xyyy`:
16 blocks, 2 along x by 8 along y). A layout is a list of level strings,
the founder's first; with $`n`$ letters written in all, bit $`j \ge n`$
takes the letter at $`n - h + ((j - n) \bmod h)`$, that is, the last string
repeats. The founder shapes of a config differ in the first string only,
and a genome uses the layout of its shape.

For each axis $`\alpha`$, the bits assigned to it, in order, form the
binary number $`c_\alpha`$ of $`b_\alpha`$ bits. On the x axis the bits are
read as a Gray code and decoded,
$`c_x \leftarrow c_x \oplus (c_x \gg 1) \oplus (c_x \gg 2) \oplus \cdots`$,
so mirroring a neuron about $`x = 0`$ flips one bit of its index. The
neuron's coordinate on axis $`\alpha`$ is

```math
q_\alpha = -1 + \frac{2 \, c_\alpha}{2^{b_\alpha} - 1}
```

a regular grid with the end points included. The grids of successive depths
are not nested: a neuron's children do not lie inside a cell around it.

Sensors and outputs are points $`p`$ of the same space at the task's
coordinates. At depth 0 a point attaches to the neuron with

```math
c_\alpha = \mathrm{round}\Bigl( \frac{(p_\alpha + 1)\,(2^{b_\alpha} - 1)}{2} \Bigr)
```

on every axis, a half rounding to the even integer. At depth $`d \ge 1`$
the neuron $`m^{(d)}`$ is found from $`m^{(d-1)}`$ among its $`a`$ children,

```math
m^{(d)} = \arg\min_{a\, m^{(d-1)} \,\le\, k \,<\, a\, m^{(d-1)} + a} \; \lVert q^{(d)}_k - p \rVert^2
```

with $`q^{(d)}_k`$ the position of neuron $`k`$ at depth $`d`$ and the
lowest $`k`$ winning a tie. This is not always the nearest neuron of the
grid at depth $`d`$; it keeps a point inside its depth-0 block, which the
proposition needs. The grid network uses $`m^{(D)}`$ and the adaptive
network $`\lambda(m^{(D)})`$.

### Mutation and distance

An offspring made by mutation receives one operator. Below,
$`\mathcal{N}(0, \sigma^2)`$ is a normal draw with $`\sigma`$ =
`weight_step`, and a uniform draw of a node or a link is over all of the
genome's:

| operator | probability | effect |
| --- | --- | --- |
| add node | $`\pi_{\mathrm{node}} / \Pi`$ | as in Neutral growth |
| add link | $`\pi_{\mathrm{link}} / \Pi`$ | see below |
| matrix edit | $`(\pi_{\mathrm{par}} / \Pi)\,(\rho_M / R)`$ | on a uniform node $`n`$, see below |
| link-weight step | $`(\pi_{\mathrm{par}} / \Pi)\,(\rho_W / R)`$ | on a uniform link, $`w \leftarrow w + \mathcal{N}(0, \sigma^2)`$ |
| clear cell | $`(\pi_{\mathrm{par}} / \Pi)\,(\rho_C / R)`$ | $`M_n[r,c] \leftarrow 0`$ |

Here $`\Pi = \pi_{\mathrm{node}} + \pi_{\mathrm{link}} + \pi_{\mathrm{par}}`$
(`add_node_prob`, `add_link_prob`, `parameter_edit_prob`) and
$`R = \rho_M + \rho_W + \rho_C`$ (`matrix_edit_rate`, `link_weight_rate`,
`clear_cell_rate`), with $`\rho_W = 0`$ in a genome without links. The
config values are weights, not probabilities: the shipped 0.94, 0.03 and
0.02 sum to 0.99, and 0.5, 0.5 and 0.01 to 1.01.

The matrix edit with `matrix_edit = rank1` is, with probability `rank1_share`,
the rank-one edit

```math
M_n \leftarrow M_n + s \, u v^{\top}, \qquad u, v \sim \mathcal{N}(0, I_a) \text{ independent}, \quad s = \texttt{rank1\_step}
```

which moves every entry, zeros included; otherwise, and always with
`matrix_edit = cell`, it is the one-cell edit

```math
M_n[r,c] \leftarrow M_n[r,c] + \mathcal{N}(0, \sigma^2), \qquad (r,c) \text{ uniform over the } a^2 \text{ cells}
```

Clear cell and add link choose a cell the same way: a node uniformly among
those with a non-zero entry, then one of its non-zero cells uniformly;
neither does anything if every matrix is zero. Add link then draws a child
$`k`$ uniformly among all nodes and, unless $`k = p`$ or $`p`$ can be
reached from $`k`$ (a cycle), sets the link $`(p, (r,c), k, w)`$ with
$`w \sim \mathcal{N}(0, \sigma^2)`$, replacing the weight if the genome
already has that link. Add link does not check the depth, so it can produce
a genome that does not decode. A founder is a zero root matrix after one
mutation. Crossover copies the fitter parent's nodes and links (the second
parent's on a tie) and, for each that the other parent also has, takes the
other's matrix or weight with probability 1/2, whole; parents of different
shapes are not mixed.

The compatibility distance uses the links only. Let $`I_1, I_2`$ be the
innovation numbers of two genomes of one shape, both non-empty,
$`\tau = \min(\max I_1, \max I_2)`$, and among the innovations in exactly
one genome let $`n_D`$ be the number that are $`\le \tau`$ (disjoint) and
$`n_E`$ the number above (excess). Then

```math
\delta = \frac{c_D \, n_D + c_E \, n_E}{\max(|I_1|, |I_2|)} \; + \; c_W \, \frac{1}{|I_1 \cap I_2|} \sum_{\iota \in I_1 \cap I_2} \bigl| w^{(1)}_\iota - w^{(2)}_\iota \bigr|
```

with the last term zero when no link matches. Two genomes without links
are at distance 0; a genome with links and one without, and any two
genomes of different shapes, are at distance $`\infty`$. The matrices do
not enter.

### Quantization and pruning

*Quantized genome.* With $`b`$ = `genome_bits`, step $`\Delta = 1/n`$ and
$`T = 2^{b-1} - 1`$, every matrix entry and link weight $`x`$ is replaced
after each mutation by

```math
x \leftarrow \Delta \cdot \mathrm{clip}\bigl( \mathrm{rnd}(x / \Delta),\, -T,\, T \bigr)
```

where rnd is rounding to the nearest integer, halves to even (`nearest`),
or $`\lfloor z \rfloor`$ plus one with probability $`z - \lfloor z \rfloor`$
(`stochastic`). A value already on the grid does not move. The values 1 of
neutral growth are on the grid, so the proposition holds for quantized
genomes.

*Rounded weights* (`weight_bits` $`= b`$, used by `k2-quantized-maze`). The
pattern, not the weight matrix, is rounded:

```math
A[u,v] \leftarrow s_v \cdot \mathrm{clip}\Bigl( \mathrm{rnd}\bigl( A[u,v] / s_v \bigr),\, -T,\, T \Bigr), \qquad s_v = \frac{\max |A|}{T}
```

with the maximum over the whole pattern (`tensor`) or over column $`v`$,
the weights into one neuron (`neuron`); $`s_v = 1/T`$ where that maximum is
zero, and rnd is halves to even. The weights and the sensor rows are then
taken from the rounded pattern. The grid pattern repeats the leaf pattern,
so both have the same maxima and round alike, and the two decodes still
agree.

*Fixed-point states* (`activation_bits` $`= b`$): each sensor signal, and
each state after each step, is replaced by
$`\mathrm{rnd}(x \,(2^b - 1)) / (2^b - 1)`$.

*Pruning.* Let $`u \to v`$ when $`W[u,v] \ne 0`$, and $`\to^{*}`$ be its
reflexive transitive closure. With $`S`$ the neurons that some sensor row
reaches directly, $`S = \{ v : A[m_i, v] \ne 0 \text{ for some } i \}`$, and
$`O`$ the output neurons,

```math
\mathrm{driven} = \{ v : s \to^{*} v,\; s \in S \}, \qquad
\mathrm{reaches} = \{ u : u \to^{*} o,\; o \in O \}, \qquad
\mathrm{effective} = \mathrm{driven} \cap \mathrm{reaches}
```

```math
\mathrm{kept} = O \cup \begin{cases} \mathrm{reaches} & \text{if } \varphi(0) \ne 0 \\ \mathrm{effective} & \text{if } \varphi(0) = 0 \end{cases}
```

Each closure is one breadth-first sweep. The pruned network sets to zero
every weight and sensor term into or out of a neuron outside kept, and
gives the same outputs.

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
