"""Figures of a decoded network and of a genome, in the style of the network
figures of Risi & Stanley's ES-HyperNEAT paper (Artificial Life 18(4),
Figures 10, 13 and 19).

Needs matplotlib (``pip install k2graph[viz]``); the rest of the package does
not, and this module imports it only when a figure is drawn.

The network figure (:func:`draw_network`) is the network and nothing else, on
white: no axes, no legend.

- A neuron is a small open circle at its layout position. One with a
  self-connection has a smaller circle inside it.
- A sensor or an output is a filled black dot at the task's own coordinates.
  It is not a neuron: it attaches to one, and the attachment is a thin black
  line of fixed width (0.5 pt), since it has no weight.
- A connection is a straight line, black if positive and red if negative, its
  width in proportion to its strength (the strongest at 2 points, less in a
  dense network). Every connection is drawn unless ``max_edges`` or ``min_strength``
  says otherwise.
- On the robot tasks the output row and the two sensor rows lie on light grey
  bands, named in the first panel.
- The retina's three-dimensional layout is drawn flat: the page's horizontal
  is the layout's x (left retina on the left), its vertical the layout's y
  (inputs at the bottom, outputs at the top), and the layout's z shifts a
  neuron a little up and to the right, so that neurons differing only in z do
  not hide one another. The sensors are drawn a row below their coordinates
  and the outputs a row above theirs, clear of the neurons.
- Underneath, a caption in a serif face: ``ANN: 46 n, 2116 c`` (neurons and
  connections drawn) and ``K²: 2 nodes, 1 link`` (the genome).

:func:`draw_genome` draws the genome in the same terms: each node matrix as a
small picture (black positive, red negative, white zero) and each link as a
straight arrow from the cell it refines to its child, black or red by the
sign of its weight. :func:`draw_panels` sets several networks side by side as
(a), (b), (c); :func:`draw_composite` stacks, per genome, the genome, the
network and the robot's path through the maze.

``k2-draw`` is the command-line form::

    k2-draw CHAMPION.xml --task maze -o network.pdf
    k2-draw CHAMPION.xml --task retina --pruned -o effective.png
    k2-draw A.xml B.xml C.xml --task maze -o panels.pdf
    k2-draw CHAMPION.xml --task maze --genome -o genome.svg
    k2-draw G24.xml G106.xml --task maze --composite -o lineage.pdf
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .decode import (
    K2Network,
    bipolar_sigmoid,
    compose_grid,
    compose_leaves,
    decode,
    steepened_sigmoid,
)
from .genome import ROOT, K2Genome
from .layout import K2Layout
from .prune import prune

__all__ = [
    "Drawing",
    "NetworkGeometry",
    "draw_composite",
    "draw_genome",
    "draw_network",
    "draw_panels",
    "draw_trajectory",
    "geometry",
    "load",
    "main",
    "maze_trajectory",
]

BLACK = "#000000"
RED = "#e3120b"
BAND = "#d0d0d0"
BLOCK = "#c8c8c8"
SERIF = "DejaVu Serif"
ATTACHMENT_WIDTH = 0.5  # points
#: How far a unit of the layout's z moves a neuron on the page (x, y).
Z_SHIFT = (0.09, 0.07)
#: How far below (sensors) and above (outputs) their coordinates the retina's
#: terminals are drawn, which puts them on rows of their own, clear of neurons.
TERMINAL_SHIFT = 0.2
#: Left margin of a robot network, in layout units, for the band names.
NAME_MARGIN = 0.62

TASKS = ("maze", "dual", "retina")
BAND_NAMES = ("Outputs", "Rangefinders", "Radar")  # top to bottom


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:  # pragma: no cover - exercised without matplotlib
        raise ImportError("k2graph.visualize needs matplotlib: install k2graph[viz]") from error
    return plt


@dataclass
class NetworkGeometry:
    """Where a decoded network's neurons are.

    Attributes:
        centers: ``(neurons, dims)``, each neuron's position: its grid point,
            or for a leaf of the adaptive network that stands for a whole
            block, the middle of the block's grid points.
        low, high: ``(neurons, dims)``, the corners of the region of the grid
            each neuron stands for (half a grid step around its points).
        inputs, outputs: The neuron each sensor and each output attaches to.
    """

    centers: np.ndarray
    low: np.ndarray
    high: np.ndarray
    inputs: list[int]
    outputs: list[int]


def geometry(genome: K2Genome, layout: K2Layout, strategy: str = "adaptive") -> NetworkGeometry:
    """The positions of the neurons :func:`~k2graph.decode.decode` gives
    ``genome`` under ``strategy``, in the same order."""
    axis = layout.axis_size
    if strategy == "adaptive":
        leaves = compose_leaves(genome)
        depth = leaves.depth
        full = layout.neurons(depth)
        spans = [
            (start, start + full // axis ** len(digits))
            for start, digits in zip(leaves.start, leaves.digits, strict=True)
        ]
        find = leaves.leaf_of
    elif strategy == "grid":
        full = compose_grid(genome).shape[0]
        depth = 0
        while layout.neurons(depth) < full:
            depth += 1
        spans = [(index, index + 1) for index in range(full)]
        find = int
    else:
        raise ValueError(f"strategy must be 'adaptive' or 'grid', got {strategy!r}")
    points = np.array(layout.positions(full))
    half = np.array([1.0 / (side - 1) for side in layout.sides(full)])
    centers = np.array([points[a:b].mean(axis=0) for a, b in spans])
    low = np.array([points[a:b].min(axis=0) for a, b in spans]) - half
    high = np.array([points[a:b].max(axis=0) for a, b in spans]) + half
    inputs = [find(n) for n in layout.attach(layout.inputs, depth)]
    outputs = [find(n) for n in layout.attach(layout.outputs, depth)]
    return NetworkGeometry(centers, low, high, inputs, outputs)


def _page(points) -> np.ndarray:
    """Layout coordinates -> page coordinates (see the module docstring)."""
    points = np.asarray(points, dtype=float)
    if points.shape[1] == 2:
        return points
    return points[:, :2] + points[:, 2:3] * np.array(Z_SHIFT)


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _caption(ax, label: str | None, lines: Sequence[str], size: float) -> None:
    """Centred serif lines under the axes, the panel label at their left."""
    if label:
        ax.text(0.0, -0.035, label, transform=ax.transAxes, ha="left", va="top",
                fontfamily=SERIF, fontsize=size)  # fmt: skip
    ax.text(0.5, -0.035, "\n".join(lines), transform=ax.transAxes, ha="center", va="top",
            fontfamily=SERIF, fontsize=size, linespacing=1.35)  # fmt: skip


def draw_network(
    network: K2Network,
    where: NetworkGeometry,
    layout: K2Layout,
    *,
    genome: K2Genome | None = None,
    pruned: bool = False,
    blocks: bool = False,
    max_edges: int | None = None,
    min_strength: float = 0.0,
    width: float | None = None,
    label: str | None = None,
    caption: bool = True,
    extra: Sequence[str] = (),
    band_names: bool = True,
    name_size: float = 6.5,
    ax=None,
):
    """Draw a network on its layout; returns the matplotlib figure.

    Args:
        network: The decoded network.
        where: Its neurons' positions, from :func:`geometry`.
        layout: The layout it was decoded on (for the sensor and output points).
        genome: If given, the caption has a second line with its size.
        pruned: Draw the pruned network (:func:`k2graph.prune.prune`): only
            the neurons that can affect an output and the connections between
            them, which the caption then counts. A sensor whose neuron is
            pruned keeps the lines to the neurons it still feeds, drawn from
            the sensor itself.
        blocks: Outline in light grey the region of the grid each neuron
            stands for, which shows the adaptive network's leaf blocks at
            their true extents (2D layouts only).
        max_edges: Draw at most this many connections, the strongest. Default
            all of them.
        min_strength: Leave out connections weaker than this fraction of the
            strongest. Default 0: nothing is left out.
        width: Line width, in points, of the strongest connection. Default:
            2 points for up to 250 connections, and thinner in proportion to
            the square root of their number beyond that (never under 0.6),
            so that a dense network does not fill in.
        label: A panel label for the caption, e.g. ``"(a)"``.
        caption: Write the caption line(s) under the network.
        extra: More caption lines, after the sizes.
        band_names: Name the grey bands of a robot network, in the margin
            the bands run into at the left of the network.
        name_size: Font size of those names, in points; made smaller if the
            margin is narrower than the longest of them.
        ax: Axes to draw into; a new figure if None.
    """
    plt = _pyplot()
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Rectangle

    robot = layout.dims == 2
    weights = network.weights
    drawn = np.ones(network.neurons, dtype=bool)
    if pruned:
        result = prune(network)
        kept = result.kept
        weights = np.where(np.outer(kept, kept), weights, 0.0)
        drawn = kept

    if ax is None:
        figure = plt.figure(figsize=(4.8, 4.2) if robot else (4.4, 4.9), facecolor="white")
        ax = figure.add_axes([0.03, 0.15, 0.94, 0.83])
    else:
        figure = ax.figure
    centers = _page(where.centers)
    inputs, outputs = _page(layout.inputs), _page(layout.outputs)
    if not robot:
        inputs = inputs - (0.0, TERMINAL_SHIFT)
        outputs = outputs + (0.0, TERMINAL_SHIFT)
    names = []
    scale = float(np.abs(network.weights).max()) or 1.0

    # -- bands under the terminal rows of a robot network
    if robot:
        rows = sorted({round(y, 6) for y in (*inputs[:, 1], *outputs[:, 1])}, reverse=True)
        for y, name in zip(rows, BAND_NAMES, strict=False):
            ax.add_patch(Rectangle((-1.1 - NAME_MARGIN, y - 0.045), 2.2 + NAME_MARGIN, 0.09,
                                   color=BAND, linewidth=0, zorder=0))  # fmt: skip
            if band_names:
                names.append(ax.text(-1.14, y - 0.004, name, ha="right", va="center",
                                     fontsize=name_size, fontweight="bold"))  # fmt: skip
        if blocks:
            for low, high, show in zip(where.low, where.high, drawn, strict=True):
                if show:
                    ax.add_patch(Rectangle(low, *(high - low), fill=False, edgecolor=BLOCK,
                                           linewidth=0.4, zorder=1))  # fmt: skip

    # -- attachments, then connections weakest first
    ties = [(point, centers[n]) for point, n in zip(inputs, where.inputs, strict=True) if drawn[n]]
    ties += [(point, centers[n]) for point, n in zip(outputs, where.outputs, strict=True)]
    ax.add_collection(
        LineCollection(ties, colors=BLACK, linewidths=ATTACHMENT_WIDTH, zorder=2, capstyle="round")
    )
    sources, targets = np.nonzero(weights)
    between = sources != targets
    sources, targets = sources[between], targets[between]
    starts, ends, values = centers[sources], centers[targets], weights[sources, targets]
    # A sensor whose neuron is pruned still feeds the neurons that neuron's
    # weights lead to: those weights are drawn from the sensor itself.
    for point, neuron in zip(inputs, where.inputs, strict=True):
        if not drawn[neuron]:
            reached = np.flatnonzero((network.weights[neuron] != 0.0) & drawn)
            starts = np.concatenate([starts, np.tile(point, (len(reached), 1))])
            ends = np.concatenate([ends, centers[reached]])
            values = np.concatenate([values, network.weights[neuron, reached]])
    strength = np.abs(values) / scale
    order = np.argsort(strength, kind="stable")
    order = order[strength[order] >= min_strength]
    if max_edges is not None:
        order = order[len(order) - min(max_edges, len(order)) :]
    if width is None:
        width = float(np.clip(2.0 * np.sqrt(250.0 / max(len(order), 1)), 0.6, 2.0))
    segments = np.stack([starts[order], ends[order]], axis=1)
    colours = [BLACK if w > 0 else RED for w in values[order]]
    ax.add_collection(
        LineCollection(
            segments, colors=colours, linewidths=width * strength[order], zorder=3, capstyle="round"
        )  # fmt: skip
    )

    # -- neurons: open circles, smaller for the leaves of a split block
    span = (where.high - where.low)[:, :2].min(axis=1)
    radius = np.where(span < 0.6 * span.max(), 1.5, 2.3)  # points
    ax.scatter(*centers[drawn].T, s=(2 * radius[drawn]) ** 2, facecolors="white", edgecolors=BLACK,
               linewidths=0.6, zorder=4)  # fmt: skip
    loops = np.flatnonzero((np.diag(weights) != 0.0) & drawn)
    ax.scatter(*centers[loops].T, s=(1.0 * radius[loops]) ** 2, facecolors="white",
               edgecolors=BLACK, linewidths=0.5, zorder=5)  # fmt: skip
    # -- sensors and outputs: filled dots at the task's coordinates
    ax.scatter(*np.concatenate([inputs, outputs]).T, s=13, color=BLACK, linewidths=0, zorder=6)

    everything = np.concatenate([centers[drawn], inputs, outputs])
    low, high = everything.min(axis=0), everything.max(axis=0)
    if robot:  # the same frame for every robot network, so that panels align
        ax.set_xlim(-1.12 - NAME_MARGIN, 1.12)
    else:
        ax.set_xlim(low[0] - 0.06, high[0] + 0.06)
    ax.set_ylim(low[1] - 0.07, high[1] + 0.07)
    ax.set_aspect("equal")
    ax.axis("off")
    if names:  # shrink the names, if need be, to fit the margin left of the network
        ax.apply_aspect()
        room = np.diff(ax.transData.transform([(-1.1 - NAME_MARGIN + 0.03, 0), (-1.14, 0)])[:, 0])[
            0
        ]
        widest = max(name.get_window_extent().width for name in names)
        if widest > room:
            for name in names:
                name.set_fontsize(name_size * room / widest)
    if caption:
        lines = [f"ANN: {int(drawn.sum())} n, {int(np.count_nonzero(weights))} c"]
        if genome is not None:
            nodes, links = genome.size()
            lines.append(f"K²: {_plural(nodes, 'node')}, {_plural(links, 'link')}")
        _caption(ax, label, [*lines, *extra], 9.0)
    return figure


def draw_genome(genome: K2Genome, *, label: str | None = None, caption: bool = True, ax=None):
    """Draw a genome: every node matrix as a small picture (black positive,
    red negative, white zero, one scale for the whole genome), root on the
    left, and each link as a straight arrow from the cell it refines to its
    child, black or red by the sign of its weight and as wide as the weight
    is strong. Returns the matplotlib figure."""
    plt = _pyplot()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.patches import Rectangle

    links = [genome.links[i] for i in sorted(genome.links)]
    depth = {ROOT: 0}
    for _ in genome.nodes:
        for link in links:
            if link.parent in depth:
                depth[link.child] = max(depth.get(link.child, 0), depth[link.parent] + 1)
    columns: dict[int, list[int]] = {}
    for node in sorted(genome.nodes):
        columns.setdefault(depth.get(node, 1), []).append(node)
    tallest = max(len(nodes) for nodes in columns.values())
    # Each matrix is a unit square; a column is centred on the page's middle.
    gap_x, gap_y = 0.55, 0.18
    corner: dict[int, tuple[float, float]] = {}
    for level, nodes in columns.items():
        height = len(nodes) + gap_y * (len(nodes) - 1)
        for index, node in enumerate(nodes):
            corner[node] = (level * (1 + gap_x), height / 2 - 1 - index * (1 + gap_y))
    across = len(columns) + gap_x * (len(columns) - 1)
    down = tallest + gap_y * (tallest - 1)

    if ax is None:
        figure = plt.figure(figsize=(1.5 * across + 0.4, 1.5 * down + 0.7), facecolor="white")
        ax = figure.add_axes([0.04, 0.4 / (1.5 * down + 0.7), 0.92, 1 - 0.5 / (1.5 * down + 0.7)])
    else:
        figure = ax.figure
    top = max(float(np.abs(m).max()) for m in genome.nodes.values()) or 1.0
    cmap = LinearSegmentedColormap.from_list("k2", [RED, "#ffffff", BLACK])
    norm = TwoSlopeNorm(vmin=-top, vcenter=0.0, vmax=top)
    side = genome.nodes[ROOT].shape[0]
    for node, (x, y) in corner.items():
        ax.imshow(genome.nodes[node], cmap=cmap, norm=norm, interpolation="nearest",
                  extent=(x, x + 1, y, y + 1), zorder=1)  # fmt: skip
        ax.add_patch(Rectangle((x, y), 1, 1, fill=False, edgecolor=BLACK, linewidth=0.6, zorder=2))
    strongest = max((abs(link.weight) for link in links), default=1.0) or 1.0
    for link in links:
        row, col = divmod(link.cell, side)
        px, py = corner[link.parent]
        cx, cy = corner[link.child]
        cell = (px + col / side, py + 1 - (row + 1) / side)
        ax.add_patch(Rectangle(cell, 1 / side, 1 / side, fill=False, edgecolor=BLACK,
                               linewidth=0.6, zorder=3))  # fmt: skip
        ax.annotate(
            "",
            xy=(cx, cy + 0.5),
            xytext=(cell[0] + 0.5 / side, cell[1] + 0.5 / side),
            arrowprops={
                "arrowstyle": "-|>",
                "color": BLACK if link.weight >= 0 else RED,
                "linewidth": 0.5 + 1.3 * abs(link.weight) / strongest,
                "mutation_scale": 7,
                "shrinkA": 0,
                "shrinkB": 0,
            },
            zorder=4,
        )
    ax.set_xlim(-0.03, across + 0.03)
    ax.set_ylim(-down / 2 - 0.03, down / 2 + 0.03)
    ax.set_aspect("equal")
    ax.axis("off")
    if caption:
        nodes, link_count = genome.size()
        _caption(ax, label, [f"K²: {_plural(nodes, 'node')}, {_plural(link_count, 'link')}"], 9.0)
    return figure


@dataclass
class Drawing:
    """A genome file ready to draw: the genome, its network and where the
    network's neurons are. Made by :func:`load`."""

    name: str
    task: str
    genome: K2Genome
    network: K2Network
    where: NetworkGeometry
    layout: K2Layout

    @property
    def generation(self) -> int | None:
        """The generation in the file's name (``..._g24.xml``), if any."""
        found = re.search(r"_g(\d+)$", self.name)
        return int(found.group(1)) if found else None


def load(
    path: str | Path, task: str, strategy: str = "adaptive", max_depth: int | None = None
) -> Drawing:
    """Read a genome file of a task (``maze``, ``dual`` or ``retina``) and
    decode it as the task's experiment does. ``max_depth`` defaults to the
    task config's; a deeper genome is a ``ValueError``."""
    from .experiments._common import DecodeSettings, load_config
    from .experiments.hardmaze import NET_ACTIVATION_STEPS, robot_points
    from .experiments.retina import INPUT_POINTS, NETWORK_STEPS, OUTPUT_POINTS
    from .files import read_genome

    names = {"maze": "k2_hardmaze", "dual": "k2_dualtask", "retina": "k2_retina"}
    config = load_config(names[task]).genome_config
    settings = DecodeSettings.from_config(config, strategy)
    points = (INPUT_POINTS, OUTPUT_POINTS) if task == "retina" else robot_points()
    layouts = settings.layouts(*points)
    genome = read_genome(path, layouts)
    activation, steps = (
        (bipolar_sigmoid, NETWORK_STEPS)
        if task == "retina"
        else (steepened_sigmoid, NET_ACTIVATION_STEPS)
    )
    max_depth = config.max_depth if max_depth is None else max_depth
    network = decode(
        genome, layouts, strategy=strategy, max_depth=max_depth, activation=activation, steps=steps
    )
    if network is None:
        raise ValueError(
            f"{path}: the genome's depth is {genome.longest_path()}, past max_depth {max_depth}"
        )
    layout = layouts[genome.shape]
    return Drawing(
        Path(path).stem, task, genome, network, geometry(genome, layout, strategy), layout
    )


def _labels(count: int) -> list[str | None]:
    return [None] if count == 1 else [f"({chr(ord('a') + i)})" for i in range(count)]


def draw_panels(drawings: Sequence[Drawing], **options):
    """Several networks side by side, labelled (a), (b), (c); ``options`` are
    :func:`draw_network`'s. Returns the matplotlib figure."""
    plt = _pyplot()
    count = len(drawings)
    figure, axes = plt.subplots(1, count, figsize=(3.0 * count, 3.6), facecolor="white",
                                squeeze=False)  # fmt: skip
    figure.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.17, wspace=0.08)
    for index, (drawing, ax, label) in enumerate(
        zip(drawings, axes[0], _labels(count), strict=True)
    ):
        draw_network(
            drawing.network,
            drawing.where,
            drawing.layout,
            genome=drawing.genome,
            label=label,
            band_names=index == 0,
            name_size=5.0,
            ax=ax,
            **options,
        )
    return figure


def maze_trajectory(network: K2Network, max_steps: int | None = None) -> dict:
    """Run a maze controller through one episode of ``HardMaze-v0`` and
    return what :func:`draw_trajectory` draws: ``path`` (the robot's
    positions), ``walls`` (segments), ``start``, ``goal``, ``waypoints``,
    and the episode's ``fitness`` and ``solved``."""
    import gymnasium as gym

    from .experiments.hardmaze import MAX_STEPS, robot_action

    env = gym.make("HardMaze-v0")
    try:
        observation, _ = env.reset(seed=0)
        world = env.unwrapped.env
        path = [world.robot.location]
        fitness, solved = 0.0, False
        network.reset()
        for _ in range(max_steps or MAX_STEPS):
            observation, reward, solved, _, _ = env.step(
                robot_action(network.activate(observation))
            )
            fitness += float(reward)
            path.append(world.robot.location)
            if solved:
                break
        return {
            "path": np.array(path),
            "walls": [((w.ax, w.ay), (w.bx, w.by)) for w in world.walls],
            "start": path[0],
            "goal": (world.goal.x, world.goal.y),
            "waypoints": [(p.x, p.y) for p in world.pois],
            "fitness": fitness,
            "solved": bool(solved),
        }
    finally:
        env.close()


def draw_trajectory(trajectory: dict, ax=None):
    """The maze as black walls, the robot's path in red, the start as a dot,
    the goal as "G" and the fitness function's waypoints as small green dots.
    Returns the matplotlib figure."""
    plt = _pyplot()
    from matplotlib.collections import LineCollection

    if ax is None:
        figure, ax = plt.subplots(figsize=(2.4, 2.6), facecolor="white")
    else:
        figure = ax.figure
    ax.add_collection(LineCollection(trajectory["walls"], colors=BLACK, linewidths=0.9, zorder=2))
    ax.plot(*trajectory["path"].T, color=RED, linewidth=1.1, zorder=3, solid_capstyle="round")
    if trajectory["waypoints"]:
        ax.scatter(*np.array(trajectory["waypoints"]).T, s=5, color="#1a9a1a", zorder=4)
    ax.scatter(*trajectory["start"], s=14, color=BLACK, zorder=5)
    gx, gy = trajectory["goal"]
    ax.scatter(gx, gy, s=5, color=BLACK, zorder=5)
    ax.text(gx + 6, gy + 4, "G", fontsize=8, fontfamily="DejaVu Sans", ha="left", va="center")
    points = np.concatenate([np.array(trajectory["walls"]).reshape(-1, 2), trajectory["path"]])
    low, high = points.min(axis=0), points.max(axis=0)
    ax.set_xlim(low[0] - 4, high[0] + 4)
    ax.set_ylim(high[1] + 4, low[1] - 4)  # the maze's y runs downward
    ax.set_aspect("equal")
    ax.axis("off")
    return figure


def draw_composite(drawings: Sequence[Drawing], **options):
    """One column per maze genome, in the manner of the paper's Figure 13:
    the genome, its network, the robot's path through the maze (one episode
    in ``HardMaze-v0``), and a caption with the generation (when the file's
    name gives one), the network's and the genome's size and the fitness of
    the episode drawn. ``options`` are :func:`draw_network`'s."""
    plt = _pyplot()
    if any(drawing.task != "maze" for drawing in drawings):
        raise ValueError("the composite draws the maze trajectory: --task maze")
    count = len(drawings)
    figure = plt.figure(figsize=(2.7 * count, 7.4), facecolor="white")
    grid = figure.add_gridspec(3, count, height_ratios=[0.75, 1.3, 1.0], left=0.03, right=0.97,
                               top=0.985, bottom=0.13, wspace=0.12, hspace=0.06)  # fmt: skip
    for column, (drawing, label) in enumerate(zip(drawings, _labels(count), strict=True)):
        draw_genome(drawing.genome, caption=False, ax=figure.add_subplot(grid[0, column]))
        draw_network(
            drawing.network,
            drawing.where,
            drawing.layout,
            caption=False,
            band_names=column == 0,
            name_size=5.0,
            ax=figure.add_subplot(grid[1, column]),
            **options,
        )
        trajectory = maze_trajectory(drawing.network)
        ax = figure.add_subplot(grid[2, column])
        draw_trajectory(trajectory, ax=ax)
        nodes, links = drawing.genome.size()
        lines = [] if drawing.generation is None else [f"Generation {drawing.generation}"]
        lines += [
            f"ANN: {drawing.network.neurons} n, {drawing.network.connections} c",
            f"K²: {_plural(nodes, 'node')}, {_plural(links, 'link')}",
            f"fitness = {trajectory['fitness']:.2f}",
        ]
        _caption(ax, label, lines, 9.0)
    return figure


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="k2-draw",
        description="Draw the networks genome files decode to, or the genomes themselves. "
        "Several files make panels (a), (b), (c).",
    )
    flag = parser.add_argument
    flag("genomes", nargs="+", metavar="GENOME",
         help="k2-genome XML files (Python or C# champions).")  # fmt: skip
    flag("--task", choices=TASKS, required=True)
    flag("-o", "--output", required=True, help="Image file: .pdf, .svg or .png.")
    flag("--genome", dest="genome_view", action="store_true",
         help="Draw the genome's matrices and links instead of the network.")  # fmt: skip
    flag("--composite", action="store_true",
         help="Maze only: per file, the genome, the network and the robot's path.")  # fmt: skip
    flag("--pruned", action="store_true",
         help="Draw only the neurons and connections that can affect an output.")  # fmt: skip
    flag("--decode", choices=("adaptive", "grid"), default="adaptive")
    flag("--blocks", action="store_true",
         help="Outline the grid region each neuron stands for (2D tasks).")  # fmt: skip
    flag("--max-edges", type=int, default=None,
         help="Draw at most this many connections, the strongest (default: all).")  # fmt: skip
    flag("--min-strength", type=float, default=0.0,
         help="Leave out connections weaker than this fraction of the strongest.")  # fmt: skip
    flag("--max-depth", type=int, default=None,
         help="Decode genomes up to this depth (default: the task config's).")  # fmt: skip
    flag("--dpi", type=int, default=300)
    args = parser.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    plt = _pyplot()
    try:
        drawings = [load(path, args.task, args.decode, args.max_depth) for path in args.genomes]
    except ValueError as error:
        parser.error(str(error))
    options = {
        "pruned": args.pruned,
        "blocks": args.blocks,
        "max_edges": args.max_edges,
        "min_strength": args.min_strength,
    }
    if args.composite:
        if args.task != "maze":
            parser.error("--composite needs --task maze")
        figure = draw_composite(drawings, **options)
    elif args.genome_view:
        if len(drawings) == 1:
            figure = draw_genome(drawings[0].genome)
        else:
            figure, axes = plt.subplots(1, len(drawings), facecolor="white",
                                        figsize=(3.2 * len(drawings), 2.6))  # fmt: skip
            for drawing, ax, label in zip(drawings, axes, _labels(len(drawings)), strict=True):
                draw_genome(drawing.genome, label=label, ax=ax)
            figure.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.16, wspace=0.1)
    elif len(drawings) == 1:
        only = drawings[0]
        figure = draw_network(only.network, only.where, only.layout, genome=only.genome, **options)
    else:
        figure = draw_panels(drawings, **options)
    figure.savefig(args.output, dpi=args.dpi, facecolor="white")
    plt.close(figure)
    print(f"wrote {args.output}")
    return 0
