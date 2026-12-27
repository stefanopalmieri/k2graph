"""Figures of a decoded network and of a genome.

Needs matplotlib (``pip install k2graph[viz]``); the rest of the package does
not, and this module imports it only when a figure is drawn.

:func:`draw_network` puts each neuron at its layout position: a plane for the
maze and the dual task, three-dimensional axes for the retina. Sensors and
outputs are marked at the task's own coordinates and tied to the neuron they
attach to. A connection is coloured by sign and weighted by magnitude, bends
clockwise from its source to its target (so the two directions between a pair
of neurons separate), and a self-connection is a ring around its neuron.
:func:`draw_genome` shows the genome itself: the node matrices as heat maps,
each link running from the cell it refines to its child.

``k2-draw`` is the command-line form::

    k2-draw CHAMPION.xml --task maze -o network.png
    k2-draw CHAMPION.xml --task retina --pruned -o effective.png
    k2-draw CHAMPION.xml --task maze --genome -o genome.png
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass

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

__all__ = ["NetworkGeometry", "draw_genome", "draw_network", "geometry", "main"]

POSITIVE = "#c2452d"  # warm: excitatory
NEGATIVE = "#2b6cb0"  # cool: inhibitory
NEUTRAL = "#efefef"
INK = "#191919"
INK_2 = "#666666"
FAINT = "#c9c9c9"
SENSOR = "#1b7f79"
OUTPUT = "#8a5a00"

TASKS = ("maze", "dual", "retina")
SENSOR_LABELS = {
    "robot": [f"range {i}" for i in range(1, 6)] + [f"slice {i}" for i in range(1, 5)],
    "retina": [f"L{i}" for i in range(1, 5)] + [f"R{i}" for i in range(1, 5)] + ["bias"],
}
OUTPUT_LABELS = {"robot": ["left", "forward", "right"], "retina": ["left", "right"]}


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:  # pragma: no cover - exercised without matplotlib
        raise ImportError("k2graph.visualize needs matplotlib: install k2graph[viz]") from error
    return plt


def _diverging():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("k2", [NEGATIVE, NEUTRAL, POSITIVE])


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


def _arc(a: np.ndarray, b: np.ndarray, bend: float, samples: int = 16) -> np.ndarray:
    """A quadratic curve from a to b bowed to the right of its direction."""
    t = np.linspace(0.0, 1.0, samples)[:, None]
    delta = b - a
    if a.size == 2:
        normal = np.array([delta[1], -delta[0]])
    else:
        normal = np.cross(delta, [0.0, 0.0, 1.0])
        if not normal.any():
            normal = np.cross(delta, [1.0, 0.0, 0.0])
        normal *= np.linalg.norm(delta) / np.linalg.norm(normal)
    control = (a + b) / 2.0 + bend * normal
    return (1 - t) ** 2 * a + 2 * (1 - t) * t * control + t**2 * b


def draw_network(
    network: K2Network,
    where: NetworkGeometry,
    layout: K2Layout,
    *,
    pruned: bool = False,
    blocks: bool = False,
    max_edges: int = 150,
    sensor_labels: Sequence[str] | None = None,
    output_labels: Sequence[str] | None = None,
    title: str | None = None,
    ax=None,
):
    """Draw a network on its layout; returns the matplotlib figure.

    Args:
        network: The decoded network.
        where: Its neurons' positions, from :func:`geometry`.
        layout: The layout it was decoded on (for the sensor and output points).
        pruned: Draw only the connections of the pruned network
            (:func:`k2graph.prune.prune`); the neurons it drops are left as
            faint dots.
        blocks: Outline the region of the grid each neuron stands for, which
            shows the adaptive network's leaf blocks at their true extents
            (2D layouts only).
        max_edges: Draw at most this many connections, the strongest; the
            caption says so when some are left out.
        sensor_labels, output_labels: Names, in the task's order.
        title: A title line above the caption of counts.
        ax: Axes to draw into (3D axes for a 3D layout); a new figure if None.
    """
    plt = _pyplot()
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    three = layout.dims == 3
    result = prune(network)
    shown = result.network if pruned else network
    weights = shown.weights
    live = result.kept if pruned else np.ones(network.neurons, dtype=bool)

    if ax is None:
        figure = plt.figure(figsize=(8.6, 7.6) if three else (8.6, 7.4), facecolor="white")
        ax = figure.add_subplot(projection="3d" if three else None)
    else:
        figure = ax.figure
    # In three dimensions the layout's y (sensors at -1, outputs at +1) is
    # drawn upward and z into the page.
    turn = [0, 2, 1] if three else [0, 1]
    centers = where.centers[:, turn]
    scale = float(np.abs(weights).max()) or 1.0

    # -- connections, weakest first so the strongest are drawn on top
    sources, targets = np.nonzero(weights)
    loops = sources == targets
    order = np.argsort(np.abs(weights[sources, targets]))
    order = order[~loops[order]]
    total = int(order.size)
    order = order[-max_edges:]
    segments, colours, widths = [], [], []
    for u, v in zip(sources[order], targets[order], strict=True):
        w = weights[u, v]
        strength = abs(w) / scale
        segments.append(_arc(centers[u], centers[v], 0.12))
        colours.append((*_rgb(POSITIVE if w > 0 else NEGATIVE), 0.10 + 0.80 * strength**1.5))
        widths.append(0.3 + 2.4 * strength)
    if segments:
        collection = (Line3DCollection if three else LineCollection)(
            segments, colors=colours, linewidths=widths, capstyle="round", zorder=2
        )
        (ax.add_collection3d if three else ax.add_collection)(collection)
        if len(segments) <= 80:
            for segment, colour in zip(segments, colours, strict=True):
                _arrow(ax, segment, colour, three)

    # -- neurons
    span = (where.high - where.low).min(axis=1)
    size = np.clip(900.0 * span**2, 14.0, 90.0) if not three else np.full(len(centers), 34.0)
    ax.scatter(
        *centers[live].T,
        s=size[live],
        c=INK,
        edgecolors="white",
        linewidths=0.6,
        zorder=4,
        depthshade=False,
    ) if three else ax.scatter(
        *centers[live].T, s=size[live], c=INK, edgecolors="white", linewidths=0.6, zorder=4
    )
    if (~live).any():
        ax.scatter(*centers[~live].T, s=10.0, c=FAINT, zorder=3, linewidths=0)

    # -- self-connections: a ring around the neuron
    for u in np.flatnonzero(np.diag(weights)):
        w = weights[u, u]
        strength = abs(w) / scale
        ax.scatter(
            *centers[u][:, None],
            s=float(size[u]) * 3.4,
            facecolors="none",
            edgecolors=[(*_rgb(POSITIVE if w > 0 else NEGATIVE), 0.35 + 0.65 * strength)],
            linewidths=0.6 + 1.6 * strength,
            zorder=3,
        )

    if blocks and not three:
        for low, high in zip(where.low, where.high, strict=True):
            ax.add_patch(
                Rectangle(low, *(high - low), fill=False, edgecolor=FAINT, linewidth=0.6, zorder=1)
            )

    # -- sensors and outputs at the task's coordinates
    kind = "retina" if three else "robot"
    sensor_labels = sensor_labels or SENSOR_LABELS[kind]
    output_labels = output_labels or OUTPUT_LABELS[kind]
    inputs, outputs = np.array(layout.inputs)[:, turn], np.array(layout.outputs)[:, turn]
    _terminals(ax, inputs, where.inputs, centers, sensor_labels, SENSOR, "v", -1, three)
    _terminals(ax, outputs, where.outputs, centers, output_labels, OUTPUT, "s", 1, three)

    # -- frame, legend, caption
    if three:
        ax.set_xlabel("x", color=INK_2)
        ax.set_ylabel("z", color=INK_2)
        ax.set_zlabel("y", color=INK_2)
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.3, 1.3)
        ax.set_zlim(-1.3, 1.3)
        ax.set_xticks([-1, 0, 1])
        ax.set_yticks([-1, 0, 1])
        ax.set_zticks([-1, 0, 1])
        ax.tick_params(colors=INK_2, labelsize=8)
        ax.view_init(elev=14, azim=-66)
        for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
            pane.set_pane_color((1.0, 1.0, 1.0, 0.0))
            pane._axinfo["grid"]["color"] = "#ececec"
        ax.set_box_aspect((1.0, 1.0, 1.0), zoom=1.18)
    else:
        ax.set_xlim(-1.28, 1.28)
        ax.set_ylim(-1.42, 1.34)
        ax.set_aspect("equal")
        ax.set_xticks([-1, 0, 1])
        ax.set_yticks([-1, 0, 1])
        ax.tick_params(colors=INK_2, labelsize=8, length=3)
        ax.set_xlabel("x", color=INK_2)
        ax.set_ylabel("y", color=INK_2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(FAINT)

    handles = [
        Line2D([], [], color=POSITIVE, linewidth=2.2, label="positive weight"),
        Line2D([], [], color=NEGATIVE, linewidth=2.2, label="negative weight"),
        Line2D([], [], color=INK_2, linewidth=0.5,
               label=f"width, opacity: |weight| (max {scale:.3g})"),
        Line2D([], [], marker="o", color="none", markerfacecolor="none", markeredgecolor=INK_2,
               markersize=9, label="self-connection"),
        Line2D([], [], marker="o", color="none", markerfacecolor=INK, label="neuron"),
        Line2D([], [], marker="v", color="none", markeredgecolor=SENSOR, markerfacecolor="white",
               markeredgewidth=1.4, label="sensor"),
        Line2D([], [], marker="s", color="none", markeredgecolor=OUTPUT, markerfacecolor="white",
               markeredgewidth=1.4, label="output"),
    ]  # fmt: skip
    if (~live).any():
        handles.append(
            Line2D([], [], marker="o", color="none", markerfacecolor=FAINT, markersize=4,
                   markeredgecolor="none", label="pruned neuron")
        )  # fmt: skip
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=4 if len(handles) > 6 else 3,
        frameon=False,
        fontsize=8.5,
        labelcolor=INK,
        handlelength=1.6,
        columnspacing=1.6,
    )

    caption = (
        f"{int(live.sum())} neurons, {int(np.count_nonzero(weights))} connections"
        if pruned
        else f"{result.neurons} neurons, {result.connections} connections "
        f"({result.effective_neurons} and {result.effective_connections} between "
        "a sensor and an output)"
    )
    if total > len(segments):
        caption += f"; strongest {len(segments)} of {total} drawn"
    caption += ". Connections bend clockwise from source to target."
    figure.suptitle(title or "", x=0.06, y=0.975, ha="left", fontsize=12, color=INK)
    figure.text(0.06, 0.925, caption, ha="left", va="top", fontsize=8.5, color=INK_2, wrap=True)
    figure.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.14)
    return figure


def _rgb(colour: str) -> tuple[float, float, float]:
    return tuple(int(colour[i : i + 2], 16) / 255.0 for i in (1, 3, 5))


def _arrow(ax, segment: np.ndarray, colour, three: bool) -> None:
    """A small arrowhead two thirds of the way along a connection."""
    if three:
        return
    i = int(len(segment) * 0.62)
    ax.annotate(
        "",
        xy=segment[i + 1],
        xytext=segment[i],
        arrowprops={"arrowstyle": "-|>", "color": colour, "linewidth": 0.0, "mutation_scale": 9},
        zorder=3,
    )


def _terminals(ax, points, attached, centers, labels, colour, marker, side, three) -> None:
    """Sensors or outputs: a hollow marker at the task's point, a dotted tie
    to the neuron it attaches to, and a label set off to the outside."""
    from matplotlib import patheffects

    halo = [patheffects.withStroke(linewidth=2.4, foreground="white")]
    for point, neuron in zip(points, attached, strict=True):
        ax.plot(*np.stack([point, centers[neuron]]).T, color=colour, linewidth=0.9,
                linestyle=(0, (1, 1.6)), zorder=5)  # fmt: skip
    ax.scatter(*points.T, s=70, marker=marker, facecolors="white", edgecolors=colour,
               linewidths=1.5, zorder=6, **({"depthshade": False} if three else {}))  # fmt: skip
    if three:
        for point, label in zip(points, labels, strict=True):
            ax.text(point[0], point[1], point[2] + 0.16 * side, label, color=colour, fontsize=8.5,
                    ha="center", va="bottom" if side > 0 else "top", zorder=20,
                    path_effects=halo)  # fmt: skip
        return
    # One row of labels per row of points, the row nearest the edge first.
    edge = points[:, 1].min() if side < 0 else points[:, 1].max()
    levels = sorted({round(y, 6) for y in points[:, 1]}, key=lambda y: abs(y - edge))
    for (x, y), label in zip(points, labels, strict=True):
        rank = levels.index(round(y, 6))
        ax.annotate(
            label,
            xy=(x, y),
            xytext=(x, edge + side * (0.10 + 0.09 * rank)),
            color=colour,
            fontsize=8,
            ha="center",
            va="top" if side < 0 else "bottom",
            zorder=7,
            path_effects=halo,
        )


def draw_genome(genome: K2Genome, *, title: str | None = None):
    """Draw a genome: every node matrix as a heat map on one colour scale,
    root on the left, and each link from the cell it refines to its child,
    labelled with the link's weight. Returns the matplotlib figure."""
    plt = _pyplot()
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import ConnectionPatch, Rectangle

    depth = {ROOT: 0}
    links = [genome.links[i] for i in sorted(genome.links)]
    for _ in genome.nodes:
        for link in links:
            if link.parent in depth:
                depth[link.child] = max(depth.get(link.child, 0), depth[link.parent] + 1)
    columns: dict[int, list[int]] = {}
    for node in sorted(genome.nodes):
        columns.setdefault(depth.get(node, 1), []).append(node)
    tallest = max(len(nodes) for nodes in columns.values())
    per_row = 1 if tallest <= 3 else int(np.ceil(np.sqrt(tallest)))
    rows = int(np.ceil(tallest / per_row))
    widths = [1 if level == 0 else min(per_row, len(columns[level])) for level in sorted(columns)]

    cell = 2.5
    figure = plt.figure(
        figsize=(cell * sum(widths) + 0.9 * len(widths) + 1.0, max(cell * rows, 3.2) + 1.3),
        facecolor="white",
    )
    outer = figure.add_gridspec(
        1, len(widths) + 1, width_ratios=[*widths, 0.06], left=0.05, right=0.9, top=0.84,
        bottom=0.07, wspace=0.28,
    )  # fmt: skip
    top = max(float(np.abs(m).max()) for m in genome.nodes.values()) or 1.0
    norm = TwoSlopeNorm(vmin=-top, vcenter=0.0, vmax=top)
    cmap = _diverging()
    axes = {}
    image = None
    for column, level in enumerate(sorted(columns)):
        nodes = columns[level]
        across = widths[column]
        down = int(np.ceil(len(nodes) / across))
        inner = outer[0, column].subgridspec(max(down, 1), across, wspace=0.12, hspace=0.3)
        for index, node in enumerate(nodes):
            ax = figure.add_subplot(inner[index // across, index % across])
            image = ax.imshow(genome.nodes[node], cmap=cmap, norm=norm, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color(FAINT)
            ax.set_title("root" if node == ROOT else f"node {node}", fontsize=9, color=INK, pad=4)
            axes[node] = ax
    side = genome.nodes[ROOT].shape[0]
    incoming: dict[int, list[str]] = {}
    for link in links:
        row, col = divmod(link.cell, side)
        parent, child = axes[link.parent], axes[link.child]
        parent.add_patch(
            Rectangle((col - 0.5, row - 0.5), 1, 1, fill=False, edgecolor=INK, linewidth=1.0)
        )
        figure.add_artist(
            ConnectionPatch(
                xyA=(col + 0.5, row), coordsA=parent.transData,
                xyB=(-0.5, side / 2 - 0.5), coordsB=child.transData,
                color=INK_2, linewidth=0.7, arrowstyle="-|>", mutation_scale=8,
                connectionstyle="arc3,rad=-0.08", alpha=0.85,
            )
        )  # fmt: skip
        incoming.setdefault(link.child, []).append(
            f"× {link.weight:.3g} in cell ({row}, {col}) of "
            + ("the root" if link.parent == ROOT else f"node {link.parent}")
        )
    for node, lines in incoming.items():
        axes[node].set_xlabel("\n".join(lines), fontsize=7.5, color=INK_2, labelpad=3)
    bar = figure.colorbar(image, cax=figure.add_subplot(outer[0, -1]))
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, colors=INK_2, length=2)
    bar.set_label("matrix entry", fontsize=8.5, color=INK_2)
    nodes, link_count = genome.size()
    figure.suptitle(title or "", x=0.05, y=0.975, ha="left", fontsize=12, color=INK)
    figure.text(
        0.05, 0.915,
        f"{nodes} node {'matrix' if nodes == 1 else 'matrices'}, {link_count} "
        f"link{'' if link_count == 1 else 's'}. A link multiplies its child into the "
        "outlined cell of its parent.",
        ha="left", va="top", fontsize=8.5, color=INK_2,
    )  # fmt: skip
    return figure


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="k2-draw",
        description="Draw the network a genome file decodes to, or the genome itself.",
    )
    parser.add_argument("genome", help="A k2-genome XML file (a Python or a C# champion).")
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("-o", "--output", required=True, help="Image file (.png, .pdf, .svg).")
    flag = parser.add_argument
    flag("--genome", dest="genome_view", action="store_true",
         help="Draw the genome's matrices and links instead of the network.")  # fmt: skip
    flag("--pruned", action="store_true",
         help="Draw only the neurons and connections that can affect an output.")  # fmt: skip
    flag("--decode", choices=("adaptive", "grid"), default="adaptive")
    flag("--blocks", action="store_true",
         help="Outline the grid region each neuron stands for (2D tasks).")  # fmt: skip
    flag("--max-edges", type=int, default=150,
         help="Draw at most this many connections, the strongest.")  # fmt: skip
    flag("--max-depth", type=int, default=None,
         help="Decode genomes up to this depth (default: the task config's).")  # fmt: skip
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    from pathlib import Path

    from .experiments._common import DecodeSettings, load_config
    from .experiments.hardmaze import robot_points
    from .experiments.retina import INPUT_POINTS, OUTPUT_POINTS
    from .files import read_genome

    config = load_config({"maze": "k2_hardmaze", "dual": "k2_dualtask", "retina": "k2_retina"}[
        args.task
    ]).genome_config  # fmt: skip
    settings = DecodeSettings.from_config(config, args.decode)
    points = (INPUT_POINTS, OUTPUT_POINTS) if args.task == "retina" else robot_points()
    layouts = settings.layouts(*points)
    genome = read_genome(args.genome, layouts)
    name = Path(args.genome).stem

    if args.genome_view:
        figure = draw_genome(genome, title=f"{name}: genome")
    else:
        activation = bipolar_sigmoid if args.task == "retina" else steepened_sigmoid
        max_depth = config.max_depth if args.max_depth is None else args.max_depth
        network = decode(
            genome, layouts, strategy=args.decode, max_depth=max_depth, activation=activation
        )
        if network is None:
            parser.error(
                f"the genome's depth is {genome.longest_path()}, past --max-depth {max_depth}"
            )
        layout = layouts[genome.shape]
        figure = draw_network(
            network,
            geometry(genome, layout, args.decode),
            layout,
            pruned=args.pruned,
            blocks=args.blocks,
            max_edges=args.max_edges,
            title=f"{name}: {args.task} network, {args.decode} decode"
            + (", pruned" if args.pruned else ""),
        )
    figure.savefig(args.output, dpi=args.dpi, facecolor="white")
    print(f"wrote {args.output}")
    return 0
