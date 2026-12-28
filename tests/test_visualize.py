"""The figures render, on the Agg backend; skipped without matplotlib."""

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from helpers import task_layouts  # noqa: E402

from k2graph.decode import compose_grid, compose_leaves, decode  # noqa: E402
from k2graph.files import read_genome, write_genome  # noqa: E402
from k2graph.visualize import (  # noqa: E402
    RED,
    draw_genome,
    draw_network,
    draw_panels,
    geometry,
    load,
    main,
    maze_trajectory,
)

CHAMPIONS = {
    "maze": "maze_champion.xml",
    "dual": "dual_champion.xml",
    "retina": "retina_champion_g44.xml",
}
PNG = b"\x89PNG\r\n\x1a\n"


def is_image(path) -> bool:
    return path.read_bytes()[:8] == PNG and path.stat().st_size > 1_500


def texts(figure) -> list[str]:
    return [t.get_text() for ax in figure.axes for t in ax.texts]


def lines(ax):
    """The attachments and the connections, as drawn."""
    attachments, connections = ax.collections[0], ax.collections[1]
    return attachments, connections


@pytest.mark.parametrize("task", CHAMPIONS)
@pytest.mark.parametrize("strategy", ["adaptive", "grid"])
def test_geometry_places_every_neuron_of_the_decoded_network(data, task, strategy):
    layouts = task_layouts(task)
    genome = read_genome(data / CHAMPIONS[task], layouts)
    layout = layouts[genome.shape]
    network = decode(genome, layouts, strategy=strategy)
    where = geometry(genome, layout, strategy)
    assert where.centers.shape == (network.neurons, layout.dims)
    assert list(network.output_neurons) == where.outputs
    assert np.all(where.low < where.centers) and np.all(where.centers < where.high)
    assert where.low.min() < -1.0 <= where.centers.min() and where.high.max() > 1.0
    # The regions tile the grid: their volumes add up to the whole of it.
    whole = np.prod(where.high.max(axis=0) - where.low.min(axis=0))
    assert np.prod(where.high - where.low, axis=1).sum() == pytest.approx(whole)
    # The sensors' neurons are the ones the decoded network injects through.
    pattern = compose_leaves(genome).pattern if strategy == "adaptive" else compose_grid(genome)
    assert np.array_equal(network.input_weights, pattern[where.inputs])


def test_the_network_figure_is_the_network_and_a_caption(data):
    drawing = load(data / "maze_champion.xml", "maze")
    network = drawing.network
    figure = draw_network(network, drawing.where, drawing.layout, genome=drawing.genome)
    (ax,) = figure.axes
    assert not ax.axison and ax.get_legend() is None
    assert texts(figure) == [
        "Outputs",
        "Rangefinders",
        "Radar",
        "ANN: 46 n, 2116 c\nK²: 2 nodes, 1 link",
    ]

    attachments, connections = lines(ax)
    assert len(attachments.get_segments()) == 9 + 3  # every sensor and output
    assert set(attachments.get_linewidths()) == {0.5}
    # Every connection but the self-connections, straight, black or red by sign.
    loops = int(np.count_nonzero(np.diag(network.weights)))
    segments = connections.get_segments()
    assert len(segments) == network.connections - loops
    assert all(len(segment) == 2 for segment in segments)
    red = matplotlib.colors.to_rgba(RED)
    colours = [tuple(c) for c in connections.get_edgecolors()]
    off_diagonal = network.weights[~np.eye(network.neurons, dtype=bool)]
    assert sum(c == red for c in colours) == int((off_diagonal < 0).sum())
    assert set(colours) == {red, (0.0, 0.0, 0.0, 1.0)}
    # Width in proportion to strength; the strongest is thinned in a dense network.
    widths = np.asarray(connections.get_linewidths())
    assert widths.max() == pytest.approx(2.0 * np.sqrt(250 / len(segments)))
    strengths = np.sort(np.abs(off_diagonal[off_diagonal != 0.0]))
    assert np.allclose(np.sort(widths) / widths.max(), strengths / strengths.max())


def test_fewer_connections_on_request(data):
    drawing = load(data / "maze_champion.xml", "maze")
    arguments = (drawing.network, drawing.where, drawing.layout)
    strongest = draw_network(*arguments, max_edges=40)
    assert len(lines(strongest.axes[0])[1].get_segments()) == 40
    assert max(lines(strongest.axes[0])[1].get_linewidths()) == pytest.approx(2.0)
    cut = draw_network(*arguments, min_strength=0.25, width=1.0)
    widths = np.asarray(lines(cut.axes[0])[1].get_linewidths())
    assert 0 < len(widths) < 2000 and widths.min() >= 0.25 and widths.max() == 1.0
    # The caption still counts the network, not the lines.
    assert "ANN: 46 n, 2116 c" in texts(cut)


def test_the_retina_is_drawn_flat_with_no_neuron_hidden(data):
    drawing = load(data / "retina_champion_g44.xml", "retina")
    figure = draw_network(drawing.network, drawing.where, drawing.layout)
    (ax,) = figure.axes
    assert ax.name == "rectilinear"
    neurons = ax.collections[2].get_offsets()
    assert len(neurons) == drawing.network.neurons == 46
    assert len({(round(x, 6), round(y, 6)) for x, y in neurons}) == 46
    # Inputs along the bottom, outputs at the top, the two retinas apart.
    terminals = np.asarray(ax.collections[-1].get_offsets())
    sensors, outputs = terminals[:9], terminals[9:]
    assert sensors[:, 1].max() < neurons[:, 1].min()
    assert neurons[:, 1].max() < outputs[:, 1].min()
    assert sensors[:4, 0].max() < sensors[4:8, 0].min()
    assert texts(figure) == ["ANN: 46 n, 382 c"]  # no bands on the retina


@pytest.mark.parametrize("generation", [0, 44, 119])
@pytest.mark.parametrize("strategy", ["adaptive", "grid"])
def test_no_two_retina_markers_share_a_position(data, generation, strategy):
    drawing = load(data / f"retina_champion_g{generation}.xml", "retina", strategy)
    figure = draw_network(drawing.network, drawing.where, drawing.layout)
    (ax,) = figure.axes
    neurons = np.asarray(ax.collections[2].get_offsets())
    terminals = np.asarray(ax.collections[-1].get_offsets())
    assert len(neurons) == drawing.network.neurons and len(terminals) == 9 + 2
    markers = np.concatenate([neurons, terminals])
    apart = np.linalg.norm(markers[:, None] - markers[None], axis=2)
    assert apart[~np.eye(len(markers), dtype=bool)].min() > 0.015


def test_band_names_stand_left_of_everything_drawn(data):
    for task, file in (("maze", "maze_champion.xml"), ("dual", "dual_champion.xml")):
        drawing = load(data / file, task)
        figure = draw_network(drawing.network, drawing.where, drawing.layout)
        (ax,) = figure.axes
        figure.canvas.draw()
        names = [t for t in ax.texts if t.get_text() in ("Outputs", "Rangefinders", "Radar")]
        assert len(names) == 3
        right = max(t.get_window_extent().x1 for t in names)
        left = min(t.get_window_extent().x0 for t in names)
        marks = np.concatenate([np.asarray(c.get_offsets()) for c in ax.collections[2:]])
        ends = np.concatenate([np.concatenate(c.get_segments()) for c in ax.collections[:2]])
        drawn = ax.transData.transform(np.concatenate([marks, ends]))[:, 0].min()
        assert right < drawn - 3  # pixels
        assert left > ax.transData.transform((ax.get_xlim()[0], 0))[0]


def test_the_pruned_figure_draws_only_what_can_affect_an_output(data):
    drawing = load(data / "retina_champion_g44.xml", "retina")
    figure = draw_network(drawing.network, drawing.where, drawing.layout, pruned=True)
    (ax,) = figure.axes
    assert len(ax.collections[2].get_offsets()) == 24
    assert texts(figure) == ["ANN: 24 n, 314 c"]
    # A sensor on a pruned neuron keeps its lines to the neurons it feeds.
    assert len(lines(ax)[1].get_segments()) > 314 - 24


@pytest.mark.parametrize("task", CHAMPIONS)
def test_command_line_draws_each_figure(data, task, tmp_path, capsys):
    source = str(data / CHAMPIONS[task])
    for name, options in (
        ("network", []),
        ("pruned", ["--pruned", "--blocks"]),
        ("grid", ["--decode", "grid", "--max-edges", "60", "--min-strength", "0.05"]),
        ("genome", ["--genome"]),
    ):
        out = tmp_path / f"{task}_{name}.png"
        assert main([source, "--task", task, *options, "-o", str(out), "--dpi", "80"]) == 0
        assert is_image(out)
    assert capsys.readouterr().out.count("wrote ") == 4


def test_command_line_writes_vector_files(data, tmp_path):
    source = str(data / "retina_champion_g119.xml")
    assert main([source, "--task", "retina", "-o", str(tmp_path / "n.pdf")]) == 0
    assert main([source, "--task", "retina", "--genome", "-o", str(tmp_path / "g.svg")]) == 0
    assert (tmp_path / "n.pdf").read_bytes().startswith(b"%PDF")
    assert (tmp_path / "g.svg").read_text().lstrip().startswith("<?xml")


def test_several_files_make_lettered_panels(data, tmp_path):
    files = [str(data / f"retina_champion_g{g}.xml") for g in (0, 44, 119)]
    out = tmp_path / "panels.png"
    assert main([*files, "--task", "retina", "-o", str(out), "--dpi", "80"]) == 0
    assert is_image(out)
    assert main([*files, "--task", "retina", "--genome", "-o", str(out), "--dpi", "80"]) == 0
    assert is_image(out)

    drawings = [load(path, "retina") for path in files]
    assert [d.generation for d in drawings] == [0, 44, 119]
    figure = draw_panels(drawings, pruned=True)
    assert len(figure.axes) == 3
    assert [t for t in texts(figure) if t.startswith("(")] == ["(a)", "(b)", "(c)"]


def test_command_line_draws_a_python_champion(data, tmp_path):
    layouts = task_layouts("maze")
    genome = read_genome(data / "maze_champion.xml", layouts)
    write_genome(genome, tmp_path / "python_g7.xml", layouts)
    out = tmp_path / "python.png"
    assert main([str(tmp_path / "python_g7.xml"), "--task", "maze", "-o", str(out)]) == 0
    assert is_image(out)


def test_the_maze_composite_stacks_genome_network_and_path(data, tmp_path, monkeypatch):
    layouts = task_layouts("maze")
    genome = read_genome(data / "maze_champion.xml", layouts)
    write_genome(genome, tmp_path / "champ_g21.xml", layouts)
    drawing = load(tmp_path / "champ_g21.xml", "maze")

    trajectory = maze_trajectory(drawing.network, max_steps=60)
    assert trajectory["path"].shape == (61, 2) and len(trajectory["walls"]) == 11
    assert tuple(trajectory["path"][0]) == trajectory["start"] == (205.0, 387.0)
    assert np.abs(np.diff(trajectory["path"], axis=0)).max() > 0.5  # the robot moves
    assert trajectory["fitness"] > 0.0 and not trajectory["solved"]

    import k2graph.visualize as visualize

    monkeypatch.setattr(visualize, "maze_trajectory", lambda network: trajectory)
    out = tmp_path / "composite.png"
    files = [str(tmp_path / "champ_g21.xml"), str(data / "maze_champion.xml")]
    assert main([*files, "--task", "maze", "--composite", "-o", str(out), "--dpi", "80"]) == 0
    assert is_image(out)
    figure = visualize.draw_composite([drawing])
    assert len(figure.axes) == 3
    caption = texts(figure)[-1].split("\n")
    assert caption[:3] == ["Generation 21", "ANN: 46 n, 2116 c", "K²: 2 nodes, 1 link"]
    assert caption[3] == f"fitness = {trajectory['fitness']:.2f}"
    with pytest.raises(SystemExit):
        main([str(data / "dual_champion.xml"), "--task", "dual", "--composite", "-o", str(out)])


def test_a_file_of_another_task_or_too_deep_is_refused(data, tmp_path):
    out = str(tmp_path / "x.png")
    with pytest.raises(SystemExit):
        main([str(data / "maze_champion.xml"), "--task", "retina", "-o", out])
    with pytest.raises(SystemExit):
        main([str(data / "maze_champion.xml"), "--task", "maze", "--max-depth", "0", "-o", out])
    with pytest.raises(ValueError):
        load(data / "maze_champion.xml", "maze", max_depth=0)


def test_the_genome_figure(data):
    drawing = load(data / "maze_champion.xml", "maze")
    figure = draw_genome(drawing.genome, label="(b)")
    (ax,) = figure.axes
    assert not ax.axison and len(ax.images) == 2
    assert texts(figure) == ["", "(b)", "K²: 2 nodes, 1 link"]  # first, the arrow's annotation


@pytest.fixture(autouse=True)
def close_figures():
    yield
    import matplotlib.pyplot as plt

    plt.close("all")
