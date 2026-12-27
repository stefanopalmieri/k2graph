"""The figures render, on the Agg backend; skipped without matplotlib."""

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from helpers import task_layouts  # noqa: E402

from k2graph.decode import (  # noqa: E402
    bipolar_sigmoid,
    compose_grid,
    compose_leaves,
    decode,
    steepened_sigmoid,
)
from k2graph.files import read_genome, write_genome  # noqa: E402
from k2graph.visualize import draw_genome, draw_network, geometry, main  # noqa: E402

CHAMPIONS = {
    "maze": "maze_champion.xml",
    "dual": "dual_champion.xml",
    "retina": "retina_champion_g44.xml",
}
PNG = b"\x89PNG\r\n\x1a\n"


def is_image(path) -> bool:
    return path.read_bytes()[:8] == PNG and path.stat().st_size > 10_000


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


@pytest.mark.parametrize("task", CHAMPIONS)
def test_command_line_draws_each_figure(data, task, tmp_path, capsys):
    source = str(data / CHAMPIONS[task])
    for name, options in (
        ("network", []),
        ("pruned", ["--pruned", "--blocks"]),
        ("grid", ["--decode", "grid", "--max-edges", "60"]),
        ("genome", ["--genome"]),
    ):
        out = tmp_path / f"{task}_{name}.png"
        assert main([source, "--task", task, *options, "-o", str(out), "--dpi", "80"]) == 0
        assert is_image(out)
    assert capsys.readouterr().out.count("wrote ") == 4


def test_command_line_draws_a_python_champion(data, tmp_path):
    layouts = task_layouts("maze")
    genome = read_genome(data / "maze_champion.xml", layouts)
    write_genome(genome, tmp_path / "python.xml", layouts)
    out = tmp_path / "python.png"
    assert main([str(tmp_path / "python.xml"), "--task", "maze", "-o", str(out)]) == 0
    assert is_image(out)


def test_a_file_of_another_task_or_too_deep_is_refused(data, tmp_path):
    out = str(tmp_path / "x.png")
    with pytest.raises(ValueError):
        main([str(data / "maze_champion.xml"), "--task", "retina", "-o", out])
    with pytest.raises(SystemExit):
        main([str(data / "maze_champion.xml"), "--task", "maze", "--max-depth", "0", "-o", out])


def test_figures_from_the_functions(data, tmp_path):
    import matplotlib.pyplot as plt

    layouts = task_layouts("retina")
    genome = read_genome(data / "retina_champion_g119.xml", layouts)
    network = decode(genome, layouts, activation=bipolar_sigmoid, steps=4)
    figure = draw_network(
        network, geometry(genome, layouts[0]), layouts[0], pruned=True, title="retina"
    )
    figure.savefig(tmp_path / "network.png", dpi=80)
    draw_genome(genome).savefig(tmp_path / "genome.svg")
    assert is_image(tmp_path / "network.png")
    assert (tmp_path / "genome.svg").read_text().lstrip().startswith("<?xml")

    # Into axes of the caller's, a few connections: arrowheads are drawn.
    layouts = task_layouts("maze")
    genome = read_genome(data / "maze_champion.xml", layouts)
    network = decode(genome, layouts, activation=steepened_sigmoid, steps=2)
    figure, ax = plt.subplots()
    layout = layouts[genome.shape]
    assert draw_network(network, geometry(genome, layout), layout, max_edges=20, ax=ax) is figure
    plt.close("all")
