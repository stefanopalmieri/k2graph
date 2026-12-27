"""The neuron grid and the attachment of sensors and outputs."""

import numpy as np
import pytest

from k2graph.experiments.hardmaze import robot_points
from k2graph.experiments.retina import INPUT_POINTS, OUTPUT_POINTS
from k2graph.layout import K2Layout, fit_points


def test_fit_points_keeps_x_and_spans_y():
    inputs, outputs = robot_points()
    assert [x for x, _ in inputs[:5]] == [-1.0, -0.5, 0.0, 0.5, 1.0]
    assert [x for x, _ in inputs[5:]] == [-1.0, -0.333333, 0.333333, 1.0]
    # Rangefinders at y = -1 land on -0.818, the pie slices at -1.2 on -1.
    assert {round(y, 4) for _, y in inputs[:5]} == {-0.8182}
    assert {y for _, y in inputs[5:]} == {-1.0}
    assert outputs == [(-1.0, 1.0), (0.0, 1.0), (1.0, 1.0)]


def test_fit_points_refuses_x_outside_the_grid():
    with pytest.raises(ValueError):
        fit_points([(1.5, 0.0)], [(0.0, 1.0)])


@pytest.mark.parametrize(
    "levels, founder_grid, depth1_grid",
    [
        (("xxxy", "xyxy"), (8, 2), (32, 8)),
        (("xyxy", "xyxy"), (4, 4), (16, 16)),
        (("xyyy", "xyxy"), (2, 8), (8, 32)),
    ],
)
def test_2d_grid_sides(levels, founder_grid, depth1_grid):
    layout = K2Layout(levels, *robot_points())
    assert layout.axis_size == 16 and layout.dims == 2
    assert layout.sides(16) == founder_grid
    assert layout.sides(256) == depth1_grid


def test_3d_grid_sides():
    layout = K2Layout(("xyzz", "xyzx"), INPUT_POINTS, OUTPUT_POINTS)
    assert layout.dims == 3 and layout.axes == "xyzzxyzx"
    assert layout.sides(16) == (2, 2, 4)
    assert layout.sides(256) == (8, 4, 8)  # every later level splits 4 x 2 x 2


def test_the_last_level_repeats():
    layout = K2Layout(("xyyy", "xyxy"), *robot_points())
    assert layout.sides(16**3) == (32, 128)


def test_levels_are_validated():
    points = robot_points()
    with pytest.raises(ValueError):
        K2Layout(("xxxx", "xyxy"), *points)  # y would have one grid point
    with pytest.raises(ValueError):
        K2Layout(("xyzz", "xyzx"), *points)  # z on a 2D task
    with pytest.raises(ValueError):
        K2Layout(("xyxy", "xy"), *points)


def test_positions_cover_the_grid_and_mirror_in_x():
    layout = K2Layout(("xyyy", "xyxy"), *robot_points())
    positions = np.array(layout.positions(256))
    assert len({tuple(p) for p in positions}) == 256
    assert positions.min() == -1.0 and positions.max() == 1.0
    # The top index bit is the first x halving, and the Gray code reflects
    # everything below it: neuron i + 128 is neuron i mirrored about x = 0.
    assert np.allclose(positions[:128] * [-1, 1], positions[128:])


def test_tall_founder_separates_the_sensor_rows():
    inputs, outputs = robot_points()
    tall = K2Layout(("xyyy", "xyxy"), inputs, outputs)
    rangefinders, slices = tall.nearest(tall.inputs, 16)[:5], tall.nearest(tall.inputs, 16)[5:]
    assert not set(rangefinders) & set(slices)
    square = K2Layout(("xyxy", "xyxy"), inputs, outputs)
    near = square.nearest(square.inputs, 16)
    assert set(near[:5]) & set(near[5:])


def test_attachment_stays_inside_the_founder_block():
    for levels, points in (
        (("xyyy", "xyxy"), robot_points()),
        (("xyzz", "xyzx"), (INPUT_POINTS, OUTPUT_POINTS)),
    ):
        layout = K2Layout(levels, *points)
        for group in (layout.inputs, layout.outputs):
            shallow = layout.attach(group, 0)
            assert shallow == layout.nearest(group, 16)
            assert [n // 16 for n in layout.attach(group, 1)] == shallow
            assert [n // 256 for n in layout.attach(group, 2)] == shallow
    with pytest.raises(ValueError):
        layout.attach([(0.0, 0.0, 0.0)], 0)


def test_attachment_tells_apart_sensors_that_share_a_founder_neuron():
    layout = K2Layout(("xyxy", "xyxy"), *robot_points())
    assert len(set(layout.attach(layout.inputs, 1))) > len(set(layout.attach(layout.inputs, 0)))
