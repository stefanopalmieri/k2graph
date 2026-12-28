"""CarRacing from pixels: the image, the layout, the signals, episodes and a
tiny run. Skipped without Box2D (``k2graph[carracing]``)."""

import json
import random

import numpy as np
import pytest

pytest.importorskip("Box2D")
pytest.importorskip("pygame")

from k2graph.experiments._common import DecodeSettings, load_config  # noqa: E402
from k2graph.experiments.carracing import (  # noqa: E402
    CHANNEL_LAYERS,
    OUTPUT_POINTS,
    CarRacingSettings,
    Downscaler,
    K2CarRacingEvaluator,
    founder_scale,
    input_points,
    main,
    replay,
    run,
    track_seed,
)
from k2graph.files import read_genome  # noqa: E402
from k2graph.genome import K2Genome  # noqa: E402

SHORT = {"max_steps": 40, "patience": 20}


@pytest.fixture(scope="module")
def config():
    return load_config("k2_carracing")


def make_evaluator(config, **task) -> K2CarRacingEvaluator:
    settings = DecodeSettings.from_config(config.genome_config)
    return K2CarRacingEvaluator(settings, 0, CarRacingSettings(**task))


@pytest.fixture(scope="module")
def evaluator(config):
    evaluator = make_evaluator(config, **SHORT)
    yield evaluator
    evaluator.close()


@pytest.fixture(scope="module")
def frames(evaluator):
    """Real frames: the start of a track under a fixed action."""
    env = evaluator.environment()
    frame, _ = env.reset(seed=3)
    out = [frame]
    for step in range(60):
        frame, *_ = env.step(np.array([0.3 if step > 30 else -0.2, 0.6, 0.0], dtype=np.float32))
        if step % 4 == 0:
            out.append(frame)
    return out


def founder(config, seed: int) -> K2Genome:
    random.seed(seed)
    genome = K2Genome(seed)
    genome.configure_new(config.genome_config)
    return genome


def test_the_frame_is_cropped_averaged_and_scaled(frames):
    scaler = Downscaler(8)
    signals = scaler(frames[-1])
    assert signals.shape == (3 * 8 * 8,)
    assert signals.min() >= 0.0 and signals.max() <= 1.0 and signals.std() > 0.01
    assert np.allclose(scaler(np.full((96, 96, 3), 255, dtype=np.uint8)), 1.0)
    # The indicator bar (the bottom 12 rows) is not seen.
    changed = frames[-1].copy()
    changed[84:] = 255 - changed[84:]
    assert np.array_equal(scaler(changed), signals)
    changed[83] = 255 - changed[83]
    assert not np.array_equal(scaler(changed), signals)
    # Area averaging: a block of the image is the mean of the pixels under it.
    frame = np.zeros((96, 96, 3), dtype=np.uint8)
    frame[:42, 48:, 1] = 200  # green, top right quarter
    image = Downscaler(2).image(frame)
    assert image.shape == (2, 2, 3)
    assert image[0, 1, 1] == pytest.approx(200 / 255) and np.count_nonzero(image) == 1
    assert Downscaler(5)(frames[0]).shape == (75,)
    with pytest.raises(ValueError):
        scaler(frames[0][:84])


def test_each_colour_has_its_layer_and_each_pixel_its_neuron(evaluator):
    (layout,) = evaluator.layouts
    assert layout.sides(layout.neurons(0)) == (2, 4, 2)  # x, y (depth), z
    assert layout.sides(layout.neurons(1)) == (8, 4, 8)
    points = np.array(layout.inputs).reshape(3, 8, 8, 3)  # channel, row, column
    assert np.allclose(points[..., 1], np.array(CHANNEL_LAYERS)[:, None, None])
    assert np.all(np.diff(points[..., 0], axis=2) > 0)  # x grows with the column
    assert np.all(np.diff(points[..., 2], axis=1) < 0)  # the top row is z = +1
    assert points[0, 0, 0].tolist() == [-1.0, -1.0, 1.0]

    # Depth 0: a pixel is on its channel's layer, in its quadrant; 16 a neuron.
    positions = np.array(layout.positions(layout.neurons(0)))
    at = positions[layout.attach(layout.inputs, 0)]
    assert np.allclose(at[:, 1], np.array(layout.inputs)[:, 1])
    assert np.array_equal(np.sign(at[:, [0, 2]]), np.sign(np.array(layout.inputs)[:, [0, 2]]))
    assert np.allclose(founder_scale(layout), 1 / 16)
    # Depth 1: every pixel has its own neuron, at the pixel's own point.
    attached = layout.attach(layout.inputs, 1)
    assert len(set(attached)) == 192
    assert np.allclose(np.array(layout.positions(layout.neurons(1)))[attached], layout.inputs)
    # The outputs are the four founder neurons of the last layer.
    outputs = layout.attach(layout.outputs, 0)
    assert len(set(outputs)) == 4
    assert np.allclose(positions[outputs], OUTPUT_POINTS)
    assert not set(outputs) & set(layout.attach(layout.inputs, 0))


def test_pixel_signals_sum_to_a_patch_mean_at_any_image_size(config):
    for size in (4, 5, 8, 12):
        evaluator = make_evaluator(config, image_size=size)
        (layout,) = evaluator.layouts
        scale = founder_scale(layout)
        neurons = np.array(layout.attach(layout.inputs, 0))
        assert len(set(neurons)) == 12
        assert np.allclose(np.bincount(neurons, weights=scale)[sorted(set(neurons))], 1.0)


def test_left_and_right_mirror_about_x_by_one_bit(evaluator):
    (layout,) = evaluator.layouts
    for depth in (0, 1):
        left, right, gas, brake = layout.attach(layout.outputs, depth)
        assert bin(left ^ right).count("1") == 1
        assert (left ^ right) == (gas ^ brake)  # the same bit: the x mirror
        positions = np.array(layout.positions(layout.neurons(depth)))
        assert np.allclose(positions[left] * (-1, 1, 1), positions[right])
        assert np.allclose(positions[gas] * (-1, 1, 1), positions[brake])
    # At depth 1 so are every pixel and its mirror image, columns c and 7 - c.
    pixels = np.array(layout.attach(layout.inputs, 1)).reshape(3, 8, 8)
    flips = {bin(a ^ b).count("1") for a, b in zip(pixels.flat, pixels[:, :, ::-1].flat)}  # noqa: B905
    assert flips == {1}


def test_growth_is_neutral_on_real_frames(config, evaluator, frames):
    genome_config = config.genome_config
    parent = founder(config, 5)
    parent_controller = evaluator.controller(parent)
    random.seed(11)
    child = K2Genome(99)
    child.shape = parent.shape
    child.nodes = {k: m.copy() for k, m in parent.nodes.items()}
    while len(child.nodes) < 4:
        child.mutate_add_node(genome_config)
    child_controller = evaluator.controller(child)
    assert parent_controller.network.neurons == 16 < child_controller.network.neurons

    parent_controller.reset()
    child_controller.reset()
    spread = []
    for frame in frames:  # state carries over, as in an episode
        a, b = parent_controller.outputs(frame), child_controller.outputs(frame)
        assert np.allclose(a, b, rtol=0, atol=1e-9)
        spread.append(a)
    assert np.ptp(spread, axis=0).max() > 1e-6  # the frames do move the outputs
    assert np.array_equal(parent_controller.act(frames[0]), child_controller.act(frames[0]))


def test_the_pooled_sensors_give_the_plain_network_s_outputs(config, evaluator, frames):
    genome = founder(config, 8)
    (layout,) = evaluator.layouts
    plain = evaluator.settings.decode(genome, evaluator.layouts, lambda z: np.tanh(z), 1)
    pooled = evaluator.controller(genome)
    pooled.network.activation = plain.activation
    assert plain.input_weights.shape[0] == 192 > pooled.network.input_weights.shape[0]
    for frame in frames[:5]:
        signals = evaluator.scaler(frame) * founder_scale(layout)
        assert np.allclose(plain.activate(signals), pooled.outputs(frame), atol=1e-12)


def test_the_action_is_steer_gas_brake(config, evaluator, frames):
    controller = evaluator.controller(founder(config, 2))
    left, right, gas, brake = controller.outputs(frames[0])
    controller.reset()
    action = controller.act(frames[0])
    assert action.dtype == np.float32
    assert np.allclose(action, [right - left, gas, brake])
    assert -1.0 <= action[0] <= 1.0 and 0.0 <= action[1] <= 1.0 and 0.0 <= action[2] <= 1.0


class Driver:
    """Full gas, a slight left."""

    def reset(self):
        pass

    def act(self, frame):
        return np.array([-0.05, 1.0, 0.0], dtype=np.float32)


class Parked(Driver):
    def act(self, frame):
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)


def test_an_episode_repeats_from_its_seed_and_no_window_opens(config, evaluator):
    import pygame

    genome = founder(config, 4)
    first = evaluator.episode(evaluator.controller(genome), 7)
    assert first == evaluator.episode(evaluator.controller(genome), 7)
    assert evaluator.episode(Driver(), 7) != evaluator.episode(Driver(), 8)
    assert evaluator.environment().unwrapped.render_mode is None
    assert not pygame.display.get_init() or pygame.display.get_surface() is None


def test_skipping_the_render_changes_no_return(config):
    drawn = make_evaluator(config, max_steps=60, patience=0, skip_render=False)
    skipped = make_evaluator(config, max_steps=60, patience=0)
    try:
        assert drawn.episode(Driver(), 5) == skipped.episode(Driver(), 5)
        # The frame a decision reads is drawn all the same.
        genome = founder(config, 1)
        assert drawn.episode(drawn.controller(genome), 5) == skipped.episode(
            skipped.controller(genome), 5
        )
    finally:
        drawn.close()
        skipped.close()


def test_an_episode_ends_at_the_limit_or_when_no_tile_comes(config):
    evaluator = make_evaluator(config, max_steps=90, patience=30, action_repeat=4)
    try:
        before = evaluator.steps_taken
        parked = evaluator.episode(Parked(), 1)
        assert 30 <= evaluator.steps_taken - before < 40  # the start tile, then patience
        before = evaluator.steps_taken
        assert evaluator.episode(Parked(), 1, early_stop=False) < parked
        assert evaluator.steps_taken - before == 90
        before = evaluator.steps_taken
        assert evaluator.episode(Driver(), 1) > parked  # new tiles keep it going
        assert evaluator.steps_taken - before > 40
    finally:
        evaluator.close()


def test_tracks_change_with_the_generation_and_fitness_is_shifted(config):
    evaluator = make_evaluator(config, tracks_per_generation=2, **SHORT)
    seeds_of = evaluator.track_seeds
    try:
        assert evaluator.track_seeds() == evaluator.track_seeds(0)
        evaluator.start_generation(3)
        seeds = evaluator.track_seeds()
        assert seeds == [track_seed(0, 3, 0), track_seed(0, 3, 1)] and len(set(seeds)) == 2
        assert not set(seeds) & set(evaluator.track_seeds(2))
        assert track_seed(0, 3, 0, purpose=1) not in seeds
        assert track_seed(1, 3, 0) != seeds[0]

        genome = founder(config, 6)
        evaluation = evaluator(genome)
        assert evaluation.score == pytest.approx(
            np.mean([evaluator.episode(evaluator.controller(genome), s) for s in seeds])
        )
        assert evaluator.task.shift == 0.1 * 20 + 1
        assert evaluation.fitness == pytest.approx(max(evaluation.score + 3.0, 0.1))
        assert evaluation.neurons == 16 and not evaluation.solved
        evaluator.start_generation(4)  # the same genome, scored on the new tracks
        assert evaluator(genome).score == pytest.approx(
            np.mean([evaluator.episode(evaluator.controller(genome), s) for s in seeds_of(4)])
        )
    finally:
        evaluator.close()


def test_settings_come_from_the_config_and_the_command_line():
    task = CarRacingSettings.from_config("k2_carracing")
    assert task == CarRacingSettings() and task.shift == 11.0
    task = CarRacingSettings.from_config("k2_carracing", patience=0, image_size=None)
    assert task.image_size == 8 and task.patience == 0 and task.shift == 101.0
    assert CarRacingSettings.from_config("k2_hardmaze", fitness_shift=5.0).shift == 5.0
    with pytest.raises(ValueError):
        CarRacingSettings.from_config("k2_carracing", speed=3)
    with pytest.raises(ValueError):
        CarRacingSettings.from_config("k2_carracing", image_size=1)


def test_two_generations_at_a_tiny_population_then_a_replay(tmp_path, capsys):
    result = run(seed=1, generations=2, pop_size=6, output_dir=str(tmp_path), **SHORT)
    assert result.generations_run == 2 and not result.solved
    first, second = result.history
    assert first.best_score is not None and first.mean_score <= first.best_score
    assert first.best_fitness == pytest.approx(max(first.best_score + 3.0, 0.1))
    record = json.loads((tmp_path / "k2-carracing_seed1.json").read_text())
    assert record["config_summary"]["task"]["max_steps"] == 40
    assert record["confirmations"] == []
    assert "score" in capsys.readouterr().out

    champion = tmp_path / "k2-carracing_seed1_champion.xml"
    layouts = DecodeSettings.from_config(load_config("k2_carracing").genome_config).layouts(
        input_points(8), OUTPUT_POINTS
    )
    assert read_genome(champion, layouts).nodes
    video = tmp_path / "drive.gif"
    returns = replay(champion, episodes=2, video=video, max_steps=24)
    assert len(returns) == 2 and video.read_bytes()[:6] in (b"GIF87a", b"GIF89a")
    again = main(["--replay", str(champion), "--episodes", "2", "--max-steps", "24"])
    assert again == 0
    printed = capsys.readouterr().out
    assert printed.count(f"return {returns[1]:8.2f}") == 2  # the same tracks, the same returns


def test_a_candidate_is_confirmed_on_fresh_tracks_across_workers(tmp_path):
    options = dict(seed=2, pop_size=6, solve_episodes=3, output_dir=None, **SHORT)
    # A bar every genome passes: the first generation's best is confirmed.
    solved = run(generations=3, workers=2, solve_threshold=-50.0, **options)
    assert solved.solved and solved.solved_at == 0 and solved.generations_run == 1
    (confirmation,) = solved.confirmations
    assert confirmation["episodes"] == 3 and confirmation["passed"]
    assert confirmation["min_return"] <= confirmation["mean_return"] <= confirmation["max_return"]
    # The pool scores as one process does.
    serial = run(generations=1, solve_threshold=-50.0, **options)
    assert serial.history[0].best_score == solved.history[0].best_score
    assert serial.confirmations == solved.confirmations
