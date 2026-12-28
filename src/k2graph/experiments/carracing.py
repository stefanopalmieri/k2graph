"""K² Graph on Gymnasium's ``CarRacing-v3``, from pixels. Exploratory: this
is not one of the paper's tasks and its settings are ours.

Needs Box2D and pygame: ``pip install k2graph[carracing]``.

**Image.** The environment's frame is 96 x 96 RGB. Its bottom 12 rows are
the indicator bar and are cut off; the 84 x 96 rest is averaged by area down
to ``S x S`` per channel (``image_size``, 8 by default) and scaled to [0, 1].

**Layout.** The neurons lie on a 3D grid over [-1, 1]^3 in which y is depth:
the founder level is four layers in y, each 2 x 2 in x and z, and a split
block is 4 x 4 in its layer, so depth 1 is an 8 x 8 grid per layer. The red,
green and blue images are on the layers y = -1, -1/3 and +1/3: pixel
``(row, column)`` is at x from the column (left = -1) and z from the row
(the top of the image, far ahead of the car, = +1), spread evenly over
[-1, 1] with the end points included, so at S = 8 the pixels are the depth-1
grid points. The four outputs are the four founder neurons of the y = +1
layer: left (-1, 1, 1), right (1, 1, 1), gas (-1, 1, -1), brake (1, 1, -1).

**Signals.** A pixel is a sensor like any other: a source inside the neuron
it attaches to. Many attach to one founder neuron and add, so each pixel's
signal is divided by the number of pixels on its *founder* neuron: a founder
neuron then carries the mean of its patch, and since the divisor does not
change when the neuron splits, growth stays neutral.

**Control.** One network step per decision (the steepened sigmoid, range
0..1), state cleared at the start of an episode. The action is
``steer = right - left``, gas, brake, held for ``action_repeat`` environment
steps.

**Episodes and fitness.** Every genome of a generation drives the same
``tracks_per_generation`` tracks, whose seeds come from the run's seed and
the generation number, so they change every generation and every genome,
elites included, is scored on the new ones. An episode ends at the
environment's own end, after ``max_steps`` environment steps, or after
``patience`` steps without a new track tile. The score is the mean return;
fitness is ``max(score + fitness_shift, 0.1)``.

**Solved.** When a generation's best score reaches ``solve_threshold`` (900)
that genome drives ``solve_episodes`` (100) fresh tracks at full length with
no early end; the run is solved if their mean return reaches the threshold,
and otherwise goes on. This is Gymnasium's bar for the task.
"""

from __future__ import annotations

import argparse
import configparser
import shutil
import subprocess
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from functools import partial
from pathlib import Path

import numpy as np

from ..decode import K2Network, steepened_sigmoid
from ..genome import DECODES
from ..neat_compat import MIN_GENOME_FITNESS
from ..runner import Evaluation, RunResult
from . import _common
from ._common import DecodeSettings

__all__ = [
    "OUTPUT_POINTS",
    "CarRacingSettings",
    "Controller",
    "Downscaler",
    "K2CarRacingEvaluator",
    "benchmark",
    "input_points",
    "main",
    "replay",
    "run",
]

ENV_ID = "CarRacing-v3"
FRAME = 96
#: Rows of the frame above the indicator bar.
ROAD_ROWS = 84
#: The layers (y) of the red, green and blue images.
CHANNEL_LAYERS = (-1.0, -1.0 / 3.0, 1.0 / 3.0)
#: Outputs: left, right, gas, brake.
OUTPUT_POINTS = ((-1.0, 1.0, 1.0), (1.0, 1.0, 1.0), (-1.0, 1.0, -1.0), (1.0, 1.0, -1.0))
#: The lowest fitness a genome that decodes can have.
FITNESS_FLOOR = 0.1


@dataclass(frozen=True)
class CarRacingSettings:
    """The task's settings: the ``[CarRacing]`` section of the config, each
    item also a command-line option. Plain data, so it pickles."""

    image_size: int = 8
    action_repeat: int = 2
    max_steps: int = 1000
    patience: int = 100
    tracks_per_generation: int = 1
    solve_threshold: float = 900.0
    solve_episodes: int = 100
    fitness_shift: float | None = None  # None: 0.1 * patience + 1
    skip_render: bool = True
    #: "separate": gas and brake are two outputs. "difference": the pedal is
    #: gas - brake, gas when positive and brake when negative.
    pedals: str = "separate"
    #: A pixel's signal is ``(value - signal_centre) * signal_gain``.
    signal_centre: float = 0.0
    signal_gain: float = 1.0

    @property
    def shift(self) -> float:
        if self.fitness_shift is not None:
            return self.fitness_shift
        return 0.1 * self.patience + 1.0 if self.patience else 101.0

    @classmethod
    def from_config(cls, name_or_path: str | Path, **overrides) -> CarRacingSettings:
        """The ``[CarRacing]`` section of a config file (absent items keep
        their defaults), then ``overrides`` that are not None."""
        path = Path(name_or_path)
        if not path.exists():
            path = (_common.CONFIG_DIR / path.name).with_suffix(".ini")
        parser = configparser.ConfigParser()
        parser.read(path)
        section = parser[cls.SECTION] if parser.has_section(cls.SECTION) else {}
        known = {f.name: f for f in fields(cls)}
        unknown = set(section) - set(known) | set(overrides) - set(known)
        if unknown:
            raise ValueError(f"unknown [CarRacing] items: {sorted(unknown)}")
        values: dict = {}
        for name, text in section.items():
            if name == "fitness_shift":
                values[name] = None if text.strip().lower() == "auto" else float(text)
            elif name == "skip_render":
                values[name] = parser.getboolean(cls.SECTION, name)
            elif name in ("solve_threshold", "signal_centre", "signal_gain"):
                values[name] = float(text)
            elif name == "pedals":
                values[name] = text.strip()
            else:
                values[name] = int(text)
        values.update({k: v for k, v in overrides.items() if v is not None})
        settings = cls(**values)
        if settings.image_size < 2 or settings.action_repeat < 1 or settings.max_steps < 1:
            raise ValueError(f"image_size >= 2, action_repeat >= 1, max_steps >= 1: {settings}")
        if settings.pedals not in ("separate", "difference"):
            raise ValueError(f"pedals is 'separate' or 'difference', got {settings.pedals!r}")
        return settings

    SECTION = "CarRacing"


# -- the image and where its pixels are -------------------------------------


def _area_weights(source: int, target: int) -> np.ndarray:
    """``(target, source)``: row t averages the source cells under target
    cell t, each weighted by the part of it that lies inside."""
    edges = np.linspace(0.0, source, target + 1)
    cells = np.arange(source)
    overlap = np.minimum(edges[1:, None], cells + 1.0) - np.maximum(edges[:-1, None], cells)
    return np.clip(overlap, 0.0, None) / (source / target)


class Downscaler:
    """Frame -> the network's signals, before the per-neuron division.

    ``scaler(frame)`` takes the 96 x 96 x 3 uint8 frame and returns
    ``3 * size * size`` values in [0, 1]: the red image row by row from the
    top, then the green, then the blue, in the order of :func:`input_points`.
    """

    def __init__(self, size: int) -> None:
        self.size = size
        self._rows = _area_weights(ROAD_ROWS, size) / 255.0
        self._columns = _area_weights(FRAME, size).T

    def image(self, frame: np.ndarray) -> np.ndarray:
        """The downscaled image, ``(size, size, 3)`` in [0, 1]."""
        if frame.shape != (FRAME, FRAME, 3):
            raise ValueError(f"expected a {FRAME} x {FRAME} x 3 frame, got {frame.shape}")
        road = frame[:ROAD_ROWS].astype(float)
        rows = (self._rows @ road.reshape(ROAD_ROWS, FRAME * 3)).reshape(self.size, FRAME, 3)
        return (rows.transpose(0, 2, 1) @ self._columns).transpose(0, 2, 1)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        return self.image(frame).transpose(2, 0, 1).reshape(-1)


def input_points(size: int) -> list[tuple[float, float, float]]:
    """The pixels' points, channel by channel, each row by row from the top
    of the image: x from the column, y the channel's layer, z from the row."""
    across = np.linspace(-1.0, 1.0, size)
    return [
        (float(across[column]), layer, float(-across[row]))
        for layer in CHANNEL_LAYERS
        for row in range(size)
        for column in range(size)
    ]


def founder_scale(layout) -> np.ndarray:
    """What each pixel's signal is multiplied by: one over the number of
    pixels attached to the same founder (depth-0) neuron."""
    founder = np.array(layout.attach(layout.inputs, 0))
    return 1.0 / np.bincount(founder)[founder]


class Controller:
    """A decoded network driving the car.

    Pixels attached to one neuron send the same pattern, so they are summed
    first (already divided as :func:`founder_scale` says) and the network is
    given one sensor per distinct pattern: the same currents, with a dozen
    sensor rows at depth 0 in place of 192.
    """

    def __init__(
        self,
        network: K2Network,
        scale: np.ndarray,
        scaler: Downscaler,
        task: CarRacingSettings | None = None,
    ) -> None:
        self.task = task or CarRacingSettings()
        rows, group = np.unique(network.input_weights, axis=0, return_inverse=True)
        group = np.asarray(group).reshape(-1)
        self._pool = np.zeros((rows.shape[0], scale.size))
        self._pool[group, np.arange(scale.size)] = scale
        network.input_weights = rows
        self.network = network
        self.scaler = scaler

    def reset(self) -> None:
        self.network.reset()

    def outputs(self, frame: np.ndarray) -> np.ndarray:
        """One network step on a frame: left, right, gas, brake."""
        signals = (self.scaler(frame) - self.task.signal_centre) * self.task.signal_gain
        return self.network.activate(self._pool @ signals)

    def act(self, frame: np.ndarray) -> np.ndarray:
        """The environment's action for a frame: steer, gas, brake."""
        left, right, gas, brake = self.outputs(frame)
        if self.task.pedals == "difference":
            pedal = gas - brake
            gas, brake = max(pedal, 0.0), max(-pedal, 0.0)
        return np.array([right - left, gas, brake], dtype=np.float32)


# -- episodes -----------------------------------------------------------------


def track_seed(seed: int, generation: int, track: int, purpose: int = 0) -> int:
    """A track's seed from the run's seed, the generation and the track's
    number; ``purpose`` 1 is the solve test's own set."""
    sequence = np.random.SeedSequence([seed, generation, track, purpose])
    return int(sequence.generate_state(1)[0])


class K2CarRacingEvaluator:
    """Scores a genome by driving its network. Owns one environment, built
    at first use and reset with a seed for every episode."""

    def __init__(
        self, settings: DecodeSettings, seed: int = 0, task: CarRacingSettings | None = None
    ) -> None:
        self.settings = settings
        self.seed = seed
        self.task = task or CarRacingSettings()
        self.layouts = settings.layouts(input_points(self.task.image_size), OUTPUT_POINTS)
        self.scaler = Downscaler(self.task.image_size)
        self._scales = [founder_scale(layout) for layout in self.layouts]
        self.generation = 0
        self._env = None
        #: Environment steps taken, for throughput figures.
        self.steps_taken = 0

    def start_generation(self, generation: int) -> None:
        self.generation = generation

    def track_seeds(self, generation: int | None = None) -> list[int]:
        """The tracks of a generation (default: the current one)."""
        generation = self.generation if generation is None else generation
        return [
            track_seed(self.seed, generation, k) for k in range(self.task.tracks_per_generation)
        ]

    def environment(self):
        if self._env is None:
            import gymnasium as gym

            # render_mode None: frames are drawn off screen, no window.
            self._env = gym.make(ENV_ID, continuous=True, max_episode_steps=self.task.max_steps)
        return self._env

    def controller(self, genome) -> Controller | None:
        """The genome's controller, or None if it does not decode."""
        network = self.settings.decode(genome, self.layouts, steepened_sigmoid, 1)
        if network is None:
            return None
        return Controller(network, self._scales[genome.shape], self.scaler, self.task)

    def episode(
        self, controller, seed: int, *, early_stop: bool = True, env=None, on_frame=None
    ) -> float:
        """Drive one track and return the episode's return.

        ``controller`` has ``reset()`` and ``act(frame)``. ``early_stop``
        applies ``patience``. ``env`` replaces the evaluator's own
        environment and ``on_frame`` is called after every decision (both
        for replays).
        """
        task = self.task
        env = self.environment() if env is None else env
        frame, _ = env.reset(seed=seed)
        controller.reset()
        patience = task.patience if early_stop else 0
        skip = task.skip_render and on_frame is None
        total, steps, idle, done = 0.0, 0, 0, False
        while not done:
            action = controller.act(frame)
            for repeat in range(task.action_repeat):
                last = repeat == task.action_repeat - 1
                step = env.step if last or not skip else partial(_step_unrendered, env)
                frame, reward, terminated, truncated, _ = step(action)
                total += float(reward)
                steps += 1
                idle = 0 if reward > 0.0 else idle + 1
                done = (
                    terminated
                    or truncated
                    or steps >= task.max_steps
                    or (patience > 0 and idle >= patience)
                )
                if done:
                    break
            if on_frame is not None:
                on_frame(env)
        self.steps_taken += steps
        return total

    def __call__(self, genome, config=None) -> Evaluation:
        controller = self.controller(genome)
        if controller is None:
            return Evaluation(fitness=MIN_GENOME_FITNESS)
        returns = [self.episode(controller, seed) for seed in self.track_seeds()]
        score = float(np.mean(returns))
        return Evaluation(
            fitness=max(score + self.task.shift, FITNESS_FLOOR),
            neurons=controller.network.neurons,
            connections=controller.network.connections,
            solved=score >= self.task.solve_threshold,
            score=score,
        )

    def full_episode(self, genome, seed: int) -> float:
        """The return of one full-length episode, no early end."""
        return self.episode(self.controller(genome), seed, early_stop=False)

    def confirm(self, genome, run) -> dict:
        """The solve test: ``solve_episodes`` fresh tracks at full length."""
        seeds = [
            track_seed(self.seed, self.generation, k, purpose=1)
            for k in range(self.task.solve_episodes)
        ]
        returns = np.array(run("full_episode", [(genome, seed) for seed in seeds]))
        mean = float(returns.mean())
        return {
            "episodes": len(seeds),
            "mean_return": round(mean, 3),
            "min_return": round(float(returns.min()), 3),
            "max_return": round(float(returns.max()), 3),
            "passed": mean >= self.task.solve_threshold,
        }

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None


def _step_unrendered(env, action):
    """``env.step`` without drawing the frame, for a step whose frame is not
    read: drawing is nearly all of a step's cost. The physics and the reward
    are the same; the frame returned is a copy of the previous one."""
    car_racing = env.unwrapped
    if not hasattr(car_racing, "_render") or not hasattr(car_racing, "state"):
        return env.step(action)  # not the environment we know: step as usual
    stale = car_racing.state
    car_racing._render = lambda mode: stale.copy()
    try:
        return env.step(action)
    finally:
        del car_racing._render  # the class's method again


# -- running, replaying, timing -------------------------------------------------


def run(
    *,
    seed: int = 0,
    generations: int = 500,
    pop_size: int | None = None,
    output_dir: str | None = None,
    workers: int = 1,
    progress_every: int = 1,
    decode: str | None = None,
    config_name: str = "k2_carracing",
    **task_overrides,
) -> RunResult:
    """Evolve a driver. ``task_overrides`` are :class:`CarRacingSettings`
    items that replace the config's. The run stops when a genome passes the
    solve test."""
    task = CarRacingSettings.from_config(config_name, **task_overrides)
    return _common.run_experiment(
        variant="k2-carracing",
        config_name=config_name,
        make_evaluator=partial(K2CarRacingEvaluator, task=task),
        seed=seed,
        generations=generations,
        pop_size=pop_size,
        output_dir=output_dir,
        workers=workers,
        progress_every=progress_every,
        decode=decode,
        summary={"task": asdict(task), "fitness_shift_used": task.shift},
    )


def _evaluator(config_name: str, decode: str | None, seed: int, **task_overrides):
    config = _common.load_config(config_name)
    settings = DecodeSettings.from_config(config.genome_config, decode)
    task = CarRacingSettings.from_config(config_name, **task_overrides)
    return K2CarRacingEvaluator(settings, seed, task), config


def replay(
    genome_path: str | Path,
    *,
    episodes: int = 1,
    seed: int = 0,
    video: str | Path | None = None,
    config_name: str = "k2_carracing",
    decode: str | None = None,
    **task_overrides,
) -> list[float]:
    """Drive a saved genome on ``episodes`` tracks at full length, print
    each return, and return them. With ``video`` (``.gif`` or ``.mp4``) the
    first episode is also recorded; ``.mp4`` needs ``ffmpeg`` on the path."""
    import gymnasium as gym

    from ..files import read_genome

    evaluator, _ = _evaluator(config_name, decode, seed, **task_overrides)
    try:
        genome = read_genome(genome_path, evaluator.layouts)
        controller = evaluator.controller(genome)
        if controller is None:
            raise ValueError(f"{genome_path}: the genome is deeper than the config's max_depth")
        returns = []
        for k in range(episodes):
            track = track_seed(seed, 0, k, purpose=2)
            if k == 0 and video is not None:
                frames: list[np.ndarray] = []
                env = gym.make(
                    ENV_ID,
                    continuous=True,
                    max_episode_steps=evaluator.task.max_steps,
                    render_mode="rgb_array",
                )
                try:
                    value = evaluator.episode(
                        controller,
                        track,
                        early_stop=False,
                        env=env,
                        on_frame=lambda e, frames=frames: frames.append(e.render()),
                    )
                finally:
                    env.close()
                write_video(frames, video, fps=50.0 / evaluator.task.action_repeat)
                print(f"wrote {video} ({len(frames)} frames)")
            else:
                value = evaluator.episode(controller, track, early_stop=False)
            returns.append(value)
            print(f"episode {k}  track seed {track}  return {value:8.2f}", flush=True)
        print(f"mean return over {episodes}: {np.mean(returns):.2f}")
        return returns
    finally:
        evaluator.close()


def write_video(frames: Sequence[np.ndarray], path: str | Path, fps: float) -> None:
    """Write RGB frames as a GIF (Pillow, at half size) or an MP4 (ffmpeg)."""
    path = Path(path)
    if path.suffix.lower() == ".gif":
        from PIL import Image

        images = [Image.fromarray(frame[::2, ::2]) for frame in frames]
        images[0].save(
            path, save_all=True, append_images=images[1:], duration=round(1000.0 / fps), loop=0
        )
    elif path.suffix.lower() == ".mp4":
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("writing .mp4 needs ffmpeg on the path; use a .gif instead")
        height, width = frames[0].shape[:2]
        command = [
            ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", f"{fps:g}", "-i", "-",
            "-pix_fmt", "yuv420p", str(path),
        ]  # fmt: skip
        data = b"".join(np.ascontiguousarray(frame, dtype=np.uint8).tobytes() for frame in frames)
        subprocess.run(command, input=data, check=True)
    else:
        raise ValueError(f"the video must be .gif or .mp4, got {path.name}")


class _RandomDriver:
    """Uniformly random actions, for timing the environment alone."""

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def act(self, frame: np.ndarray) -> np.ndarray:
        steer, gas, brake = self.rng.random(3)
        return np.array([2.0 * steer - 1.0, gas, brake], dtype=np.float32)


def benchmark(
    *,
    founders: int = 30,
    seed: int = 0,
    config_name: str = "k2_carracing",
    decode: str | None = None,
    **task_overrides,
) -> dict:
    """Time the environment on this machine, on one core, and print what a
    generation would cost.

    Measures environment steps per second under random actions and under a
    founder network at full length, then drives ``founders`` random founders
    on one track with the early end to see how long their episodes are.
    """
    import random

    from ..genome import K2Genome

    evaluator, config = _evaluator(config_name, decode, seed, **task_overrides)
    task = evaluator.task
    try:
        random.seed(seed)
        genomes = []
        for key in range(founders):
            genome = K2Genome(key)
            genome.configure_new(config.genome_config)
            genomes.append(genome)
        track = evaluator.track_seeds(0)[0]

        def timed(controller, early_stop):
            before, started = evaluator.steps_taken, time.perf_counter()
            value = evaluator.episode(controller, track, early_stop=early_stop)
            steps = evaluator.steps_taken - before
            return value, steps, steps / (time.perf_counter() - started)

        evaluator.environment().reset(seed=track)  # build the environment first
        _, _, random_rate = timed(_RandomDriver(seed), False)
        _, full_steps, founder_rate = timed(evaluator.controller(genomes[0]), False)
        started = time.perf_counter()
        results = [timed(evaluator.controller(g), True) for g in genomes]
        stopped_seconds = (time.perf_counter() - started) / founders
        returns = np.array([r[0] for r in results])
        lengths = np.array([r[1] for r in results])
    finally:
        evaluator.close()

    pop = config.pop_size
    full_seconds = full_steps / founder_rate
    report = {
        "random_steps_per_second": random_rate,
        "founder_steps_per_second": founder_rate,
        "full_episode_steps": full_steps,
        "founder_episode_steps_mean": float(lengths.mean()),
        "founder_returns": returns.tolist(),
        "generation_core_seconds_full": pop * task.tracks_per_generation * full_seconds,
        "generation_core_seconds_early_stop": pop * task.tracks_per_generation * stopped_seconds,
    }
    quartiles = np.percentile(returns, [0, 25, 50, 75, 100])
    print(f"action_repeat {task.action_repeat}, skip_render {task.skip_render}, one core:")
    print(f"  random actions   {random_rate:8.1f} env steps/s")
    print(f"  founder network  {founder_rate:8.1f} env steps/s ({full_steps} steps)")
    print(
        f"  {founders} founders, patience {task.patience}: episode {lengths.mean():.0f} steps "
        f"(min {lengths.min()}, max {lengths.max()}), {stopped_seconds:.2f} s each"
    )
    print("  founder returns min/25%/median/75%/max: " + " ".join(f"{q:.1f}" for q in quartiles))
    print(
        f"  a generation at pop {pop}: {report['generation_core_seconds_full']:.0f} core-seconds "
        f"at full length, {report['generation_core_seconds_early_stop']:.0f} with the early end "
        "(founders)"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="k2-carracing", description="K² Graph on CarRacing-v3 from pixels"
    )
    flag = parser.add_argument
    flag("--seed", type=int, default=0, help="Random seed of the run.")
    flag("--generations", type=int, default=500, help="Generation budget.")
    flag("--population", type=int, default=None, help="Population size (default: the config's).")
    flag("--output-dir", default="results/k2-carracing", help="Where to write the results.")
    flag("--config", default="k2_carracing", help="A config name or path.")
    flag("--decode", choices=DECODES, default=None, help="Decode strategy.")
    flag("--workers", type=int, default=1, help="Processes for genome scoring.")
    flag("--progress-every", type=int, default=1, help="Generations between progress lines.")
    task = parser.add_argument_group("task (defaults: the config's [CarRacing] section)")
    task.add_argument("--image-size", type=int, help="Pixels on a side of the scaled image.")
    task.add_argument("--action-repeat", type=int, help="Environment steps per decision.")
    task.add_argument("--max-steps", type=int, help="Longest episode, in environment steps.")
    task.add_argument("--patience", type=int, help="Steps without a new tile; 0 = no early end.")
    task.add_argument("--tracks-per-generation", type=int, help="Tracks each genome drives.")
    task.add_argument("--solve-threshold", type=float, help="Mean return that counts as solved.")
    task.add_argument("--solve-episodes", type=int, help="Episodes of the solve test.")
    task.add_argument("--fitness-shift", type=float, help="Added to the return for fitness.")
    task.add_argument("--pedals", choices=("separate", "difference"), help="Gas and brake outputs.")
    task.add_argument("--signal-centre", type=float, help="Subtracted from every pixel value.")
    task.add_argument("--signal-gain", type=float, help="Multiplies the centred pixel value.")
    task.add_argument("--no-skip-render", dest="skip_render", action="store_false", default=None,
                      help="Draw every frame, also those nobody reads.")  # fmt: skip
    other = parser.add_argument_group("instead of evolving")
    other.add_argument("--replay", metavar="GENOME", help="Drive a saved genome; print returns.")
    other.add_argument("--episodes", type=int, default=5, help="Episodes of a replay.")
    other.add_argument("--video", help="Record the replay's first episode (.gif or .mp4).")
    other.add_argument("--benchmark", action="store_true",
                       help="Time the environment and estimate a generation's cost.")  # fmt: skip
    args = parser.parse_args(argv)
    overrides = {
        name: getattr(args, name)
        for name in (
            "image_size", "action_repeat", "max_steps", "patience", "tracks_per_generation",
            "solve_threshold", "solve_episodes", "fitness_shift", "skip_render",
            "pedals", "signal_centre", "signal_gain",
        )
    }  # fmt: skip
    shared = {"seed": args.seed, "config_name": args.config, "decode": args.decode}
    if args.replay:
        replay(args.replay, episodes=args.episodes, video=args.video, **shared, **overrides)
    elif args.benchmark:
        benchmark(**shared, **overrides)
    else:
        run(
            generations=args.generations,
            pop_size=args.population,
            output_dir=args.output_dir,
            workers=args.workers,
            progress_every=args.progress_every,
            **shared,
            **overrides,
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
