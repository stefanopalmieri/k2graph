"""Evolving quantized genomes: the integer grid, rounding, growth, the
network, files and a short run."""

import random

import numpy as np
import pytest
from helpers import mutated, task_layouts

from k2graph.decode import compose_leaves, decode, steepened_sigmoid
from k2graph.experiments import hardmaze, retina
from k2graph.experiments._common import CONFIG_DIR, DecodeSettings, load_config
from k2graph.files import read_genome, write_genome
from k2graph.genome import ROOT, K2Genome, K2GenomeConfig

CELLS = {
    # config: (bits, step, rounding)
    "k2_hardmaze_q8": (8, 0.125, "nearest"),
    "k2_hardmaze_q4": (4, 0.5, "nearest"),
    "k2_hardmaze_q4s": (4, 0.5, "stochastic"),
    "k2_hardmaze_q4w": (4, 1.0, "stochastic"),
}
LEVELS = 65535  # 16-bit activations


def genome_config(name):
    return load_config(name).genome_config


def assert_on_grid(genome, config):
    """Every gene is an integer code within the range, times the step."""
    step, top = config.genome_step, config.genome_top
    values = [m.ravel() for m in genome.nodes.values()]
    values.append(np.array([link.weight for link in genome.links.values()]))
    values = np.concatenate(values)
    codes = values / step
    assert np.array_equal(codes, np.rint(codes))
    assert np.abs(codes).max() <= top
    nodes, links = genome.codes(config)
    assert all(np.array_equal(nodes[n] * step, genome.nodes[n]) for n in nodes)
    assert all(links[i] * step == genome.links[i].weight for i in links)


def test_quantization_is_off_by_default():
    for name in ("k2_hardmaze", "k2_dualtask", "k2_retina"):
        config = genome_config(name)
        assert (config.genome_bits, config.genome_top, config.activation_bits) == (0, 0, 0)
    config = genome_config("k2_hardmaze")
    genome = mutated(config, seed=0, mutations=50)
    before = {n: m.copy() for n, m in genome.nodes.items()}
    genome.quantize(config)
    assert all(np.array_equal(genome.nodes[n], m) for n, m in before.items())
    with pytest.raises(ValueError):
        genome.codes(config)


@pytest.mark.parametrize("name", CELLS)
def test_shipped_cells_are_the_float_maze_config_plus_the_quantization_lines(name):
    bits, step, rounding = CELLS[name]
    config, base = genome_config(name), genome_config("k2_hardmaze")
    assert (config.genome_bits, config.genome_step, config.genome_rounding) == (
        bits,
        step,
        rounding,
    )
    assert config.activation_bits == 16
    assert config.genome_top == 2 ** (bits - 1) - 1
    quantization = {"genome_bits", "genome_step", "genome_rounding", "activation_bits"}
    for parameter in config._params:
        if parameter.name not in quantization:
            assert getattr(config, parameter.name) == getattr(base, parameter.name)
    full, float_full = load_config(name), load_config("k2_hardmaze")
    for section in ("reproduction_config", "species_set_config", "stagnation_config"):
        assert vars(getattr(full, section)).keys() == vars(getattr(float_full, section)).keys()
        for item, value in vars(getattr(float_full, section)).items():
            if not item.startswith("_"):
                assert getattr(getattr(full, section), item) == value
    assert DecodeSettings.from_config(config).activation_bits == 16


def test_the_grid_must_hold_one():
    for bad in (
        {"genome_bits": "4", "genome_step": "0.3"},  # not 1/n
        {"genome_bits": "2", "genome_step": "0.5"},  # 1.0 is code 2, the top code is 1
        {"genome_bits": "4", "genome_step": "2.0"},
        {"genome_bits": "1"},
        {"genome_bits": "4", "genome_step": "0.5", "genome_rounding": "floor"},
    ):
        with pytest.raises(RuntimeError):
            K2GenomeConfig(bad)
    assert K2GenomeConfig({"genome_bits": "2", "genome_step": "1.0"}).genome_top == 1


@pytest.mark.parametrize("name", CELLS)
def test_every_gene_stays_on_the_grid_through_mutation_and_crossover(name):
    config = genome_config(name)
    random.seed(7)
    population = []
    for key in range(12):
        genome = K2Genome(key)
        genome.configure_new(config)
        assert_on_grid(genome, config)
        genome.shape = 0  # one shape, so that crossover mixes genes
        population.append(genome)
    kinds = set()
    for generation in range(60):
        for genome in population:
            for _ in range(5):
                genome.mutate(config)
            assert_on_grid(genome, config)
            genome.fitness = random.random()
            kinds.add((len(genome.nodes) > 1, bool(genome.links)))
        children = []
        for key in range(12):
            first, second = random.sample(population, 2)
            child = K2Genome(1000 * generation + key)
            child.configure_crossover(first, second, config)
            assert_on_grid(child, config)
            children.append(child)
        population = children
    assert (True, True) in kinds  # grown genomes with links were covered

    # Each operator on its own, many times.
    genome = population[0]
    for operator in (
        "mutate_matrix",
        "mutate_link_weight",
        "mutate_add_node",
        "mutate_add_link",
        "mutate_clear_cell",
    ):
        for _ in range(40):
            getattr(genome, operator)(config)
            genome.quantize(config)
            assert_on_grid(genome, config)


@pytest.mark.parametrize("name", ["k2_hardmaze_q4", "k2_hardmaze_q4s"])
def test_values_on_the_grid_are_untouched(name):
    config = genome_config(name)
    genome = mutated(config, seed=3, mutations=120)
    before = {n: m.copy() for n, m in genome.nodes.items()}
    weights = {i: link.weight for i, link in genome.links.items()}
    state = random.getstate()
    genome.quantize(config)
    assert random.getstate() == state  # no draw is spent on a value on the grid
    assert all(np.array_equal(genome.nodes[n], m) for n, m in before.items())
    assert {i: link.weight for i, link in genome.links.items()} == weights


@pytest.mark.parametrize("name", CELLS)
def test_values_past_the_range_are_clipped_to_the_top_code(name):
    config = genome_config(name)
    limit = config.genome_top * config.genome_step
    genome = mutated(config, seed=1, mutations=5)
    genome.nodes[ROOT][0, :4] = [1000.0, -1000.0, limit + 0.3, -limit - 0.3]
    genome.quantize(config)
    assert list(genome.nodes[ROOT][0, :4]) == [limit, -limit, limit, -limit]
    assert_on_grid(genome, config)


def test_nearest_rounding_drops_small_steps_and_stochastic_rounding_is_unbiased():
    nearest, stochastic = genome_config("k2_hardmaze_q4"), genome_config("k2_hardmaze_q4s")
    values = np.array([0.1, 0.2, 0.3, 0.45, -0.1, -0.35, 1.15, -2.9])  # step 0.5
    genome = K2Genome(1)
    genome.nodes = {ROOT: np.tile(values, (16, 2))}
    genome.quantize(nearest)
    assert list(genome.nodes[ROOT][0, :8]) == [0.0, 0.0, 0.5, 0.5, 0.0, -0.5, 1.0, -3.0]

    random.seed(0)
    draws = 400  # x 32 entries per value = 12800 draws each
    total = np.zeros(8)
    seen = [set() for _ in values]
    for _ in range(draws):
        genome.nodes = {ROOT: np.tile(values, (16, 2))}
        genome.quantize(stochastic)
        matrix = genome.nodes[ROOT]
        total += matrix.reshape(32, 8).sum(axis=0)
        for i in range(8):
            seen[i] |= set(matrix[0, i::8])
    mean = total / (draws * 32)
    # Standard error of a mean is at most 0.25 / sqrt(12800) = 0.0022.
    assert np.allclose(mean, values, atol=0.01)
    for value, outcomes in zip(values, seen, strict=True):
        low = np.floor(value / 0.5) * 0.5
        assert outcomes == {low, low + 0.5}  # only ever the two neighbouring codes


def drive(network, ticks=8, seed=0):
    rng = np.random.default_rng(seed)
    network.reset()
    return np.array([network.activate(rng.random(9)) for _ in range(ticks)])


@pytest.mark.parametrize("name", CELLS)
def test_growth_is_neutral_on_the_grid(name):
    config = genome_config(name)
    layouts = task_layouts("maze")
    one = round(1.0 / config.genome_step)
    grown = 0
    for seed in range(30):
        genome = mutated(config, seed, mutations=40 + 10 * (seed % 4))
        if genome.longest_path() > config.max_depth:
            continue
        before = drive(decode(genome, layouts, steps=2))
        fixed = drive(decode(genome, layouts, steps=2, activation_bits=16))
        nodes = set(genome.nodes)
        random.seed(seed)
        genome.mutate_add_node(config)
        genome.quantize(config)
        if set(genome.nodes) == nodes:
            continue
        grown += 1
        assert_on_grid(genome, config)
        node_codes, link_codes = genome.codes(config)
        (child,) = set(genome.nodes) - nodes
        assert np.all(node_codes[child] == one)
        (link,) = (i for i, x in genome.links.items() if x.child == child)
        assert link_codes[link] in (0, one)
        # The same network: to rounding in floats, and within one level of
        # 65535 with 16-bit states (a state within rounding of half a level
        # could land on either side).
        assert np.allclose(drive(decode(genome, layouts, steps=2)), before, rtol=0.0, atol=1e-12)
        after = drive(decode(genome, layouts, steps=2, activation_bits=16))
        assert np.abs(after - fixed).max() <= 1.0 / LEVELS + 1e-15
    assert grown >= 8


def integer_network(genome, config, layout):
    """The adaptive network of a quantized genome in integer arithmetic.

    Weights are whole numbers of ``step**3 / 16`` (a depth-1 weight is cell
    code x link code x cell code, a neuron of a split block sends a sixteenth)
    and states whole numbers of 1/65535; only the unit itself is in floats.
    """
    step = config.genome_step
    leaves = compose_leaves(genome)
    pattern = np.rint(leaves.pattern / step**3).astype(np.int64)
    assert np.array_equal(pattern * step**3, leaves.pattern)  # products of codes, exactly
    share = np.array([16 if len(d) == 1 else 1 for d in leaves.digits], dtype=np.int64)
    weights = share[:, None] * pattern
    inputs = [leaves.leaf_of(n) for n in layout.attach(layout.inputs, leaves.depth)]
    outputs = [leaves.leaf_of(n) for n in layout.attach(layout.outputs, leaves.depth)]
    input_weights = 16 * pattern[inputs]
    unit = step**3 / 16.0 / LEVELS
    state = np.zeros(len(leaves), dtype=np.int64)

    def activate(signals):
        nonlocal state
        sensed = np.rint(np.asarray(signals) * LEVELS).astype(np.int64)
        current = sensed @ input_weights
        for _ in range(2):
            total = state @ weights + current
            state = np.rint(steepened_sigmoid(total * unit) * LEVELS).astype(np.int64)
        return state[outputs] / LEVELS

    return activate


@pytest.mark.parametrize("name", CELLS)
def test_the_network_of_a_quantized_genome_matches_integer_arithmetic(name):
    """Outputs within one level of 65535 (1.53e-5); nearly all identical."""
    config = genome_config(name)
    layouts = task_layouts("maze")
    settings = DecodeSettings.from_config(config)
    compared = same = deep = 0
    for seed in range(24):
        genome = mutated(config, seed, mutations=60 + 20 * (seed % 4))
        if genome.longest_path() > config.max_depth:
            continue
        deep += genome.longest_path()
        network = settings.decode(genome, layouts, steepened_sigmoid, 2)
        reference = integer_network(genome, config, layouts[genome.shape])
        rng = np.random.default_rng(seed)
        for _ in range(10):
            signals = rng.random(9)
            ours, theirs = network.activate(signals), reference(signals)
            assert np.abs(ours - theirs).max() <= 1.0 / LEVELS + 1e-15
            # A fixed-point state is a whole number of levels.
            assert np.allclose(ours * LEVELS, np.rint(ours * LEVELS), rtol=0.0, atol=1e-9)
            compared += ours.size
            same += int(np.sum(ours == theirs))
    assert deep >= 4 and compared >= 300
    assert same >= 0.99 * compared


@pytest.mark.parametrize("name", CELLS)
def test_champion_files_keep_a_quantized_genome_exactly(name, tmp_path):
    config = genome_config(name)
    layouts = task_layouts("maze")
    genome = next(g for g in (mutated(config, s, 150, key=9) for s in range(20)) if g.links)
    genome.fitness = 2.5
    write_genome(genome, tmp_path / "champion.xml", layouts)
    back = read_genome(tmp_path / "champion.xml", layouts)
    assert back.nodes.keys() == genome.nodes.keys() and back.links == genome.links
    assert all(np.array_equal(back.nodes[n], genome.nodes[n]) for n in genome.nodes)
    assert_on_grid(back, config)
    ours, theirs = genome.codes(config), back.codes(config)
    assert ours[1] == theirs[1]
    assert all(np.array_equal(ours[0][n], theirs[0][n]) for n in ours[0])


@pytest.mark.parametrize("name", ["k2_hardmaze_q8", "k2_hardmaze_q4s"])
def test_a_quantized_maze_run(name, tmp_path):
    result = hardmaze.run(
        seed=0,
        generations=2,
        pop_size=6,
        output_dir=str(tmp_path),
        progress_every=0,
        config_name=name,
    )
    assert result.generations_run == 2 and result.best_fitness > 0.0
    assert result.config_summary["activation_bits"] == 16
    config = genome_config(name)
    layouts = task_layouts("maze")
    champion = read_genome(tmp_path / "k2-hardmaze_seed0_champion.xml", layouts)
    assert_on_grid(champion, config)
    evaluator = hardmaze.K2MazeEvaluator(DecodeSettings.from_config(config), 0)
    assert evaluator(champion).fitness == pytest.approx(result.best_fitness, rel=1e-12)
    evaluator.close()


def test_the_option_works_on_the_retina_from_the_command_line(tmp_path, capsys):
    text = (CONFIG_DIR / "k2_retina.ini").read_text()
    lines = "genome_bits = 8\ngenome_step = 0.125\ngenome_rounding = stochastic\n"
    path = tmp_path / "retina_q8.ini"
    path.write_text(text.replace("decode ", lines + "decode ", 1))
    arguments = ["--seed", "1", "--generations", "2", "--population", "8"]
    code = retina.main([*arguments, "--config", str(path), "--output-dir", str(tmp_path)])
    assert code == 0 and "NOT SOLVED after 2 generations" in capsys.readouterr().out
    config = load_config(path).genome_config
    champion = read_genome(tmp_path / "k2-retina_seed1_champion.xml")
    assert_on_grid(champion, config)
