"""Weight quantization and the quantized network path."""

import numpy as np
import pytest
from helpers import mutated

from k2graph.decode import compose_leaves, decode
from k2graph.quantize import quantize_rtn


def weights(seed=0, shape=(32, 32)):
    return np.random.default_rng(seed).normal(size=shape)


@pytest.mark.parametrize("bits", [2, 4, 8, 16])
@pytest.mark.parametrize("scale_per", ["tensor", "neuron"])
def test_round_trip_is_within_half_a_step(bits, scale_per):
    w = weights()
    codes, scale = quantize_rtn(w, bits, scale_per=scale_per)
    top = (1 << (bits - 1)) - 1
    assert codes.dtype == np.int32 and codes.shape == w.shape
    assert codes.min() >= -top and codes.max() <= top
    assert np.all(np.abs(codes * scale - w) <= scale / 2 + 1e-15)
    # The largest magnitude lands on the top code.
    assert np.abs(codes).max() == top


def test_weights_on_the_grid_round_trip_exactly():
    rng = np.random.default_rng(1)
    codes = rng.integers(-7, 8, size=(16, 16))
    codes[0, 0] = 7
    w = codes * 0.25
    back, scale = quantize_rtn(w, 4)
    assert np.array_equal(back, codes)
    assert np.array_equal(back * scale, w)
    # Quantizing a quantized matrix changes nothing.
    again, scale2 = quantize_rtn(back * scale, 4)
    assert np.array_equal(again, back) and np.array_equal(scale2, scale)


def test_ternary_and_per_neuron_scale():
    w = weights(2)
    w[:, 3] *= 1e-3  # a neuron with small incoming weights
    codes, scale = quantize_rtn(w, 2)
    assert set(np.unique(codes)) <= {-1, 0, 1}
    assert scale.shape == (1, 1)
    assert not codes[:, 3].any()  # rounded away under one scale
    codes, scale = quantize_rtn(w, 2, scale_per="neuron")
    assert scale.shape == (1, 32)
    assert codes[:, 3].any()


def test_zero_matrix_and_bad_arguments():
    codes, scale = quantize_rtn(np.zeros((4, 4)), 8)
    assert not codes.any() and np.all(np.isfinite(scale))
    with pytest.raises(ValueError):
        quantize_rtn(weights(), 1)
    with pytest.raises(ValueError):
        quantize_rtn(weights(), 8, scale_per="row")


def outputs(network, ticks=6):
    rng = np.random.default_rng(0)
    network.reset()
    return np.array([network.activate(rng.random(9)) for _ in range(ticks)])


def test_quantized_network_runs_on_the_rounded_pattern(maze_config, maze_layouts):
    genome = next(g for g in (mutated(maze_config, s, 80) for s in range(20)) if g.links)
    untouched = {n: m.copy() for n, m in genome.nodes.items()}
    leaves = compose_leaves(genome)
    assert leaves.depth == 1
    share = np.array([16.0 ** (1 - len(d)) for d in leaves.digits])
    exact = decode(genome, maze_layouts, steps=2)
    for bits in (16, 8, 4, 2):
        network = decode(genome, maze_layouts, steps=2, weight_bits=bits)
        codes, scale = quantize_rtn(leaves.pattern, bits)
        assert np.array_equal(network.weights, share[:, None] * (codes * scale))
        assert len(np.unique(codes)) <= 2**bits - 1
    assert all(np.array_equal(genome.nodes[n], m) for n, m in untouched.items())
    fine = decode(genome, maze_layouts, steps=2, weight_bits=16)
    assert np.allclose(outputs(fine), outputs(exact), atol=1e-2)
    assert not np.array_equal(fine.weights, exact.weights)


def test_quantized_strategies_agree(maze_config, maze_layouts):
    checked = 0
    for seed in range(12):
        genome = mutated(maze_config, seed, mutations=60)
        if genome.longest_path() != 1:
            continue
        checked += 1
        for scale in ("tensor", "neuron"):
            kwargs = {"steps": 2, "weight_bits": 4, "weight_scale": scale, "activation_bits": 8}
            adaptive = decode(genome, maze_layouts, strategy="adaptive", **kwargs)
            grid = decode(genome, maze_layouts, strategy="grid", **kwargs)
            assert adaptive.neurons < grid.neurons
            # Fixed-point states absorb the summation-order difference.
            assert np.array_equal(outputs(adaptive), outputs(grid))
    assert checked >= 3


def test_activation_bits_hold_states_in_fixed_point(maze_config, maze_layouts):
    genome = mutated(maze_config, seed=6, mutations=80)
    network = decode(genome, maze_layouts, steps=2, activation_bits=4)
    out = outputs(network)
    assert np.allclose(out * 15, np.rint(out * 15), atol=1e-12)
