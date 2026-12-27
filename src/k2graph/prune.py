"""Which neurons of a decoded network can matter, and the network without the
rest.

An analysis tool: nothing here is used when genomes are scored.

A :class:`~k2graph.decode.K2Network` steps ``state' = unit(state @ weights +
current)``. A sensor does not write its neuron's state: its signal enters
``current`` through the sensor's row of ``input_weights``, so it reaches the
neurons that row is non-zero for. An output is the state of its neuron. Two
sweeps over the non-zero weights therefore give everything:

- ``driven``: the neurons a sensor signal can reach, forward from the targets
  of the sensor rows;
- ``reaches_output``: the output neurons and every neuron with a path to one,
  backward from the outputs;
- ``effective``: both, the neurons on some path from a sensor to an output.
  Self-loops and cycles on such paths are included.

A neuron that no sensor drives can still matter. A unit whose value at zero is
not zero (the maze's and dual task's sigmoid gives 0.5) makes such a neuron a
constant source, a bias, and through a cycle a clock of its own. So the
network that computes the same outputs keeps every neuron that reaches an
output when ``unit(0) != 0``, and only the effective ones when ``unit(0) == 0``
(the retina's unit), where an undriven neuron stays at zero for ever.
``effective`` is the stricter set either way, for counting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .decode import K2Network

__all__ = ["Pruned", "closure", "prune"]


def closure(adjacency: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """The seeds and everything reachable from them along ``adjacency[u, v]``
    (an edge from u to v), as a boolean mask. One sweep: each neuron's row is
    looked at once."""
    reached = np.array(seeds, dtype=bool)
    frontier = np.flatnonzero(reached)
    while frontier.size:
        found = adjacency[frontier].any(axis=0) & ~reached
        reached |= found
        frontier = np.flatnonzero(found)
    return reached


@dataclass
class Pruned:
    """The result of :func:`prune`.

    Attributes:
        network: The network with every weight into or out of a neuron
            outside ``kept`` set to zero. Neuron indices are unchanged, so
            positions computed for the original still apply. It gives the
            same outputs as the original.
        driven: Mask of the neurons a sensor signal can reach.
        reaches_output: Mask of the neurons with a path to an output neuron,
            the output neurons included.
        effective: ``driven & reaches_output``.
        kept: Mask of the neurons ``network`` keeps: the output neurons, and
            ``reaches_output`` if the unit is non-zero at zero, else
            ``effective``.
        constant_sources: True if ``unit(0) != 0``, so that undriven neurons
            act as constant sources and are kept when they reach an output.
        neurons, connections: Size of the original network (non-zero
            neuron-to-neuron weights).
        effective_neurons, effective_connections: Neurons in ``effective``
            and the non-zero weights between them.
        kept_neurons, kept_connections: The same for ``kept``.
    """

    network: K2Network
    driven: np.ndarray
    reaches_output: np.ndarray
    effective: np.ndarray
    kept: np.ndarray
    constant_sources: bool
    neurons: int
    connections: int
    effective_neurons: int
    effective_connections: int
    kept_neurons: int
    kept_connections: int

    def compact(self) -> tuple[K2Network, np.ndarray]:
        """The pruned network with the dropped neurons removed, and the
        original index of each neuron it has. Its outputs match the
        original's to rounding (the sums run over fewer terms)."""
        index = np.flatnonzero(self.kept)
        new = np.full(self.kept.size, -1)
        new[index] = np.arange(index.size)
        source = self.network
        network = K2Network(
            source.weights[np.ix_(index, index)],
            source.input_weights[:, index],
            new[source.output_neurons],
            activation=source.activation,
            steps=source.steps,
            activation_bits=source.activation_bits,
        )
        return network, index

    def summary(self) -> dict[str, int]:
        return {
            "neurons": self.neurons,
            "connections": self.connections,
            "effective_neurons": self.effective_neurons,
            "effective_connections": self.effective_connections,
            "kept_neurons": self.kept_neurons,
            "kept_connections": self.kept_connections,
        }


def prune(network: K2Network) -> Pruned:
    """Find the neurons of ``network`` that can affect an output and build
    the network without the others. Works on either decode."""
    edges = network.weights != 0.0
    count = edges.shape[0]
    sensed = (network.input_weights != 0.0).any(axis=0)
    read = np.zeros(count, dtype=bool)
    read[network.output_neurons] = True

    driven = closure(edges, sensed)
    reaches_output = closure(edges.T, read)
    effective = driven & reaches_output
    constant_sources = bool(np.any(network.activation(np.zeros(1)) != 0.0))
    kept = (reaches_output if constant_sources else effective) | read

    between = np.outer(kept, kept)
    pruned = K2Network(
        np.where(between, network.weights, 0.0),
        np.where(kept[None, :], network.input_weights, 0.0),
        network.output_neurons,
        activation=network.activation,
        steps=network.steps,
        activation_bits=network.activation_bits,
    )
    return Pruned(
        network=pruned,
        driven=driven,
        reaches_output=reaches_output,
        effective=effective,
        kept=kept,
        constant_sources=constant_sources,
        neurons=count,
        connections=int(edges.sum()),
        effective_neurons=int(effective.sum()),
        effective_connections=int(edges[np.ix_(effective, effective)].sum()),
        kept_neurons=int(kept.sum()),
        kept_connections=int(edges[np.ix_(kept, kept)].sum()),
    )
