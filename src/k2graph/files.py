"""Genome and population files, in the format of the C# implementation.

The C# drivers (``agents_k2.exe``, ``retina_k2.exe``) save a champion as a
``k2-genome`` document and a population as a ``k2-population`` document: the
generation, the innovation registry and every genome in population order.
The functions here read both, so a genome evolved in C# can be decoded in
Python, and write the same format, which is what the Python experiments save
their champions in.

::

    <k2-genome id="7" species="0" fitness="1.5" axis="16" shape="2" layout="xyyyxyxy">
      <nodes><node id="1">256 numbers, row-major</node>...</nodes>
      <links><link innovation="1" parent="1" child="2" cell="37" weight="1" />...</links>
    </k2-genome>

``shape`` is the index of the genome's founder shape and ``layout`` the level
strings of that shape's layout joined (:attr:`k2graph.layout.K2Layout.axes`).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .genome import K2Genome, K2InnovationRegistry, K2Link
from .layout import K2Layout

__all__ = ["read_genome", "read_population", "write_genome"]


def _genome(element: ET.Element, layouts: Sequence[K2Layout] | None) -> K2Genome:
    axis = int(element.get("axis"))
    genome = K2Genome(int(element.get("id")))
    genome.fitness = float(element.get("fitness"))
    genome.shape = int(element.get("shape"))
    if layouts is not None and not (
        0 <= genome.shape < len(layouts)
        and layouts[genome.shape].axes == element.get("layout")
        and layouts[genome.shape].axis_size == axis
    ):
        raise ValueError("the genome's layout is not one of the layouts given")
    for node in element.find("nodes"):
        values = np.array(node.text.split(), dtype=float)
        if values.size != axis * axis:
            raise ValueError("a node matrix has the wrong size")
        genome.nodes[int(node.get("id"))] = values.reshape(axis, axis)
    for link in element.find("links"):
        gene = K2Link(
            int(link.get("innovation")),
            int(link.get("parent")),
            int(link.get("child")),
            int(link.get("cell")),
            float(link.get("weight")),
        )
        if gene.parent not in genome.nodes or gene.child not in genome.nodes:
            raise ValueError(f"link {gene.innovation} joins a node the genome does not have")
        genome.links[gene.innovation] = gene
    return genome


def read_genome(path: str | Path, layouts: Sequence[K2Layout] | None = None) -> K2Genome:
    """Load a ``k2-genome`` file.

    The genome's ``shape`` and ``fitness`` are set from the file. With
    ``layouts`` (the task's, one per founder shape) the saved layout is
    checked against the one the genome will be decoded with.
    """
    root = ET.parse(path).getroot()
    if root.tag != "k2-genome":
        raise ValueError(f"{path}: not a k2-genome document")
    return _genome(root, layouts)


def read_population(
    path: str | Path, layouts: Sequence[K2Layout] | None = None
) -> tuple[list[K2Genome], K2InnovationRegistry, int]:
    """Load a ``k2-population`` file.

    Returns:
        The genomes in population order, the run's innovation registry (set
        it as a genome config's ``registry`` to mutate the genomes further
        with consistent numbers), and the generation.
    """
    root = ET.parse(path).getroot()
    if root.tag != "k2-population":
        raise ValueError(f"{path}: not a k2-population document")
    registry = K2InnovationRegistry()
    saved = root.find("registry")
    for node in saved.findall("node"):
        if registry.node_id(int(node.get("cell")), int(node.get("parent"))) != int(node.get("id")):
            raise ValueError("the registry's node ids are not in order")
    for link in saved.findall("link"):
        key = (int(link.get("cell")), int(link.get("parent")), int(link.get("child")))
        if registry.link_innovation(*key) != int(link.get("innovation")):
            raise ValueError("the registry's link innovations are not in order")
    genomes = [_genome(element, layouts) for element in root.findall("k2-genome")]
    return genomes, registry, int(root.get("generation"))


def write_genome(
    genome: K2Genome, path: str | Path, layouts: Sequence[K2Layout], species: int = 0
) -> None:
    """Save a genome as a ``k2-genome`` file.

    ``layouts`` are the task's, one per founder shape.
    Nodes are written in id order and links in innovation order, numbers with
    ``repr`` (the shortest text that reads back to the same float).
    """
    axis = next(iter(genome.nodes.values())).shape[0]
    root = ET.Element(
        "k2-genome",
        id=str(genome.key),
        species=str(species),
        fitness=repr(float(genome.fitness or 0.0)),
        axis=str(axis),
        shape=str(genome.shape),
        layout=layouts[genome.shape].axes,
    )
    nodes = ET.SubElement(root, "nodes")
    for node_id in sorted(genome.nodes):
        node = ET.SubElement(nodes, "node", id=str(node_id))
        node.text = " ".join(repr(float(v)) for v in genome.nodes[node_id].flat)
    links = ET.SubElement(root, "links")
    for innovation in sorted(genome.links):
        link = genome.links[innovation]
        ET.SubElement(
            links,
            "link",
            innovation=str(link.innovation),
            parent=str(link.parent),
            child=str(link.child),
            cell=str(link.cell),
            weight=repr(float(link.weight)),
        )
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="unicode")
