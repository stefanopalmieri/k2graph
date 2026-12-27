"""Shared fixtures: the shipped configs, the tasks' layouts and the data files."""

from pathlib import Path

import pytest
from helpers import task_layouts

from k2graph.experiments._common import load_config

DATA = Path(__file__).parent / "data"


@pytest.fixture
def data() -> Path:
    return DATA


@pytest.fixture
def maze_config():
    """A fresh [K2Genome] config of the maze (and the dual task)."""
    return load_config("k2_hardmaze").genome_config


@pytest.fixture
def retina_config():
    return load_config("k2_retina").genome_config


@pytest.fixture
def maze_layouts():
    return task_layouts("maze")


@pytest.fixture
def retina_layouts():
    return task_layouts("retina")
