"""Shared pytest fixtures for the stance test suite."""

from pathlib import Path

import pytest

from stance.config import Config, load_config


@pytest.fixture
def default_config_path() -> Path:
    """Path to the project's default YAML config."""
    return Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


@pytest.fixture
def cfg(default_config_path: Path) -> Config:
    """A freshly loaded default config (function-scoped so tests stay isolated)."""
    return load_config(default_config_path)
