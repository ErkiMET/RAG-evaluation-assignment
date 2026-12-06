"""Shared pytest fixtures. Tests are offline: no real endpoint or judge calls."""
import json
import pathlib

import pytest

FIXTURES = pathlib.Path(__file__).parent / "fixtures"


@pytest.fixture
def fixture_json():
    """Load a recorded endpoint response body from tests/fixtures/."""

    def _load(name: str):
        return json.loads((FIXTURES / name).read_text(encoding="utf-8"))

    return _load
