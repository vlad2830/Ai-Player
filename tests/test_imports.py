"""Smoke tests: every module imports and compiles (catches syntax errors early)."""

import importlib

import pytest

MODULES = [
    "app.capture.format",
    "app.capture.screen",
    "app.capture.input_events",
    "app.capture.recorder",
    "app.main",
]


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module: str) -> None:
    """Each module imports without errors."""
    importlib.import_module(module)
