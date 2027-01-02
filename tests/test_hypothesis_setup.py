"""Verify Hypothesis is installed in the test environment with the hermetic conftest profile."""

import os
from pathlib import Path

import pytest
from hypothesis import settings
from hypothesis.configuration import storage_directory


def test_hermes_hypothesis_profile_is_hermetic(tmp_path_factory: pytest.TempPathFactory) -> None:
    assert settings.get_current_profile_name() == "hermes"
    active = settings()
    assert active.database is None
    assert active.deadline is None
    override = os.environ.get("HYPOTHESIS_STORAGE_DIRECTORY")
    expected = Path(override) if override else tmp_path_factory.getbasetemp() / "hypothesis"
    assert storage_directory().path.resolve() == expected.resolve()
