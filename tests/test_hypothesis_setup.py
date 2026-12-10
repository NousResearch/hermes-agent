"""Verify Hypothesis is installed in the test environment with the hermetic conftest profile."""

from __future__ import annotations

from pathlib import Path

from hypothesis import given, settings, strategies as st
from hypothesis.configuration import storage_directory

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_hermes_hypothesis_profile_is_hermetic() -> None:
    active = settings()
    assert active.database is None
    assert active.deadline is None
    assert not storage_directory().path.resolve().is_relative_to(_REPO_ROOT)


@given(text=st.text(max_size=64))
def test_hypothesis_runs_without_creating_repo_storage(text: str) -> None:
    assert text.encode("utf-8").decode("utf-8") == text
    assert not (_REPO_ROOT / ".hypothesis").exists()
