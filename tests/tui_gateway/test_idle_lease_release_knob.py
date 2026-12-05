"""HERMES_TUI_IDLE_LEASE_RELEASE_S tunes how long an idle Desktop chat keeps its lease; the default stays 600 s."""

from __future__ import annotations

import importlib

import pytest

from tui_gateway import session_reaper


def _reload(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("HERMES_TUI_IDLE_LEASE_RELEASE_S", raising=False)
    else:
        monkeypatch.setenv("HERMES_TUI_IDLE_LEASE_RELEASE_S", value)
    return importlib.reload(session_reaper)._IDLE_LEASE_RELEASE_S


@pytest.fixture(autouse=True)
def _restore(monkeypatch):
    yield
    monkeypatch.delenv("HERMES_TUI_IDLE_LEASE_RELEASE_S", raising=False)
    importlib.reload(session_reaper)


@pytest.mark.parametrize(
    "raw, expected",
    [(None, 600.0), ("", 600.0), ("0", 0.0), ("30", 30.0), ("-5", 0.0), ("2s", 600.0)],
)
def test_idle_lease_release_env(monkeypatch, raw, expected):
    assert _reload(monkeypatch, raw) == expected

