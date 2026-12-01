"""The per-home path resolution — the foundation of every state path in the
package. The 49% line-coverage baseline showed this at 38%: a resolved home,
an explicit override, a ~-configured value, and the pathological
unresolvable-home case. All of them are multiplexed-host correctness.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from autoschedule.paths import active_home_key, hermes_subpath


@pytest.fixture
def fake_hermes_home(monkeypatch, tmp_path):
    """Point hermes_constants' home resolution at a temp dir."""
    home = tmp_path / "hermes-home"
    home.mkdir()
    import hermes_constants

    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: str(home))
    return home


def test_subpath_resolves_against_the_active_home(fake_hermes_home):
    resolved = hermes_subpath(None, "autoschedule/jobs.db")
    assert resolved == fake_hermes_home / "autoschedule/jobs.db"


def test_subpath_honors_an_explicit_configured_value(fake_hermes_home):
    configured = hermes_subpath("/tmp/custom-queue.db", "autoschedule/jobs.db")
    assert configured == Path("/tmp/custom-queue.db")
    # The active home must NOT leak into an explicit override.
    assert str(fake_hermes_home) not in str(configured)


def test_subpath_expands_a_tilde_configured_value(fake_hermes_home):
    resolved = hermes_subpath("~/queue.db", "autoschedule/jobs.db")
    assert resolved == Path.home() / "queue.db"
    assert "~" not in str(resolved)


def test_active_home_key_is_the_resolved_home(fake_hermes_home):
    key = active_home_key()
    assert key is not None
    assert key == fake_hermes_home.resolve()


def test_active_home_key_is_none_when_the_home_is_unresolvable(monkeypatch):
    """The pathological case: the plugins-style fallback to a single global."""
    import hermes_constants

    monkeypatch.setattr(
        hermes_constants,
        "get_hermes_home",
        lambda: (_ for _ in ()).throw(RuntimeError("no home")),
    )
    assert active_home_key() is None


def test_subpath_raises_when_unconfigured_and_home_unresolvable(monkeypatch):
    """Fail closed: guessing a path silently would write to the wrong home."""
    import hermes_constants

    monkeypatch.setattr(
        hermes_constants,
        "get_hermes_home",
        lambda: (_ for _ in ()).throw(RuntimeError("no home")),
    )
    with pytest.raises(Exception):
        hermes_subpath(None, "autoschedule/jobs.db")
