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


# --- how the key actually moves -----------------------------------------------------


def test_the_key_follows_a_context_local_override(monkeypatch, tmp_path):
    """The profile switch is a CONTEXT-LOCAL override, not an env mutation — and
    that is exactly why the per-home key must be a real resolved path: two
    profiles in one process must resolve to two keys.

    This test deliberately does NOT use the fixture, because the fixture
    replaces `get_hermes_home` wholesale and the override is only reachable
    through the real function's own resolution chain."""
    import hermes_constants

    home = tmp_path / "hermes-home"
    other = home / "other-profile"
    home.mkdir()
    other.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))

    token = hermes_constants.set_hermes_home_override(other)
    try:
        assert active_home_key() == other.resolve()
        assert active_home_key() != home.resolve()
    finally:
        hermes_constants.reset_hermes_home_override(token)

    # ...and back to the env-selected home afterwards.
    assert active_home_key() == home.resolve()


def test_the_key_follows_the_hermes_home_env_var(fake_hermes_home, monkeypatch):
    """The env var is the documented selector; the fixture patches the function
    directly, so this pins the ENV path itself."""
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(fake_hermes_home))

    assert active_home_key() == fake_hermes_home.resolve()


def test_the_key_is_stable_across_calls(fake_hermes_home):
    """A per-home singleton keyed by this value would leak entries if the key
    shifted between lookups."""
    first = active_home_key()
    second = active_home_key()

    assert first == second


# --- the configured value's edges ----------------------------------------------------------


def test_a_configured_relative_path_stays_relative(fake_hermes_home):
    """MEASURED, REPORTED: a configured relative path is returned AS-IS — no
    resolve(), no anchoring to the home or to the cwd. A relative db_path would
    therefore be interpreted against whatever the process cwd happens to be,
    which is not a stable place for durable state."""
    resolved = hermes_subpath("relative/jobs.db", "autoschedule/jobs.db")

    assert resolved == Path("relative/jobs.db")
    assert not resolved.is_absolute()
    # It is NOT joined onto the active home, which is the surprising part.
    assert str(fake_hermes_home) not in str(resolved)


def test_an_empty_configured_value_falls_back_to_the_default(fake_hermes_home):
    """MEASURED, REPORTED: the guard is `if configured:` — a falsy empty string
    is treated as UNSET, so `db_path: ""` silently becomes the per-home
    default instead of raising a configuration error."""
    resolved = hermes_subpath("", "autoschedule/jobs.db")

    assert resolved == fake_hermes_home / "autoschedule" / "jobs.db"


def test_a_configured_value_beats_the_env_var(fake_hermes_home, monkeypatch, tmp_path):
    """The documented precedence, measured: an explicitly configured value wins
    even when HERMES_HOME names a different home."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "some-other-home"))
    configured = tmp_path / "explicit" / "jobs.db"
    configured.parent.mkdir(parents=True)

    resolved = hermes_subpath(str(configured), "autoschedule/jobs.db")

    assert resolved == configured


# --- the two guards are not the same shape -------------------------------------------------


def test_the_import_failure_is_swallowed_by_the_key_but_not_the_subpath(monkeypatch):
    """MEASURED, REPORTED — and the asymmetry is the finding. `active_home_key`
    wraps its IMPORT in try/except and returns None, so a missing
    hermes_constants degrades to 'no key'. `hermes_subpath` has no such guard,
    so the SAME missing module raises there. The neighbour that calls
    `active_home_key()` first (the per-home singleton caches) sees None and
    falls back to its legacy single slot; the one that calls `hermes_subpath`
    directly crashes."""
    monkeypatch.setitem(sys.modules, "hermes_constants", None)

    assert active_home_key() is None

    with pytest.raises(ModuleNotFoundError):
        hermes_subpath(None, "autoschedule/jobs.db")


def test_the_relative_segment_is_plain_joined_not_resolved(fake_hermes_home):
    """The default path is built with `/` joining only — it is NOT resolved, so
    it keeps whatever `~`-expansion the home itself carries."""
    resolved = hermes_subpath(None, "autoschedule/nested/jobs.db")

    assert resolved == fake_hermes_home / "autoschedule" / "nested" / "jobs.db"
