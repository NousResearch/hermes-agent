"""Regression for #169029: ``/reasoning full`` and ``/reasoning clamp`` must be accepted on the
canonical gateway path (``gateway/session_tui_config.py::_set_command_setting``).

Before the fix, the validation guard only allowed ``show/on/hide/off`` (display toggles), ``reset``,
and effort levels, so ``full``/``clamp`` always raised ``invalid_params`` — even though the Desktop's
own command description advertised them, and both the Ink CLI and the TUI sidecar accepted them.
"""
from types import SimpleNamespace

import asyncio

import pytest
import hermes_yaml as yaml
from persistence.core.errors import AuthorityRefusal

from gateway.session_tui_config import _set_command_setting


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def home(tmp_path):
    h = tmp_path / "home"
    h.mkdir()
    (h / "config.yaml").write_text("display: {}\n")
    return h


def _make_connection(home):
    runner = SimpleNamespace(_apply_reasoning_selection=lambda *a, **kw: "ok")
    authority = SimpleNamespace(
        profile_id=str(home),
        authorize=lambda *a: None,
        runner=runner,
        sessions={"s": SimpleNamespace(route="s")},
    )
    actor = SimpleNamespace(subject="owner", capabilities={"session:control"})
    return SimpleNamespace(authority=authority, actor=actor)


def _run(home, value, scope="session", monkeypatch=None):
    """Call ``_set_command_setting`` with the given value and return its result."""
    connection = _make_connection(home)
    params = {"session_id": "s", "key": "reasoning", "value": value, "scope": scope}

    # Stub out the parts that touch the live gateway runner / session mutations.
    import gateway.session_tui_config as _mod
    import gateway.session_setting_commands as _ssc

    _orig_authorize = _mod._authorize_write
    _mod._authorize_write = lambda *a: None

    async def _noop_commit(*a, **kw):
        pass

    _orig_commit = _ssc.commit_reasoning_command
    _ssc.commit_reasoning_command = _noop_commit

    try:
        return asyncio.run(_set_command_setting(connection, SimpleNamespace(session_id="s"), params))
    finally:
        _mod._authorize_write = _orig_authorize
        _ssc.commit_reasoning_command = _orig_commit


# ---------------------------------------------------------------------------
# Acceptance: full / clamp family writes display.reasoning_full
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("value", "expected_field_value", "expected_reported"), [
    ("full",     True,  "full"),
    ("all",      True,  "full"),
    ("clamp",    False, "clamp"),
    ("collapse", False, "clamp"),
    ("short",    False, "clamp"),
])
def test_reasoning_full_words_accepted_and_write_config(home, value, expected_field_value, expected_reported):
    """Each alias writes ``display.reasoning_full`` to config.yaml and reports the canonical word."""
    result = _run(home, value)
    assert result == {"key": "reasoning", "value": expected_reported, "scope": "session"}
    cfg = yaml.safe_load((home / "config.yaml").read_text())
    assert cfg["display"]["reasoning_full"] == expected_field_value


def test_reasoning_full_scope_global_accepted(home):
    """The global scope does not change the semantics for display-only words."""
    result = _run(home, "full", scope="global")
    assert result["value"] == "full"
    cfg = yaml.safe_load((home / "config.yaml").read_text())
    assert cfg["display"]["reasoning_full"] is True


# ---------------------------------------------------------------------------
# Idempotency: writing the same value twice leaves config.yaml consistent
# ---------------------------------------------------------------------------

def test_reasoning_full_idempotent(home):
    _run(home, "full")
    _run(home, "full")
    cfg = yaml.safe_load((home / "config.yaml").read_text())
    assert cfg["display"]["reasoning_full"] is True


def test_reasoning_full_round_trip(home):
    """full then clamp toggles the flag correctly."""
    _run(home, "full")
    assert yaml.safe_load((home / "config.yaml").read_text())["display"]["reasoning_full"] is True
    _run(home, "clamp")
    assert yaml.safe_load((home / "config.yaml").read_text())["display"]["reasoning_full"] is False


# ---------------------------------------------------------------------------
# Managed-scope: a pinned display.reasoning_full is refused like any other leaf
# ---------------------------------------------------------------------------

def test_reasoning_full_managed_key_refused(tmp_path):
    """A managed scope that pins ``display.reasoning_full`` blocks the write."""
    from hermes_cli import managed_scope
    home, managed = tmp_path / "home", tmp_path / "managed"
    home.mkdir(), managed.mkdir()
    (managed / "config.yaml").write_text("display:\n  reasoning_full: false\n")
    (home / "config.yaml").write_text("display: {}\n")
    import os
    old = os.environ.get("HERMES_MANAGED_DIR")
    os.environ["HERMES_MANAGED_DIR"] = str(managed)
    managed_scope.invalidate_managed_cache()
    try:
        with pytest.raises(AuthorityRefusal) as exc:
            _run(home, "full")
        assert exc.value.reason == "permission_denied"
        assert exc.value.field == "display.reasoning_full"
        # config.yaml must be unchanged
        assert yaml.safe_load((home / "config.yaml").read_text()) == {"display": {}}
    finally:
        if old is None:
            del os.environ["HERMES_MANAGED_DIR"]
        else:
            os.environ["HERMES_MANAGED_DIR"] = old
        managed_scope.invalidate_managed_cache()


# ---------------------------------------------------------------------------
# The previously broken values still fail
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad", ["unknown", "xlevel", "partial", ""])
def test_unknown_reasoning_values_still_refused(home, bad):
    with pytest.raises(AuthorityRefusal) as exc:
        _run(home, bad)
    assert exc.value.reason == "invalid_params"
