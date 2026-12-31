"""A profile with auto-resume off and no report owed is ruled out without binding its runtime scope.

The pass runs every few seconds for every served profile, and binding a scope reads the profile's config, ``.env``,
secrets and terminal policy. The shortcut may only skip when the pass would certainly have done nothing.
"""
import types
from pathlib import Path

import pytest

from gateway import run, run_idle_gates
from gateway.run_auto_resume import _profile_pass
from hermes_cli.goals import manager as goals
from persistence.authority.subagents import SubagentState, SubagentWrite
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope


@pytest.fixture
def profile(tmp_path, monkeypatch):
    """One served profile with a real store: ``(home, handle)``."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    home = tmp_path / ".hermes" / "profiles" / "a"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    store = open_persistence(profile_scope(home=home), eager=True)
    store.sessions.create(NewSession(session_id="s1", source="cli"))
    monkeypatch.setattr(goals, "_DB_CACHE", {str(home): store})
    yield home, store
    store.close()


def entered_scope(home, monkeypatch) -> bool:
    entered = []
    scope = run._profile_runtime_scope
    monkeypatch.setattr(run, "_profile_runtime_scope", lambda h, *a: (entered.append(h), scope(h, *a))[1])
    _profile_pass(types.SimpleNamespace(), home, [])
    return bool(entered)


@pytest.mark.parametrize("config", ["{}\n", "delegation:\n  auto_resume: false\n"])
def test_an_idle_disabled_profile_is_skipped_without_its_scope(profile, monkeypatch, config):
    home, _store = profile
    (home / "config.yaml").write_text(config, encoding="utf-8")
    assert not entered_scope(home, monkeypatch)


@pytest.mark.parametrize("config, env", [
    ("delegation:\n  auto_resume: true\n", ""),
    ("delegation:\n  auto_resume: ${RESUME_STOPPED}\n", "RESUME_STOPPED=true\n"),
    ("delegation: [unterminated\n", ""),
])
def test_a_setting_that_is_not_plainly_off_gets_the_full_pass(profile, monkeypatch, config, env):
    home, _store = profile
    (home / "config.yaml").write_text(config, encoding="utf-8")
    (home / ".env").write_text(env, encoding="utf-8")
    assert entered_scope(home, monkeypatch)


def test_an_owed_report_gets_the_full_pass(profile, monkeypatch):
    home, store = profile
    owed = SubagentWrite(state=SubagentState.RESUMABLE, pinned=True, stop_cause=None, owner_pid=4242,
                         owner_started_at=1, document={"goal": "g", "auto_promised": True}, expires_at=None)
    assert store.coordination.put_subagent(subagent_id="sa1", write=owed, expected=None)
    assert entered_scope(home, monkeypatch)


def test_an_unavailable_store_handle_gets_the_full_pass(profile, monkeypatch):
    home, _store = profile
    monkeypatch.setattr(run_idle_gates, "_profile_session_db_probe", lambda _home: None)
    assert entered_scope(home, monkeypatch)
