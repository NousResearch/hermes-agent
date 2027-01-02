"""evidence-share plugin: a parent shares two redacted test results with its reviewer subagent, revocably.

Synthetic only: the subagent registry holds stand-in child records (the same shape ``child_run`` registers); the
plugin is loaded by the real ``PluginManager`` from a scratch HERMES_HOME and called through ``registry.dispatch``
with the runtime identity kwargs the tool executor injects.
"""

import json
import types

import pytest

from agent.subagents import registry as subreg
from tools.registry import registry


def _enable(home, names):
    import hermes_yaml as yaml
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": list(names)}}))
    from hermes_cli import plugins as pmod
    mgr = pmod.PluginManager()
    mgr.discover_and_load()
    return mgr


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / ".hermes"
    h.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(h))
    yield h
    for name in ("evidence_share", "evidence_read"):
        registry.deregister(name)


def _child(sid, owner):
    agent = types.SimpleNamespace(session_id=f"sess-{sid}")
    subreg._register_subagent({"subagent_id": sid, "agent": agent, "owner_agent_session_id": owner})


def _call(name, args, **ids):
    return json.loads(registry.dispatch(name, args, **ids))


def test_not_enabled_registers_nothing(home):
    mgr = _enable(home, [])
    assert not mgr._plugins["evidence-share"].enabled
    assert registry.get_entry("evidence_share") is None and registry.get_entry("evidence_read") is None


def test_reviewer_reads_only_granted_results_until_revoked(home, tmp_path, monkeypatch):
    mgr = _enable(home, ["evidence-share"])
    assert mgr._plugins["evidence-share"].enabled
    parent = {"session_id": "parent-1", "task_id": "parent-task"}
    _child("sa-reviewer", "parent-1")
    _child("sa-sibling", "parent-1")
    _child("sa-foreign", "other-parent")
    try:
        secret = "sk-ant-api03-" + "Z" * 40
        granted = _call("evidence_share", {"action": "grant", "subagent_id": "sa-reviewer", "records": [
            {"label": "test_login", "text": "PASSED tests/test_login.py::test_ok"},
            {"label": "test_api", "text": f"FAILED tests/test_api.py token={secret}"},
        ]}, **parent)
        assert granted["labels"] == ["test_login", "test_api"]
        # A conversation cannot grant to a child outside its spawn tree.
        assert "error" in _call("evidence_share", {"action": "grant", "subagent_id": "sa-foreign",
                                                   "records": [{"label": "x", "text": "y"}]}, **parent)

        got = _call("evidence_read", {}, task_id="sa-reviewer", session_id="sess-sa-reviewer")
        assert got["labels"] == ["test_login", "test_api"]
        blob = json.dumps(got)
        assert "PASSED tests/test_login.py" in blob and secret not in blob  # redacted before storage

        # Nobody else reads it: a sibling, another conversation's child, the parent itself.
        for tid in ("sa-sibling", "sa-foreign", "parent-task", ""):
            assert "error" in _call("evidence_read", {}, task_id=tid, session_id="x")

        # Another profile does not see it, even through the handler itself (past the registry's profile scope).
        read_handler = registry.get_entry("evidence_read").handler
        other = tmp_path / "other-profile"
        other.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(other))
        assert "error" in json.loads(read_handler({}, task_id="sa-reviewer"))
        monkeypatch.setenv("HERMES_HOME", str(home))
        assert "records" in json.loads(read_handler({}, task_id="sa-reviewer"))
        assert "records" in _call("evidence_read", {"label": "test_api"}, task_id="sa-reviewer")

        # Only the granting conversation may revoke; revocation blocks every later read.
        assert "error" in _call("evidence_share", {"action": "revoke", "grant_id": granted["grant_id"]},
                                session_id="sess-sa-reviewer", task_id="sa-reviewer")
        assert _call("evidence_share", {"action": "revoke", "grant_id": granted["grant_id"]},
                     **parent)["status"] == "revoked"
        assert "error" in _call("evidence_read", {}, task_id="sa-reviewer")
        assert "error" in _call("evidence_read", {"label": "test_login"}, task_id="sa-reviewer")

        # A finished child reads nothing even from an unrevoked grant.
        _call("evidence_share", {"action": "grant", "subagent_id": "sa-reviewer",
                                 "records": [{"label": "again", "text": "PASSED"}]}, **parent)
        subreg._unregister_subagent("sa-reviewer")
        assert "error" in _call("evidence_read", {}, task_id="sa-reviewer")
    finally:
        for sid in ("sa-reviewer", "sa-sibling", "sa-foreign"):
            subreg._unregister_subagent(sid)
