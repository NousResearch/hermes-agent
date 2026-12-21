"""``reload.all`` on the shared owner (``/reload``, #159205): the classic CLI (rewired), Ink and
Desktop send ``/reload`` to the gateway that runs the session. Consent first; refused while the
session's turn runs; otherwise the owner's own verbs in the ``/reload`` order: ``.env`` → plugins →
MCP servers → skills, with one model note waiting in the session's one-shot slot."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import hermes_yaml as yaml
from tests.gateway.test_session_resume_config_refresh import _call, _connect, _home, _owner_authority


@pytest.fixture
def steps(monkeypatch):
    order = []

    def record(name, result):
        return lambda *a, **k: order.append(name) or result

    monkeypatch.setattr("hermes_cli.config.reload_env", record("env", 2))
    monkeypatch.setattr(
        "hermes_cli.plugins_activation.rediscover_plugins",
        record("plugins", {"loaded": ["probe"], "changed": ["probe"]}),
    )
    monkeypatch.setattr(
        "agent.skill_commands.reload_skills",
        record("skills", {"added": [{"name": "fresh", "description": "d"}], "removed": [], "total": 3}),
    )
    return order


async def _owner(tmp_path, monkeypatch, order):
    home = _home(monkeypatch)
    monkeypatch.setattr("gateway.session_policy.launch_key", lambda authority, policy: None)
    store, authority = await _owner_authority(home)
    authority.runner.config = SimpleNamespace(multiplex_profiles=False)
    monkeypatch.setattr("tools.mcp.manager.retry_mcp_connections_now", lambda: None)
    monkeypatch.setattr("tools.mcp.manager.reconcile_mcp_servers_with_config", lambda: order.append("mcp") or {})
    monkeypatch.setattr("tools.mcp.manager.mcp_reload_outcome", lambda: ([], []))
    monkeypatch.setattr("tools.mcp.runtime.wake_disconnected_mcp_servers", lambda: None)
    authority.runner._mcp_reload_refresh_cached_agents = lambda multiplex, profile: order.append("publish")
    owner = _connect(authority)
    sid = (await _call(owner, "session.create", request_id="r", source="cli", cwd=str(tmp_path)))["session_id"]
    return home, store, authority, owner, sid


@pytest.mark.asyncio
async def test_reload_all_asks_then_reloads_every_step_in_order(tmp_path, monkeypatch, steps):
    home, store, authority, owner, sid = await _owner(tmp_path, monkeypatch, steps)
    try:
        asked = await _call(owner, "reload.all", session_id=sid)
        assert asked["status"] == "confirm_required" and "/reload now" in asked["message"], asked
        assert steps == []
        cancelled = await _call(owner, "reload.all", session_id=sid, answer="cancel")
        assert cancelled["status"] == "cancelled" and steps == []
        usage = await _call(owner, "reload.all", session_id=sid, answer="bogus")
        assert usage["status"] == "cancelled" and "/reload [env|" in usage["message"] and steps == []
        result = await _call(owner, "reload.all", session_id=sid, answer="now")
        assert result["status"] == "reloaded", result
        assert steps == ["env", "plugins", "mcp", "publish", "skills"]
        report = result["report"]
        assert report["env_updated"] == 2 and report["plugins"]["changed"] == ["probe"]
        assert "changed: probe" in result["output"] and "added: fresh" in result["output"]
        note = authority.runner._pending_skills_reload_notes[authority.sessions[sid].route]
        assert "fresh" in note and "probe" in note
        assert "mcp_reload_confirm" not in (home / "config.yaml").read_text()
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_reload_all_always_turns_the_gate_off(tmp_path, monkeypatch, steps):
    home, store, _authority, owner, sid = await _owner(tmp_path, monkeypatch, steps)
    try:
        res = await _call(owner, "reload.all", session_id=sid, answer="always")
        assert res["status"] == "reloaded" and res.get("opted_out") is True
        assert yaml.safe_load((home / "config.yaml").read_text())["approvals"]["mcp_reload_confirm"] is False
        steps.clear()
        assert (await _call(owner, "reload.all", session_id=sid))["status"] == "reloaded"
        assert steps[0] == "env"
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_reload_all_is_refused_while_the_session_runs_a_turn(tmp_path, monkeypatch, steps):
    _home_dir, store, authority, owner, sid = await _owner(tmp_path, monkeypatch, steps)
    try:
        authority.runner._running_agents = {authority.sessions[sid].route: object()}
        result = await _call(owner, "reload.all", session_id=sid, confirm=True)
        assert result["status"] == "busy" and "nothing was reloaded" in result["message"]
        assert steps == []
    finally:
        await owner.close()
        store.close_all_db_handles()
