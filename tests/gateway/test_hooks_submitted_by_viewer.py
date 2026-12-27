"""The ``agent:start`` hook context tells viewer-takeover submits from other turns.

A dashboard/desktop ``prompt.submit`` into a messaging-bound session runs through the
session's platform route, so the hook context's ``platform``/``chat_id`` are identical to
the chat client's own message — hooks cannot tell the two apart without reading
``session_admissions``. ``submitted_by_viewer`` carries the admission drain's verdict
(``session_operator.is_viewer_input``, surfaced through the ``viewer_turn`` context var).

The turns run through the real FIFO drain (``execute_admission``), like the sibling
whole-script-gate test; ``GatewayRunner._run_agent`` is stubbed so no model is called.
"""
import pytest

from tests.waiting import async_wait_until


@pytest.mark.asyncio
async def test_agent_start_context_marks_viewer_submits(tmp_path, monkeypatch):
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_automation import admit_route_wake
    from gateway.session_contract import SessionActor, Submission
    from gateway.session_local import create_local_session

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for name in ("HERMES_INTERACTIVE", "HERMES_GATEWAY_SESSION", "HERMES_CRON_SESSION"):
        monkeypatch.delenv(name, raising=False)
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="owner")

    captured = []

    async def spy(event_type, context):
        if event_type == "agent:start":
            captured.append(dict(context))
        return []

    monkeypatch.setattr(runner.hooks, "emit", spy)

    async def fake_run_agent(**_kwargs):
        return {"final_response": "ok"}

    monkeypatch.setattr(runner, "_run_agent", fake_run_agent)

    viewer = SessionActor("test-owner", "default", frozenset(
        {"session:create", "session:submit", "session:read", "session:approve"}), "viewer")
    ref = create_local_session(authority, viewer, dict(request_id="cli", source="cli", model="fixture",
                                                       toolsets=[]))
    live = authority.sessions[ref.session_id]
    await authority.attach(viewer, ref)
    entry = runner.session_store.lookup_by_session_key(live.route)
    adapter = runner._adapter_for_source(live.source)

    # 1. The viewer's own prompt (a takeover submit): flagged.
    await authority.submit(viewer, Submission("typed", ref, {"text": "typed by the viewer"}, "queue"))
    await async_wait_until(lambda: len(captured) >= 1, timeout=10, what="the viewer submit's hook")
    assert captured[-1]["message"] == "typed by the viewer"
    assert captured[-1]["submitted_by_viewer"] is True

    # 2. A plugin injection (a producer admission into the same session): not flagged.
    assert await runner._admit_plugin_injection(
        adapter, live.source, session_key=live.route, session_id=entry.session_id,
        content="plugin injection", plugin_id="desk") is True
    await async_wait_until(lambda: len(captured) >= 2, timeout=10, what="the injected turn's hook")
    assert captured[-1]["message"] == "plugin injection"
    assert captured[-1]["submitted_by_viewer"] is False

    # 3. A /loop route wake (automation): not flagged.
    assert await admit_route_wake(runner, adapter, live.source, "loop tick", "loop-tick") is True
    await async_wait_until(lambda: len(captured) >= 3, timeout=10, what="the route wake's hook")
    assert captured[-1]["message"] == "loop tick"
    assert captured[-1]["submitted_by_viewer"] is False
