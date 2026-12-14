"""``continue_chat``: the agent's request to continue a Desktop chat in a fresh context."""

import json
from types import SimpleNamespace

import pytest

from tools import continue_chat_tool as cc


@pytest.fixture(autouse=True)
def _reset_callback():
    previous = cc.get_rollover_callback()
    cc.set_rollover_callback(None)
    yield
    cc.set_rollover_callback(previous)


def test_no_desktop_gateway_is_an_error():
    out = json.loads(cc.continue_chat_tool(task_id="t1"))
    assert "only available in the Hermes desktop app" in out["error"]


def test_pending_verdict_reports_queued_not_committed():
    calls = []
    cc.set_rollover_callback(lambda task_id: calls.append(task_id) or "pending")
    out = json.loads(cc.continue_chat_tool(task_id="t1"))
    assert calls == ["t1"]
    assert out["success"] is True and out["rollover"] == "queued" and out["committed"] is False
    assert "not done yet" in out["note"] and "Do not tell the user it has already happened" in out["note"]


def test_a_known_refusal_is_an_error_with_its_reason():
    cc.set_rollover_callback(lambda task_id: {"refused": "compression_checkpoint_required",
                                              "message": "This chat was not continued in a fresh context: x."})
    out = json.loads(cc.continue_chat_tool(task_id="t1"))
    assert out["error"] == "This chat was not continued in a fresh context: x."
    assert "queued" not in json.dumps(out)


@pytest.mark.parametrize("verdict", [False, None, True])
def test_any_other_verdict_is_an_error(verdict):
    cc.set_rollover_callback(lambda task_id: verdict)
    assert "error" in json.loads(cc.continue_chat_tool(task_id="t1"))


def test_registered_in_desktop_ui_only():
    from tools.registry import registry
    from tools.toolsets import TOOLSETS, _HERMES_CORE_TOOLS
    assert registry.get_toolset_for_tool("continue_chat") == "desktop_ui"
    assert "continue_chat" in TOOLSETS["desktop_ui"]["tools"]
    assert "continue_chat" not in _HERMES_CORE_TOOLS


def _route(monkeypatch, *, platform, policy_platform, config=None):
    from gateway import local_desktop_ui as ui
    from gateway import session_local_recovery
    from gateway.config import Platform
    live = SimpleNamespace(source=SimpleNamespace(platform=platform, chat_id="chat"), pending_rollover=False)
    authority = SimpleNamespace(sessions={"sid": live})
    policies = {} if policy_platform is None else {"chat": SimpleNamespace(
        platform=policy_platform, source="gui", config=lambda _authority, secrets=True: config or {})}
    monkeypatch.setattr(session_local_recovery, "local_adapter_map",
                        lambda _a: {Platform.LOCAL: SimpleNamespace(policies=policies)})
    monkeypatch.setitem(ui._workspace_routes, "task", (authority, "sid", "key", object()))
    return ui, live


def test_a_desktop_turn_marks_its_chat_for_the_boundary(monkeypatch):
    from gateway.config import Platform
    ui, live = _route(monkeypatch, platform=Platform.LOCAL, policy_platform="desktop")
    assert ui._request_rollover("task") == "pending"
    assert live.pending_rollover is True


def test_checkpoint_required_is_refused_before_anything_is_queued(monkeypatch):
    from gateway.config import Platform
    ui, live = _route(monkeypatch, platform=Platform.LOCAL, policy_platform="desktop",
                      config={"compression": {"checkpoint_required": True}})
    verdict = ui._request_rollover("task")
    assert verdict["refused"] == "compression_checkpoint_required"
    assert verdict["message"].startswith("This chat was not continued in a fresh context:")
    assert live.pending_rollover is False


@pytest.mark.parametrize("policy_platform", ["cli", "tui", None])
def test_a_non_desktop_chat_is_not_marked(monkeypatch, policy_platform):
    from gateway.config import Platform
    ui, live = _route(monkeypatch, platform=Platform.LOCAL, policy_platform=policy_platform)
    assert ui._request_rollover("task") is None
    assert live.pending_rollover is False


def test_an_unknown_task_or_messaging_chat_is_not_ours(monkeypatch):
    from gateway.config import Platform
    ui, live = _route(monkeypatch, platform=Platform.TELEGRAM, policy_platform="desktop")
    assert ui._request_rollover("task") is None
    assert ui._request_rollover("delegated-child") is None
    assert live.pending_rollover is False


def test_the_gateway_hook_falls_through_to_a_previous_host(monkeypatch):
    from gateway import local_desktop_ui as ui
    seen = []
    cc.set_rollover_callback(lambda task_id: seen.append(task_id) or "pending")
    ui._install_rollover_hook()
    assert json.loads(cc.continue_chat_tool(task_id="someone-else"))["rollover"] == "queued"
    assert seen == ["someone-else"]


class _Stream:
    def __init__(self):
        self.events = []

    def publish(self, session_id, payload, *, event_type):
        self.events.append((session_id, event_type, payload))


def _boundary(monkeypatch, outcome):
    """``apply_pending_rollover`` with the mutation write replaced by *outcome* (a result dict or an exception)."""
    from gateway import session_mutation_compress as smc
    from gateway import session_mutations, session_persistence
    row = SimpleNamespace(runtime_revision=3, runtime_generation=4)
    store = SimpleNamespace(bindings=SimpleNamespace(receipt=lambda _sid: SimpleNamespace(principal_id="owner")),
                            sessions=SimpleNamespace(get=lambda _sid: row))
    monkeypatch.setattr(session_persistence, "authority_persistence", lambda _a: store)
    writes = []

    async def write(_authority, _ref, params, _ctx, *, principal_id):
        writes.append((params["payload"], principal_id))
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(session_mutations, "write_mutation", write)
    live = SimpleNamespace(pending_rollover=True, event_stream=_Stream())
    import asyncio
    asyncio.run(smc.apply_pending_rollover(object(), SimpleNamespace(session_id="sid"), live))
    return live, writes


def _lines(live):
    return [p["text"] for sid, kind, p in live.event_stream.events
            if sid == "sid" and kind == "status.update" and p["kind"] == "rollover"]


def test_boundary_refusal_is_shown_in_the_open_chat(monkeypatch):
    from persistence.core.errors import AuthorityRefusal
    live, writes = _boundary(monkeypatch, AuthorityRefusal("compression_checkpoint_required"))
    assert writes == [({"rollover": True}, "owner")]
    assert _lines(live) == ["This chat was not continued in a fresh context: this profile requires a memory "
                            "checkpoint before any compression (compression.checkpoint_required), and none can "
                            "be written here. The conversation stays as it is."]
    assert live.pending_rollover is False


def test_boundary_checkpoint_failure_is_shown_in_the_open_chat(monkeypatch):
    live, _ = _boundary(monkeypatch, RuntimeError("summary model unavailable"))
    assert _lines(live) == ["This chat was not continued in a fresh context: the handoff checkpoint could not be "
                            "written. The conversation stays as it is."]


def test_boundary_noop_is_shown_in_the_open_chat(monkeypatch):
    live, _ = _boundary(monkeypatch, {"status": "noop", "summary": {
        "headline": "This chat was just continued. Send a message before continuing again."}})
    assert _lines(live) == ["This chat was not continued in a fresh context: This chat was just continued. "
                            "Send a message before continuing again. The conversation stays as it is."]


def test_boundary_commit_adds_no_line_and_busy_waits_silently(monkeypatch):
    from persistence.core.errors import AuthorityRefusal
    live, _ = _boundary(monkeypatch, {"status": "committed"})
    assert _lines(live) == []
    live, _ = _boundary(monkeypatch, AuthorityRefusal("session_busy"))
    assert _lines(live) == [] and live.pending_rollover is True
