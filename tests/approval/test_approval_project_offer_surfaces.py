"""Project scope (EDGE-022) reaches only the local user's own TUI/Desktop prompt: never a group chat,
an edit, one-shot or Smart-DENY card, and never a shared viewer without ``session:operator``.
Synthetic prompts only: the flagged command is classified and answered, never run."""
import threading

import pytest

from approval import context as approval_context
from approval import gate as mod
from approval.project_grants import command_workspace, revoke_project_grants
from gateway.session_contract import SessionActor, SessionRef
from gateway.session_pending_controls import PendingControls
from persistence.core.errors import AuthorityRefusal

SESSION_KEY = "test-project-offer"


@pytest.mark.parametrize("surface,offered", [("tui", True), ("desktop", True), ("telegram", False),
                                             ("discord", False), ("acp", False), ("", False)])
def test_gate_offers_project_only_to_native_viewer_surfaces(monkeypatch, tmp_path, native_viewer, surface, offered):
    from types import SimpleNamespace
    from gateway.session_policy import _ACTIVE_POLICY
    _ACTIVE_POLICY.set(SimpleNamespace(platform=surface, source="gui" if surface == "desktop" else surface))
    mod._gateway_queues.clear()
    mod._gateway_notify_cbs.clear()
    for k in ("HERMES_CRON_SESSION", "HERMES_YOLO_MODE", "HERMES_INTERACTIVE", "HERMES_EXEC_ASK"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", SESSION_KEY)
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", surface)
    monkeypatch.setattr(mod, "_YOLO_MODE_FROZEN", False)
    config = {"mode": "manual", "timeout": 60, "project_scope": True}
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: config)
    prompts = []

    def notify(data):
        prompts.append(dict(data))
        threading.Thread(target=mod.resolve_gateway_approval, args=(SESSION_KEY, "project")).start()

    mod.register_gateway_notify(SESSION_KEY, notify)
    repo = tmp_path / "proj"
    (repo / ".git").mkdir(parents=True)
    try:
        with command_workspace(str(repo)):
            result = mod.check_all_command_guards("rm -rf .git", "local")
        assert result["approved"]
        assert bool(prompts[0].get("allow_project")) is offered
        assert ("project_root" in prompts[0]) is offered
        # An unoffered "project" answer is single-use: no grant, no binding.
        assert ("project_binding" in result) is offered
    finally:
        revoke_project_grants()
        mod._gateway_queues.clear()
        mod._gateway_notify_cbs.clear()
        mod._session_approved.clear()


class _Events:
    def __init__(self):
        self.lock = threading.RLock()
        self.published = []

    def publish(self, session_id, payload, event_type, private=None):
        self.published.append((event_type, payload))


OFFER = {"request_id": "r1", "command": "rm -rf .git", "description": "d",
         "allow_project": True, "project_root": "/work/proj"}


@pytest.mark.parametrize("extra,offered", [
    ({}, True),
    ({"smart_denied": True}, False),
    ({"allow_session": False, "allow_permanent": False}, False),  # one-shot
    ({"edit": {"path": "x"}}, False),
    ({"project_root": ""}, False),
    ({"project_root": None}, False),
    ({"allow_project": "yes"}, False),
    ({"allow_project": None}, False),
])
def test_shared_control_carries_project_only_on_explicit_offer(extra, offered):
    controls = PendingControls(_Events())
    controls.register("s1", object(), 1, {**OFFER, **extra})
    _, prompt = controls.pending["r1"]
    assert ("project" in prompt["choices"]) is offered
    assert ("project_root" in prompt) is offered
    if offered:
        assert prompt["project_root"] == "/work/proj"


@pytest.mark.parametrize("caps", [frozenset({"session:approve"}),
                                  frozenset({"session:read", "session:approve", "session:respond"})])
def test_project_answer_refused_without_operator_transport(caps):
    import asyncio
    from gateway.session_authority import SessionAuthority

    class _Auth:
        respond = SessionAuthority.respond

        def authorize(self, actor, ref, capability):
            return None
        sessions = {}

    actor = SessionActor("owner", "p", caps, "t")
    with pytest.raises(AuthorityRefusal):
        asyncio.run(_Auth().respond(actor, SessionRef("p", "s1"), 1, "r1", {"choice": "project"}))
