"""A classic group-room member session never gets ``message_agent``, though it is a Desktop session.

Desktop's classic rooms create each member session with ``session.create`` (source ``gui``, so the
agent platform is ``desktop``), hidden and titled "Group: <room> · <thread>", before the first turn.
That is room plumbing, not a chat the user opened, so it must keep the old Bot-Chat-only rule: no
schema on any turn, and a forged call is refused with no admission, no runner spawn and no DM file.
A visible Desktop chat ("Weekly Planning") built the same way is the positive control.
"""

from __future__ import annotations

import json
import os
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from bots import dm_delivery, live_delivery, roster_probe
from gateway.session_policy import SURFACES
from run_agent import AIAgent
from tools.message_agent_tool import MESSAGE_AGENT_TOOL_NAME, message_agent_tool

ROOM_TITLE = "Group: r-1 · t1"


@pytest.fixture(autouse=True)
def _fresh_probe_cache():
    roster_probe._reset_cache_for_tests()
    yield
    roster_probe._reset_cache_for_tests()


def _text(content: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=None), finish_reason="stop")],
        model="test/model", usage=SimpleNamespace(prompt_tokens=10, completion_tokens=1, total_tokens=11))


@pytest.fixture()
def harness(tmp_path, monkeypatch):
    """A managed install (one teammate), a real store, a scripted provider recording each request,
    and every delivery seam recorded: canonical admissions, runner spawns, DM files."""
    from persistence_assembly import open_persistence, profile_scope

    home = Path(os.environ["HERMES_HOME"])
    teammate = home / "profiles" / "researcher"
    teammate.mkdir(parents=True)
    (teammate / "profile.yaml").write_text(textwrap.dedent("""\
        description: teammate for tests
        ui_meta:
          hermes-bots:
            shape: cloud
        """), encoding="utf-8")
    (home / "config.yaml").write_text("auxiliary:\n  title_generation:\n    enabled: false\n", encoding="utf-8")
    db = open_persistence(profile_scope(home=home))

    admissions, spawns, requests = [], [], []
    monkeypatch.setattr(live_delivery, "find_canonical_live_owner", lambda h: dict(
        profile_home=str(Path(h).resolve()), session_id="local-bot", canonical=True,
        lease_id="authority-1", live_session_id="local-bot"))
    monkeypatch.setattr(live_delivery, "authority_delivery", lambda h, p: admissions.append(p) or dict(
        status="queued", delivery_id=p["id"], profile_home=str(h), session_id="local-bot", reply=""))
    import tools.terminal_tool as terminal_tool_module
    monkeypatch.setattr(terminal_tool_module, "terminal_tool", lambda command, **kw: spawns.append(command) or json.dumps(
        {"output": "Background process started", "session_id": "proc_test"}))
    dm_dir = tmp_path / "dm"
    dm_dir.mkdir()
    monkeypatch.setattr(dm_delivery, "_dm_dir", lambda: dm_dir)
    monkeypatch.setattr("agent.process_bootstrap.OpenAI", lambda **kw: SimpleNamespace(
        api_key=kw.get("api_key"), base_url=kw.get("base_url"), close=lambda: None))
    monkeypatch.setattr("agent.model_metadata.fetch_model_metadata", lambda *a, **kw: {})
    monkeypatch.setattr(AIAgent, "_interruptible_api_call", lambda self, api_kwargs, **kw: requests.append(
        json.loads(json.dumps(api_kwargs, default=str))) or _text("ok"))

    def chat(session_id: str, title: str | None, *, hidden: bool):
        """The session the gateway commits for a Desktop ``session.create`` (title and hidden are
        written before the first turn), then the agent the gateway builds for it. ``title=None``
        builds the agent on a row that already exists."""
        from persistence.conversation.sessions import NewSession
        if title is not None:
            db.sessions.create(NewSession(session_id=session_id, source="gui"))
            db.sessions.set_title(session_id, title)
        if hidden:
            db.sessions.set_hidden(session_id, True)
        agent = AIAgent(api_key="test-key-1234567890", provider="openrouter", base_url="https://openrouter.ai/api/v1",
                        model="test/model", api_mode="chat_completions", persistence=db, session_id=session_id,
                        enabled_toolsets=["file"], platform=SURFACES["gui"], quiet_mode=True, max_iterations=4,
                        skip_context_files=True, skip_memory=True)
        agent._disable_streaming = True
        agent.compression_enabled = False
        return agent

    yield SimpleNamespace(chat=chat, db=db, requests=requests, admissions=admissions, spawns=spawns, dm_dir=dm_dir)
    db.close()


def _tool_names(request) -> set[str]:
    return {t["function"]["name"] for t in request.get("tools") or []}


def test_classic_room_member_never_gets_message_agent(harness):
    agent = harness.chat("room-member", ROOM_TITLE, hidden=True)
    first = agent.run_conversation("[room turn 1]")
    agent.run_conversation("[room turn 2]", conversation_history=first["messages"])

    assert len(harness.requests) == 2
    assert all(MESSAGE_AGENT_TOOL_NAME not in _tool_names(r) for r in harness.requests)
    assert harness.requests[0]["tools"] == harness.requests[1]["tools"]  # cache-stable across turns

    forged = json.loads(message_agent_tool(target="researcher", message="brief", agent=agent, task_id="room-1"))
    assert "error" in forged and "status" not in forged
    assert harness.admissions == [] and harness.spawns == []
    assert list(harness.dm_dir.iterdir()) == []


def test_visible_desktop_chat_still_messages_teammates(harness):
    """Control: the same harness and the same Desktop surface, a chat the user opened."""
    agent = harness.chat("side-chat", "Weekly Planning", hidden=False)
    first = agent.run_conversation("[side turn 1]")
    agent.run_conversation("[side turn 2]", conversation_history=first["messages"])

    assert all(MESSAGE_AGENT_TOOL_NAME in _tool_names(r) for r in harness.requests)
    assert harness.requests[0]["tools"] == harness.requests[1]["tools"]

    sent = json.loads(message_agent_tool(target="researcher", message="brief", agent=agent, task_id="side-1"))
    assert sent.get("status") == "queued", sent
    assert len(harness.admissions) == 1 and len(harness.spawns) == 1


def _next_segment(harness, parent: str, child: str, *, kind, title: str | None = None):
    """A later segment of the same route, published the way the store publishes one: a reset carries
    neither the title nor ``hidden``; a rotating compression carries the title but not ``hidden``."""
    from persistence.conversation.sessions import NewSession
    db = harness.db
    db.sessions.end(parent, "compression" if title else "session_reset")
    db.sessions.create(NewSession(session_id=child, source="gui", parent_session_id=parent, lineage_kind=kind))
    if title:  # the rotation's title carry (conversation_compression._carry_session_state_to_child)
        db.sessions.set_title(child, title)
    row = db.sessions.get(child)
    assert row.parent_session_id == parent and not row.hidden  # the marker did not travel
    return harness.chat(child, None, hidden=False)


@pytest.mark.parametrize("segment", ["reset", "rotation"])
def test_room_member_stays_tool_free_on_a_later_segment(harness, segment):
    """A reset (manual, or on context exhaustion) or a rotating compression moves the room route onto a
    new row without ``hidden``; the room is still a room, on the first turn and a later one."""
    from persistence.conversation.sessions import SessionLineageKind
    harness.chat("room-member", ROOM_TITLE, hidden=True).run_conversation("[room turn 1]")
    kind, title = ((SessionLineageKind.RESET, None) if segment == "reset"
                   else (SessionLineageKind.NONE, ROOM_TITLE))
    agent = _next_segment(harness, "room-member", f"room-member-{segment}", kind=kind, title=title)
    first = agent.run_conversation("[room turn 2]")
    agent.run_conversation("[room turn 3]", conversation_history=first["messages"])

    assert len(harness.requests) == 3
    assert all(MESSAGE_AGENT_TOOL_NAME not in _tool_names(r) for r in harness.requests)
    forged = json.loads(message_agent_tool(target="researcher", message="brief", agent=agent, task_id="room-2"))
    assert "error" in forged and "status" not in forged
    assert harness.admissions == [] and harness.spawns == []
    assert list(harness.dm_dir.iterdir()) == []


def test_visible_desktop_chat_keeps_the_tool_after_a_reset(harness):
    """Control: a reset of a chat the user opened is still that chat."""
    from persistence.conversation.sessions import SessionLineageKind
    harness.chat("side-chat", "Weekly Planning", hidden=False).run_conversation("[side turn 1]")
    agent = _next_segment(harness, "side-chat", "side-chat-reset", kind=SessionLineageKind.RESET)
    agent.run_conversation("[side turn 2]")
    assert all(MESSAGE_AGENT_TOOL_NAME in _tool_names(r) for r in harness.requests)
    sent = json.loads(message_agent_tool(target="researcher", message="brief", agent=agent, task_id="side-2"))
    assert sent.get("status") == "queued", sent
    assert len(harness.admissions) == 1 and len(harness.spawns) == 1


def test_visible_chat_titled_like_a_room_keeps_the_tool(harness):
    """Only the hidden room plumbing is excluded; a user's own visible "Group: …" chat is a chat."""
    agent = harness.chat("user-group-chat", "Group: weekly planning", hidden=False)
    agent.run_conversation("[user turn]")
    assert MESSAGE_AGENT_TOOL_NAME in _tool_names(harness.requests[-1])
