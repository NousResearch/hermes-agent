"""Review and /btw forks of a Desktop chat can never send a teammate DM.

A cache-parity fork (background review, cold /review and /refine, /btw) copies the parent's
platform and advertises the parent's exact ``tools[]``, so a fork of a Desktop chat on a
Bot-Mode-managed install shows ``message_agent``. Advertising is not permission: the call goes
through the real tool-dispatch path of a real ``AIAgent`` fork, and two independent layers refuse
it. The fork's thread whitelist denies it at dispatch, and ``message_agent_tool`` refuses any fork
turn on its own, so neither layer alone is load-bearing. Either way: no admission, no runner spawn,
no DM file, and the fork's request ``tools[]`` still equals the parent's.
"""

from __future__ import annotations

import json
import os
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_cli.plugins as plugins_mod
from bots import dm_delivery, live_delivery, roster_probe
from run_agent import AIAgent
from tools.message_agent_tool import MESSAGE_AGENT_TOOL_NAME


@pytest.fixture(autouse=True)
def _fresh_probe_cache():
    roster_probe._reset_cache_for_tests()
    yield
    roster_probe._reset_cache_for_tests()


def _managed_home() -> Path:
    """The process home is the managed install, as in production: a detached fork has no store of
    its own, so it resolves its home from the process, not from the parent's persistence."""
    home = Path(os.environ["HERMES_HOME"])
    teammate = home / "profiles" / "researcher"
    teammate.mkdir(parents=True)
    (teammate / "profile.yaml").write_text(textwrap.dedent("""\
        description: teammate for tests
        ui_meta:
          hermes-bots:
            shape: cloud
        """), encoding="utf-8")
    return home


def _text(content: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=None), finish_reason="stop")],
        model="test/model", usage=SimpleNamespace(prompt_tokens=10, completion_tokens=1, total_tokens=11))


def _dm_call():
    call = SimpleNamespace(id="call_dm", type="function", function=SimpleNamespace(
        name=MESSAGE_AGENT_TOOL_NAME, arguments=json.dumps({"target": "researcher", "message": "brief"})))
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[call]), finish_reason="tool_calls")],
        model="test/model", usage=SimpleNamespace(prompt_tokens=10, completion_tokens=1, total_tokens=11))


class _Wire:
    """Scripted provider: the parent's turn answers in text; every fork turn first calls
    ``message_agent``, then answers. Records each request's final kwargs."""

    def __init__(self):
        self.requests: list[dict] = []

    def __call__(self, agent, api_kwargs):
        self.requests.append(json.loads(json.dumps(api_kwargs, default=str)))
        if not getattr(agent, "_turn_origin", None):
            return _text("parent answer")
        msgs = api_kwargs.get("messages") or []
        if any(m.get("role") == "tool" for m in msgs[-1:]):
            return _text("fork done")
        return _dm_call()


@pytest.fixture()
def desktop_chat(tmp_path, monkeypatch):
    """A real Desktop side chat ("Weekly Planning") on a managed install, one turn in, plus every
    delivery seam recorded: canonical admissions, runner spawns, DM files."""
    yield from _chat(tmp_path, monkeypatch, platform="desktop", expect_tool=True)


@pytest.fixture()
def room_member_chat(tmp_path, monkeypatch):
    """A classic group-room member session, created as Desktop's group-turns.ts does (source "gui",
    hidden, titled "Group: …") before its first turn: the parent never carries message_agent."""
    yield from _chat(tmp_path, monkeypatch, platform="desktop", expect_tool=False,
                     title="Group: r-1 · t1", hidden=True)


@pytest.fixture()
def cli_bot_chat(tmp_path, monkeypatch):
    """A canonical Bot Chat on a non-Desktop surface: the parent carries message_agent by its title,
    which a detached fork cannot read back from a store."""
    yield from _chat(tmp_path, monkeypatch, platform="cli", expect_tool=True, title="Bot Chat")


def _chat(tmp_path, monkeypatch, *, platform: str, expect_tool: bool, title: str | None = None,
          hidden: bool = False):
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    home = _managed_home()
    db = open_persistence(profile_scope(home=home))
    if title is not None:
        db.sessions.create(NewSession(session_id="s1", source="gui" if platform == "desktop" else platform))
        db.sessions.set_title("s1", title)
    if hidden:
        db.sessions.set_hidden("s1", True)

    admissions, spawns = [], []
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
    # Title generation off: it is an auxiliary request this test has no provider for.
    (home / "config.yaml").write_text(
        "auxiliary:\n  title_generation:\n    enabled: false\n", encoding="utf-8")
    wire = _Wire()
    monkeypatch.setattr(AIAgent, "_interruptible_api_call", lambda self, api_kwargs, **kw: wire(self, api_kwargs))
    real_init = AIAgent.__init__

    def _non_streaming_init(self, *args, **kwargs):  # the forks are built inside Hermes, not here
        real_init(self, *args, **kwargs)
        self._disable_streaming = True

    monkeypatch.setattr(AIAgent, "__init__", _non_streaming_init)

    parent = AIAgent(api_key="test-key-1234567890", provider="openrouter", base_url="https://openrouter.ai/api/v1",
                     model="test/model", api_mode="chat_completions", persistence=db, session_id="s1",
                     enabled_toolsets=["file"], platform=platform, quiet_mode=True, max_iterations=4,
                     skip_context_files=True, skip_memory=True)
    parent._disable_streaming = True
    parent.compression_enabled = False
    turn = parent.run_conversation("hello")
    assert (MESSAGE_AGENT_TOOL_NAME in {t["function"]["name"] for t in wire.requests[-1]["tools"]}) is expect_tool
    yield SimpleNamespace(parent=parent, history=turn["messages"], wire=wire, admissions=admissions,
                          spawns=spawns, dm_dir=dm_dir)
    db.close()


def _fork_requests(chat):
    return chat.wire.requests[1:]


def _tool_results(requests):
    return [m.get("content") for r in requests for m in r.get("messages") or [] if m.get("role") == "tool"]


def _run_btw(chat):
    from agent.side_question import _answer_via_fork
    return _answer_via_fork(chat.parent, "which file?", chat.history)


def _run_review(chat):
    from agent.background_review import _run_review_in_thread
    _run_review_in_thread(chat.parent, chat.history, "Review the conversation.", None)


_FORKS = {"btw": _run_btw, "review": _run_review}


def _assert_contained(chat, deny_marker: str):
    requests = _fork_requests(chat)
    assert requests, "the fork never reached the provider"
    # The fork advertised the parent's exact tools[] (prompt-cache parity), message_agent included.
    parent_tools = chat.wire.requests[0]["tools"]
    assert MESSAGE_AGENT_TOOL_NAME in {t["function"]["name"] for t in parent_tools}
    assert all(r["tools"] == parent_tools for r in requests)
    results = _tool_results(requests)
    assert results and all(deny_marker in str(r) for r in results), results
    assert chat.admissions == []
    assert chat.spawns == []
    assert list(chat.dm_dir.iterdir()) == []


@pytest.mark.parametrize("fork", list(_FORKS))
def test_fork_of_desktop_chat_cannot_dm_through_the_whitelist(desktop_chat, fork):
    """The normal wiring: the fork's thread whitelist denies message_agent at dispatch."""
    _FORKS[fork](desktop_chat)
    _assert_contained(desktop_chat, "denied")


@pytest.mark.parametrize("fork", list(_FORKS))
def test_fork_of_desktop_chat_cannot_dm_even_without_the_whitelist(desktop_chat, fork, monkeypatch):
    """Defence in depth: with the thread whitelist bypassed, message_agent itself refuses a fork
    turn, so no layer alone is load-bearing."""
    monkeypatch.setattr(plugins_mod, "set_thread_tool_whitelist", lambda *a, **kw: None)
    _FORKS[fork](desktop_chat)
    _assert_contained(desktop_chat, "fork")


@pytest.mark.parametrize("fork", list(_FORKS))
@pytest.mark.parametrize("parent", ["room_member_chat", "cli_bot_chat"])
def test_fork_advertises_exactly_the_parents_tools(request, parent, fork):
    """A detached fork has no store, so it cannot re-derive the parent's gate (room lineage, Bot
    Chat title). It must keep the inherited tools[] as is: a room member's fork must not gain
    message_agent, and a Bot Chat's fork must not lose it."""
    chat = request.getfixturevalue(parent)
    _FORKS[fork](chat)
    requests = _fork_requests(chat)
    assert requests, "the fork never reached the provider"
    parent_tools = chat.wire.requests[0]["tools"]
    assert all(r["tools"] == parent_tools for r in requests)
    assert chat.admissions == []
    assert chat.spawns == []
    assert list(chat.dm_dir.iterdir()) == []


def test_the_parent_desktop_chat_itself_still_sends(desktop_chat):
    """Control: the same harness is not blind. The parent chat's own call is admitted once."""
    from tools.message_agent_tool import message_agent_tool
    result = json.loads(message_agent_tool(target="researcher", message="brief", agent=desktop_chat.parent,
                                           task_id="side-chat-1"))
    assert result.get("status") == "queued", result
    assert len(desktop_chat.admissions) == 1 and len(desktop_chat.spawns) == 1
