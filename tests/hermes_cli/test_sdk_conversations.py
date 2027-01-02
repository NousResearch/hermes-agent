"""Stored sessions and the calling session's chat through the two SDK loaders."""

import asyncio
import json
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.base import BasePlatformAdapter, PlatformConfig, SendResult
from gateway.run import GatewayRunner
from gateway.session import SessionSource, SessionStore
from gateway.session_context import clear_session_vars, set_session_vars
from hermes_cli import plugins
from hermes_cli.plugin_choices import bind_asker
from hermes_cli.plugin_command_dispatch import invoke_plugin_command
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, SessionLineageKind
from persistence.conversation.usage import TokenCounts, UsageDelta
from persistence.core.identity import SessionId
from persistence_assembly import open_persistence, profile_scope
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.registry import registry

_PLUGIN = """
from dataclasses import replace
import os
from hermes_sdk import CommandContext, Plugin, ToolCall
from hermes_sdk.services import Choice, SessionInfo, SessionUsage

plugin = Plugin()

@plugin.tool
def review_sessions(ctx: ToolCall, target: str):
    sessions = ctx.services.sessions
    listed = sessions.list()
    usage = sessions.usage(target)
    assert isinstance(listed[0], SessionInfo) and isinstance(usage, SessionUsage)
    try:
        sessions.list(limit=0)
    except ValueError:
        bounded = True
    else:
        bounded = False
    try:
        sessions.delete("s-busy")
    except PermissionError:
        busy = "refused"
    else:
        busy = "deleted"
    return {
        "pid": os.getpid(),
        "listed": [row.session_id for row in listed],
        "paged": [row.session_id for row in sessions.list(limit=1, offset=1)],
        "bounded": bounded,
        "transcript": [[row.role, row.text] for row in sessions.transcript(target)],
        "latest": [row.text for row in sessions.transcript(target, limit=1)],
        "usage": [usage.input_tokens, usage.output_tokens, usage.api_calls, usage.cost_usd],
        "hits": sorted(hit.session_id for hit in sessions.search("moonbeam")),
        "foreign": [list(sessions.transcript("s-foreign")), sessions.usage("s-foreign"),
                    list(sessions.delete("s-foreign"))],
        "busy": busy,
        "deleted": list(sessions.delete(target)),
        "after": [row.session_id for row in sessions.list()],
    }

@plugin.tool
def read_originals(ctx: ToolCall, target: str, uids: list[str]):
    from dataclasses import asdict
    from hermes_sdk import OriginalMessage

    sessions = ctx.services.sessions
    if not uids:
        active = sessions.transcript(target, view="active")
        return {"pid": os.getpid(), "active": [[r.message_uid, r.compressed_summary] for r in active]}
    try:
        rows = sessions.original_messages(target, uids)
    except ValueError:
        return {"pid": os.getpid(), "invalid": True}
    assert all(isinstance(row, OriginalMessage) for row in rows)
    return {"pid": os.getpid(), "rows": [asdict(row) for row in rows]}


POSTED = []

@plugin.tool
def chat_probe(ctx: ToolCall, text: str):
    session = ctx.session
    posted = session.post(text)
    if posted.ok:
        assert replace(posted, message_id="other").edit(text).error == "not_owned"
    edited = posted.edit(text + " done")
    POSTED.append(edited)
    origin = session.origin
    return {
        "pid": os.getpid(),
        "key": session.key,
        "origin": None if origin is None else [origin.platform, origin.chat_id, origin.chat_type, origin.user_name],
        "chat_type": session.chat_type,
        "posted": [posted.ok, posted.message_id, posted.error],
        "edited": [edited.ok, edited.message_id],
        "injected": session.inject("wake " + text) if posted.ok else None,
    }

@plugin.tool
def edit_later(ctx: ToolCall, text: str):
    edited = POSTED[-1].edit(text)
    return {"pid": os.getpid(), "edited": [edited.ok, edited.error]}

@plugin.command("pick")
def pick(ctx: CommandContext, args: str):
    return f"picked={ctx.ask_choice('Mode?', [Choice('fast', 'Fast', 'quick'), Choice('slow', 'Slow')])}"
"""


def _seed(home: Path) -> None:
    store = open_persistence(profile_scope(home=home))
    try:
        for session_id, source, owner in (
            ("s-chat", "cli", None), ("s-tool", "tool", None), ("s-foreign", "cli", "elsewhere"), ("s-busy", "cli", None),
        ):
            sid = SessionId(session_id)
            store.sessions.create(NewSession(session_id=sid, source=source, model="m1", profile_name=owner))
            store.messages.append(sid, NewMessage.from_live({"role": "user", "content": f"hello moonbeam {session_id}"}))
        for session_id in ("s-tool", "s-foreign", "s-busy", "s-chat"):
            store.messages.append(SessionId(session_id), NewMessage.from_live(
                {"role": "assistant", "content": [{"type": "text", "text": "noted"}]}))
        store.usage.queue_usage(SessionId("s-chat"), UsageDelta(
            tokens=TokenCounts(input_tokens=11, output_tokens=7), api_call_count=2, estimated_cost_usd=0.25,
            source="cli"))
        store.usage.flush_usage()
        assert store.coordination.try_acquire_turn_lease(session_id=SessionId("s-busy"), holder="live")
    finally:
        store.close()


@pytest.fixture(params=["in_process", "host"])
def loaded(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Path, bool]]:
    home = _home_with_plugins(tmp_path, monkeypatch, {"convo": _PLUGIN}, isolation=request.param)
    with (home / "config.yaml").open("a") as config:
        config.write("  entries: {convo: {allow_gateway_injection: true}}\n")
    _seed(home)
    manager = plugins.get_plugin_manager()
    manager.discover_and_load(force=True)
    try:
        assert not manager.failed_loads()
        yield home, request.param == "host"
    finally:
        manager.unload()
        if host := manager._running_plugin_host():
            host.shutdown()


def _call(name: str, args: dict[str, object], hosted: bool) -> dict[str, object]:
    result = registry.dispatch(name, args, scope=plugins.get_plugin_manager().scope_key)
    assert isinstance(result, str)
    reply = json.loads(result)
    assert isinstance(reply, dict) and "error" not in reply, reply
    assert (reply.pop("pid") != os.getpid()) == hosted
    return reply


def test_originals_survive_compaction_and_stay_in_the_owned_lineage(loaded: tuple[Path, bool]) -> None:
    home, hosted = loaded
    root, child = SessionId("s-chat"), SessionId("continuation")
    calls = [{"id": "call", "type": "function", "function": {"name": "check", "arguments": '{"job":1}'}}]
    with open_persistence(profile_scope(home=home)) as store:
        store.messages.append(root, NewMessage(role="assistant", content=None, message_uid="ask",
                                               tool_calls=tuple(calls), reasoning="private"))
        store.messages.append(root, NewMessage(role="tool", content=[{"type": "text", "text": "timeout"}],
                                               api_content="wire", tool_call_id="call", tool_name="check",
                                               message_uid="receipt", effect_disposition="unknown"))
        store.messages.compact(root, [NewMessage(role="assistant", content="summary",
                                                 compressed_summary=True, message_uid="checkpoint")])
        store.sessions.end(root, "compression")
        store.sessions.create(NewSession(session_id=child, parent_session_id=root, source="cli"))
        store.sessions.create(NewSession(session_id=SessionId("fork"), source="cli", parent_session_id=root,
                                         lineage_kind=SessionLineageKind.BRANCH))
        store.messages.append(SessionId("s-busy"), NewMessage(role="user", content="other", message_uid="other"))
        foreign = SessionId("s-foreign")
        store.messages.append(foreign, NewMessage(role="user", content="private", message_uid="foreign"))
        store.sessions.end(foreign, "compression")
        store.sessions.create(NewSession(session_id=SessionId("mixed"), source="cli", parent_session_id=foreign))

    def lookup(target, *uids):
        return _call("read_originals", {"target": target, "uids": list(uids)}, hosted)

    assert lookup(root) == {"active": [["checkpoint", True]]}
    assert lookup(child, "receipt", "ask") == {"rows": [
        {"message_uid": "receipt", "role": "tool", "content": [{"type": "text", "text": "timeout"}],
         "api_content": "wire", "tool_call_id": "call", "tool_name": "check", "tool_calls": None,
         "effect_disposition": "unknown"},
        {"message_uid": "ask", "role": "assistant", "content": None, "api_content": None,
         "tool_call_id": None, "tool_name": None, "tool_calls": calls, "effect_disposition": None},
    ]}
    for blocked in ("missing", "checkpoint", "other", "foreign"):
        assert lookup(child, "ask", blocked) == {"rows": []}
    assert lookup("fork", "ask") == {"rows": []}
    assert lookup("mixed", "foreign") == lookup("s-foreign", "foreign") == {"rows": []}
    for bad in ([""], ["ask", "ask"], [str(n) for n in range(101)]):
        assert lookup(child, *bad) == {"invalid": True}


def test_reader_serves_only_this_profiles_conversations(loaded: tuple[Path, bool]) -> None:
    home, hosted = loaded
    snapshot = home / "sessions" / "s-chat.jsonl"
    snapshot.parent.mkdir(exist_ok=True)
    snapshot.write_text("{}")
    assert _call("review_sessions", {"target": "s-chat"}, hosted) == {
        "listed": ["s-chat", "s-busy"],
        "paged": ["s-busy"],
        "bounded": True,
        "transcript": [["user", "hello moonbeam s-chat"], ["assistant", "noted"]],
        "latest": ["noted"],
        "usage": [11, 7, 2, 0.25],
        "hits": ["s-busy", "s-chat"],
        "foreign": [[], None, []],
        "busy": "refused",
        "deleted": ["s-chat"],
        "after": ["s-busy"],
    }
    assert not snapshot.exists()


class _Chat(BasePlatformAdapter):
    def __init__(self) -> None:
        super().__init__(PlatformConfig(enabled=True, token="t"), Platform.TELEGRAM)
        self.calls: list[tuple[str, ...]] = []

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.calls.append(("send", chat_id, content))
        return SendResult(success=True, message_id=f"m{len(self.calls)}")

    async def edit_message(self, chat_id, message_id, content, *, finalize=False):
        self.calls.append(("edit", chat_id, message_id, content))
        return SendResult(success=True, message_id=message_id)

    async def get_chat_info(self, chat_id):
        return {"id": chat_id, "type": "group"}


def test_session_identity_post_edit_inject_and_ask(loaded: tuple[Path, bool]) -> None:
    home, hosted = loaded
    loop = asyncio.new_event_loop()
    worker = threading.Thread(target=loop.run_forever, daemon=True)
    worker.start()
    adapter = _Chat()
    store = SessionStore(sessions_dir=home / "sessions", config=GatewayConfig())
    entry = store.get_or_create_session(SessionSource(
        platform=Platform.TELEGRAM, chat_id="42", chat_type="group", user_id="u1", user_name="Ada"))
    runner = object.__new__(GatewayRunner)
    runner.session_store = store
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._profile_adapters = {}
    runner._gateway_loop = loop
    runner._running = True
    runner._is_user_authorized = MagicMock(return_value=True)
    injected: list[dict[str, object]] = []
    manager = plugins.get_plugin_manager()
    manager.set_gateway_message_injector(runner, lambda **target: injected.append(target) or True)
    try:
        with patch("gateway.run._gateway_runner_ref", lambda: runner), \
                patch.object(GatewayRunner, "_plugin_messaging_session_owned", return_value=True):
            assert _call("chat_probe", {"text": "step"}, hosted) == {
                "key": "", "origin": None, "chat_type": "", "posted": [False, None, "no_conversation"],
                "edited": [False, None], "injected": None,
            }
            tokens = set_session_vars(platform="telegram", chat_id="42", chat_type="group", user_id="u1",
                                      user_name="Ada", session_key=entry.session_key)
            try:
                reply = _call("chat_probe", {"text": "step"}, hosted)
            finally:
                clear_session_vars(tokens)
            assert _call("edit_later", {"text": "late"}, hosted) == {"edited": [False, "not_owned"]}
            tokens = set_session_vars(platform="tui", chat_id="desk-1", session_key="local-key")
            try:
                local = _call("chat_probe", {"text": "local"}, hosted)
            finally:
                clear_session_vars(tokens)
        assert reply == {
            "key": entry.session_key, "origin": ["telegram", "42", "group", "Ada"], "chat_type": "group",
            "posted": [True, "m1", None], "edited": [True, "m1"], "injected": True,
        }
        assert local == {
            "key": "local-key", "origin": None, "chat_type": "", "posted": [False, None, "no_conversation"],
            "edited": [False, None], "injected": None,
        }
        assert adapter.calls == [("send", "42", "step"), ("edit", "42", "m1", "step done")]
        assert [(t.get("session_key"), t.get("content"), t.get("plugin_id")) for t in injected] == [
            (entry.session_key, "wake step", "convo")]
    finally:
        manager.clear_gateway_message_injector(runner)
        loop.call_soon_threadsafe(loop.stop)
        worker.join(5)

    shown: list[tuple[str, list[str]]] = []

    def asker(question: str, labels: list[str]) -> str:
        shown.append((question, labels))
        return labels[1]

    handler = plugins.get_plugin_command_handler("pick")
    assert handler is not None

    def run() -> object:
        reply = invoke_plugin_command(handler, "", session_id="s", session_key="k", platform="cli", source="cli")
        return asyncio.run(reply) if asyncio.iscoroutine(reply) else reply

    with bind_asker(asker):
        assert run() == "picked=slow"
    assert shown == [("Mode?", ["Fast — quick", "Slow"])]
    assert run() == "picked=None"
