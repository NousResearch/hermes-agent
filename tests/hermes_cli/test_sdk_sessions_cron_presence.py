"""Read-only session, cron, presence and inventory services through both SDK loaders."""

import json
import os
import sqlite3
import subprocess
import sys
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from agent import skill_commands
from agent.delegation_context import delegated_child_context
from cron.execution_identity import enter_cron_execution, exit_cron_execution
from cron.jobs import create_job, load_jobs
from gateway.platform_registry import PlatformEntry, platform_registry
from gateway.session_context import clear_session_vars, set_session_vars
from hermes_cli import plugins
from hermes_cli.plugin_sdk.services import bind_services
from hermes_cli.plugins_context import PluginContext
from hermes_sdk.services import (
    CURATED_MEMORY_DELIMITER,
    ClientInfo,
    ClientPresence,
    Services,
    SessionService,
    configure_sqlite,
)
from hermes_sdk.testing import FakeServices, FakeSession
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage, TranscriptPage, TranscriptRead
from persistence.conversation.sessions import NewSession
from persistence.core.errors import StoreUnavailable
from persistence.core.identity import SessionId
from persistence.sqlite.conversation.messages import SQLiteMessageRepository
from persistence.sqlite.conversation.sessions import SQLiteSessionRepository
from persistence_assembly import open_persistence, profile_scope
from session_rules.turns import _SUMMARY_END_MARKER, STEER_MARKER_CLOSE, STEER_MARKER_OPEN, SUMMARY_PREFIX
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.registry import registry

_PLUGIN = """
from dataclasses import asdict
import os
from hermes_sdk import Plugin, ToolCall
from hermes_sdk.services import CronAmbiguousError, CronJob, SessionStoreError

plugin = Plugin()


def refusal(call):
    try:
        call()
    except Exception as error:
        return [type(error).__name__, str(error)]
    return None


@plugin.tool
def read_sessions(ctx: ToolCall):
    sessions = ctx.services.sessions
    ids = lambda **options: sorted(row.session_id for row in sessions.list(**options))
    chat = sessions.get("s-chat")
    text = lambda **options: [row.text for row in sessions.transcript("s-chat", **options)]
    last = sessions.last_messages(["s-chat", "s-cron", "s-foreign", "s-none"])
    users = sessions.last_messages(["s-chat", "s-cron", "s-long"], roles=["user"])
    listed = {row.session_id: row for row in sessions.list(include_preview=True)}
    return {
        "pid": os.getpid(),
        "get": [chat.source, chat.message_count, chat.last_active is not None, chat.preview],
        "unknown": [sessions.get("s-foreign"), sessions.get("s-none"),
                    list(sessions.lineage("s-foreign")), list(sessions.lineage("s-none"))],
        "internal": sessions.get("s-kanban").source,
        "child": sessions.get("s-tip").parent_session_id,
        "ended": sessions.get("s-root").ended_at is not None,
        "revised": sessions.get("s-cron").transcript_revision > sessions.get("s-chat").transcript_revision,
        "lineage": [list(sessions.lineage("s-tip")), list(sessions.lineage("s-root")), list(sessions.lineage("s-chat"))],
        "plain": ids(),
        "sources": ids(sources=("cron", "webhook")),
        "one_source": ids(sources="cron"),
        "no_sources": ids(sources=()),
        "kanban_only": [ids(sources=("kanban",)), ids(sources=("kanban",), include_internal=True)],
        "excluded": ids(exclude_sources=("cli",)),
        "archived": ids(sources=("webhook",), include_archived=True),
        "hidden": [sid for sid in ids(include_hidden=True) if sid not in ids()],
        "preview": [listed["s-chat"].preview, sessions.list(limit=1)[0].preview],
        "all": text(),
        "pages": [text(limit=2), text(limit=2, offset=2), text(offset=3)],
        "active_page": text(view="active", limit=1, offset=1),
        "packed": [[row.text for row in sessions.transcript("s-packed", view=view)] for view in ("display", "active")],
        "message_ids": len({row.message_id for row in sessions.transcript("s-chat")}),
        "last": {sid: row.text for sid, row in last.items()},
        "users": {sid: row.text for sid, row in users.items()},
        "no_roles": dict(sessions.last_messages(["s-chat"], roles=())),
        "refused": [refusal(call)[0] for call in (
            lambda: sessions.transcript("s-chat", offset=-1), lambda: sessions.transcript("s-chat", offset=-1, limit=1),
            lambda: sessions.transcript("s-chat", view="all"),
            lambda: sessions.last_messages([str(n) for n in range(101)]))],
    }


@plugin.tool
def read_tip(ctx: ToolCall):
    sessions = ctx.services.sessions
    listed = next(row for row in sessions.list() if row.session_id == "s-tip")
    return {"pid": os.getpid(), "rows": [[row.parent_session_id, row.transcript_revision, row.message_count, row.last_active]
                                         for row in (listed, sessions.get("s-tip"))]}


@plugin.tool
def read_lineages(ctx: ToolCall, ids: list[str]):
    return {"pid": os.getpid(), "chains": {sid: list(ctx.services.sessions.lineage(sid)) for sid in ids}}


@plugin.tool
def read_last(ctx: ToolCall, ids: list[str]):
    last = lambda **options: {sid: [row.role, row.text]
                              for sid, row in ctx.services.sessions.last_messages(ids, **options).items()}
    return {"pid": os.getpid(), "any": last(), "user": last(roles=["user"])}


@plugin.tool
def read_nothing(ctx: ToolCall):
    sessions = ctx.services.sessions
    return {"pid": os.getpid(), "reads": [sessions.get("s"), list(sessions.lineage("s")), list(sessions.list()),
                                          list(sessions.transcript("s")), sessions.last_messages(["s"]),
                                          list(sessions.original_messages("s", ["uid"]))]}


@plugin.tool
def read_broken(ctx: ToolCall):
    sessions = ctx.services.sessions
    calls = (lambda: sessions.get("s"), lambda: sessions.lineage("s"), lambda: sessions.list(),
             lambda: sessions.transcript("s"), lambda: sessions.last_messages(["s"]), lambda: sessions.usage("s"),
             lambda: sessions.search("word"), lambda: sessions.original_messages("s", ["uid"]))
    caught = 0
    for call in calls:
        try:
            call()
        except SessionStoreError as error:
            caught += 1
            message = str(error)
    return {"pid": os.getpid(), "caught": [caught, len(calls)], "message": message}


@plugin.tool
def delete_one(ctx: ToolCall):
    try:
        ctx.services.sessions.delete("s-chat")
    except SessionStoreError as error:
        return {"pid": os.getpid(), "message": str(error)}


@plugin.tool
def use_cron(ctx: ToolCall, foreign: str, twin: str):
    cron = ctx.services.cron
    made = cron.create("0 9 * * *", "draft", name="draft", paused=True, paused_reason="needs approval",
                       timezone="Asia/Tokyo", enabled_toolsets=("web",))
    assert isinstance(cron.get(made.id), CronJob)
    named = cron.ensure_named("follow up", "in 1h", "answer", repeat=1, deliver="local", enabled_toolsets=())
    again = cron.ensure_named("follow up", "every 2h", "something else")
    theirs = cron.ensure_named("plants", "1h", "mine now")
    try:
        cron.ensure_named(twin, "1h", "third")
    except CronAmbiguousError:
        ambiguous = True
    else:
        ambiguous = False
    return {
        "pid": os.getpid(),
        "made": [made.id, made.state, made.next_run_at, made.timezone, made.paused_reason, made.output_dir],
        "resumed": [cron.resume(made.id).state, cron.get(made.id).paused_reason],
        "named": [named.id, again.id, again.prompt], "theirs": theirs.id,
        "ambiguous": ambiguous,
        "get": [cron.get(foreign), cron.get("nope")],
        "preview": [cron.preview_next_run("0 9 * * *", timezone="Asia/Tokyo"), cron.preview_next_run("2001-01-01T00:00:00")],
        "refused": [refusal(call)[0] for call in (
            lambda: cron.preview_next_run("whenever"), lambda: cron.preview_next_run("1h", timezone="Mars/Base"),
            lambda: cron.create("1h", "x", paused_reason="why"), lambda: cron.ensure_named(" padded ", "1h", "x"))],
        "delivery": [cron.delivery_platforms(), cron.delivery_platforms(named.id), cron.delivery_platforms(foreign),
                     cron.delivery_platforms("nope")],
        "allowed": cron.agent_scheduling_allowed,
    }


@plugin.tool
def use_cron_again(ctx: ToolCall):
    refused = refusal(lambda: ctx.services.cron.ensure_named("follow up", "1h", "p"))
    return {"pid": os.getpid(), "refused": refused[0]}


@plugin.tool
def cron_in_run(ctx: ToolCall):
    cron = ctx.services.cron
    return {"pid": os.getpid(), "delivery": cron.delivery_platforms(),
            "refused": refusal(lambda: cron.ensure_named("follow up", "in 1h", "answer"))[0]}


@plugin.tool
def call_facts(ctx: ToolCall):
    session, services = ctx.session, ctx.services
    client = session.turn_client
    return {
        "pid": os.getpid(), "source": session.source, "platform": session.platform, "fork": session.fork_origin,
        "origin": session.turn_origin, "client": None if client is None else asdict(client),
        "viewers": [asdict(viewer) for viewer in session.viewers], "webhook": session.webhook_delivery_platforms,
        "child": [session.in_delegated_child(), session.in_delegated_child(include_subprocesses=True)],
        "kanban": session.kanban_task_id, "prefix": services.cli_prefix,
        "platforms": {p.name: p.plugin_name for p in services.inventory().platforms if p.name.startswith("probe")},
    }
"""


def _seed(home: Path) -> None:
    store = open_persistence(profile_scope(home=home))
    try:
        for session_id, source, owner in (
            ("s-chat", "cli", None), ("s-cron", "cron", None), ("s-hook", "webhook", None), ("s-kanban", "kanban", None),
            ("s-hidden", "cli", None), ("s-packed", "acp", None), ("s-long", "cli", None), ("s-none2", "cli", None), ("s-root", "cli", None),
            ("s-foreign", "cli", "elsewhere"),
        ):
            store.sessions.create(NewSession(session_id=SessionId(session_id), source=source, profile_name=owner))

        def say(session_id: str, role: str, text: str) -> None:
            store.messages.append(SessionId(session_id), NewMessage.from_live({"role": role, "content": text}))

        for session_id in ("s-cron", "s-hook", "s-kanban", "s-hidden", "s-foreign", "s-root"):
            say(session_id, "user", f"hi {session_id}")
        for role, text in (("user", "one"), ("assistant", "two"), ("user", "three"), ("assistant", "four")):
            say("s-chat", role, text)
        say("s-long", "user", "buried")
        for turn in range(45):
            say("s-long", "assistant", f"note {turn}")
        for text in ("early", "late"):
            say("s-packed", "user", text)
        store.messages.compact(SessionId("s-packed"), [NewMessage.from_live({"role": "user", "content": "[recap]"})])
        row = store.messages.read_transcript(SessionId("s-cron"))[0]
        assert store.messages.set_user_message_content(SessionId("s-cron"), row.id, "hi s-cron!")
        store.sessions.set_archived(SessionId("s-hook"), True)
        store.sessions.set_hidden(SessionId("s-hidden"), True)
        store.lineage.publish_compression_child(
            SessionId("s-root"), CompressionChild(session_id=SessionId("s-tip"), source="cli"),
            [NewMessage.from_live({"role": "user", "content": "carried on"})], require_compression_lease=False)
    finally:
        store.close()


@pytest.fixture(params=["in_process", "host"])
def loaded(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Path, bool]]:
    home = _home_with_plugins(tmp_path, monkeypatch, {"reader": _PLUGIN}, isolation=request.param)
    manager = plugins.get_plugin_manager()
    manager.discover_and_load(force=True)
    try:
        assert not manager.failed_loads()
        yield home, request.param == "host"
    finally:
        manager.unload()
        if host := manager._running_plugin_host():
            host.shutdown()


def _call(name: str, hosted: bool, **args: object) -> dict[str, object]:
    result = registry.dispatch(name, args, scope=plugins.get_plugin_manager().scope_key)
    assert isinstance(result, str)
    reply = json.loads(result)
    assert isinstance(reply, dict) and "error" not in reply, reply
    assert (reply.pop("pid") != os.getpid()) == hosted
    return reply


def test_session_reads_cover_filters_lineage_paging_and_batches(loaded: tuple[Path, bool]) -> None:
    home, hosted = loaded
    assert _call("read_nothing", hosted) == {"reads": [None, [], [], [], {}, []]}
    assert not (home / "state.db").exists()  # reading never creates the store
    _seed(home)
    assert _call("read_sessions", hosted) == {
        "get": ["cli", 4, True, None],
        "unknown": [None, None, [], []],
        "internal": "kanban",
        "child": "s-root",
        "ended": True,
        "revised": True,
        "lineage": [["s-root", "s-tip"], ["s-root", "s-tip"], ["s-chat"]],
        "plain": ["s-chat", "s-cron", "s-long", "s-none2", "s-packed", "s-tip"],
        "sources": ["s-cron"],
        "one_source": ["s-cron"],
        "no_sources": [],
        "kanban_only": [[], ["s-kanban"]],
        "excluded": ["s-cron", "s-packed"],
        "archived": ["s-hook"],
        "hidden": ["s-hidden"],
        "preview": ["one", None],
        "all": ["one", "two", "three", "four"],
        "pages": [["three", "four"], ["one", "two"], ["one"]],
        "active_page": ["three"],
        "packed": [["early", "late", "[recap]"], ["[recap]"]],
        "message_ids": 4,
        "last": {"s-chat": "four", "s-cron": "hi s-cron!"},
        "users": {"s-chat": "three", "s-cron": "hi s-cron!", "s-long": "buried"},
        "no_roles": {},
        "refused": ["ValueError"] * 4,
    }


def test_a_compressed_tool_run_is_one_conversation(loaded: tuple[Path, bool]) -> None:
    home, hosted = loaded
    store = open_persistence(profile_scope(home=home))
    try:
        store.sessions.create(NewSession(session_id=SessionId("run"), source="tool"))
        for parent, child in (("run", "run-2"), ("run-2", "run-3")):
            store.lineage.publish_compression_child(
                SessionId(parent), CompressionChild(session_id=SessionId(child), source="tool"),
                [NewMessage.from_live({"role": "user", "content": "go on"})], require_compression_lease=False)
        store.sessions.create(NewSession(session_id=SessionId("open"), source="tool"))
        store.sessions.create(NewSession(session_id=SessionId("fork"), source="tool", parent_session_id=SessionId("open")))
    finally:
        store.close()
    run = ["run", "run-2", "run-3"]
    assert _call("read_lineages", hosted, ids=[*run, "open", "fork"]) == {
        "chains": {"run": run, "run-2": run, "run-3": run, "open": ["open"], "fork": ["fork"]}}


def test_last_messages_answers_what_the_chat_shows(loaded: tuple[Path, bool]) -> None:
    home, hosted = loaded
    summary = f"{SUMMARY_PREFIX}\nearlier work\n\n{_SUMMARY_END_MARKER}"
    question: dict[str, object] = {"role": "user", "content": "question"}
    answer: dict[str, object] = {"role": "assistant", "content": "answer"}
    call = {"id": "c1", "type": "function", "function": {"name": "web", "arguments": "{}"}}
    photo: dict[str, object] = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}
    chats: dict[str, Any] = {
        "hidden": [question, answer, {"role": "user", "content": "scaffold", "display_kind": "hidden"}],
        "notice": [question, answer, {"role": "user", "content": "[System: model switched]"}],
        "calling": [question, answer, {"role": "assistant", "content": "", "tool_calls": [call]}],
        "summary": [question, answer, {"role": "user", "content": summary}],
        "carrier": [question, answer, {"role": "user", "content": f"{summary}\n\nstill here?", "display_kind": "hidden"}],
        "steered": [question, answer, {"role": "user", "display_kind": "steer",
                                       "content": f"{STEER_MARKER_OPEN}\nuse blue\n{STEER_MARKER_CLOSE}"}],
        "photo": [question, answer, photo],
        "only-hidden": [{"role": "user", "content": "scaffold", "display_kind": "hidden"}],
        "buried": [question, answer, *({"role": "user", "content": f"s{n}", "display_kind": "hidden"} for n in range(45))],
        "parent": [question, answer],
    }
    store = open_persistence(profile_scope(home=home))
    try:
        for session_id, rows in chats.items():
            store.sessions.create(NewSession(session_id=SessionId(session_id), source="cli"))
            for row in rows:
                store.messages.append(SessionId(session_id), NewMessage.from_live(row))
        store.lineage.publish_compression_child(
            SessionId("parent"), CompressionChild(session_id=SessionId("fresh"), source="cli"),
            [NewMessage.from_live({"role": "user", "content": summary})], require_compression_lease=False)
    finally:
        store.close()
    said, asked = ["assistant", "answer"], ["user", "question"]
    shown = {"carrier": ["user", "still here?"], "steered": ["user", "use blue"], "photo": ["user", ""]}
    plain = ("hidden", "notice", "calling", "summary", "buried", "parent", "fresh")
    assert _call("read_last", hosted, ids=[*chats, "fresh"]) == {
        "any": {**dict.fromkeys(plain, said), **shown}, "user": {**dict.fromkeys(plain, asked), **shown}}


def test_last_messages_shows_a_skill_command_as_typed(loaded: tuple[Path, bool], monkeypatch: pytest.MonkeyPatch) -> None:
    home, hosted = loaded
    monkeypatch.setattr(skill_commands, "get_interactive_skill_commands", lambda: {"/work": {"skill_dir": "work"}})
    monkeypatch.setattr(skill_commands, "_load_skill_payload",
                        lambda *args, **kwargs: ({"name": "work", "content": "BODY FOR THE MODEL"}, None, "work"))
    store = open_persistence(profile_scope(home=home))
    try:
        for session_id, instruction in (("asked", "fix it"), ("bare", "")):
            expanded = skill_commands.build_skill_invocation_message("/work", instruction)
            assert expanded and "BODY FOR THE MODEL" in expanded
            store.sessions.create(NewSession(session_id=SessionId(session_id), source="cli"))
            store.messages.append(SessionId(session_id), NewMessage.from_live({"role": "user", "content": expanded}))
    finally:
        store.close()
    typed = {"asked": ["user", "/work fix it"], "bare": ["user", "/work"]}
    assert _call("read_last", hosted, ids=["asked", "bare"]) == {"any": typed, "user": typed}


def test_a_role_search_does_not_load_tool_output(loaded: tuple[Path, bool], monkeypatch: pytest.MonkeyPatch) -> None:
    home, hosted = loaded
    store = open_persistence(profile_scope(home=home))
    try:
        store.sessions.create(NewSession(session_id=SessionId("long"), source="cli"))
        store.messages.append(SessionId("long"), NewMessage.from_live({"role": "user", "content": "question"}))
        for n in range(30):
            store.messages.append(SessionId("long"), NewMessage.from_live(
                {"role": "tool", "content": f"{n} " + "x" * 50_000, "tool_name": "web", "tool_call_id": f"c{n}"}))
    finally:
        store.close()
    sizes: list[int] = []
    read = SQLiteMessageRepository.read_transcript_page

    def spy(self: SQLiteMessageRepository, session_id: SessionId, request: TranscriptRead) -> TranscriptPage:
        page = read(self, session_id, request)
        if request.tool_preview_chars is not None:
            sizes.append(sum(len(str(row.content)) for row in page.rows))
        return page

    monkeypatch.setattr(SQLiteMessageRepository, "read_transcript_page", spy)
    reply = _call("read_last", hosted, ids=["long"])
    assert reply["user"] == {"long": ["user", "question"]}
    assert "x" * 50_000 in json.dumps(reply["any"])  # asked for any role, the tool row is whole
    assert len(sizes) == 2 and sum(sizes) < 50_000


def test_a_listing_does_not_load_prompts_for_compressed_chats(
    loaded: tuple[Path, bool], monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, hosted = loaded
    _seed(home)
    full_reads: list[str] = []
    read = SQLiteSessionRepository.get

    def spy(self: SQLiteSessionRepository, session_id: SessionId) -> object:
        full_reads.append(session_id)
        return read(self, session_id)

    monkeypatch.setattr(SQLiteSessionRepository, "get", spy)
    assert _call("read_tip", hosted)["rows"]
    assert full_reads == ["s-tip"]  # the tool's own get(), none from list()


def test_an_edited_compressed_conversation_lists_what_get_returns(loaded: tuple[Path, bool]) -> None:
    home, hosted = loaded
    _seed(home)
    before, _got = _call("read_tip", hosted)["rows"]
    store = open_persistence(profile_scope(home=home))
    try:
        row = store.messages.read_transcript(SessionId("s-tip"))[0]
        assert store.messages.set_user_message_content(SessionId("s-tip"), row.id, "edited")
    finally:
        store.close()
    listed, got = _call("read_tip", hosted)["rows"]
    assert listed == got
    assert (listed[0], listed[1] > before[1], listed[2:]) == ("s-root", True, before[2:])


def test_session_store_failures_reach_the_plugin_as_one_error(
    loaded: tuple[Path, bool], monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, hosted = loaded
    (home / "state.db").write_bytes(b"this is not a database" * 400)
    reply = _call("read_broken", hosted)
    assert reply["caught"] == [8, 8]

    def unavailable(scope: object) -> None:
        raise StoreUnavailable(f"cannot open {home / 'state.db'}")

    monkeypatch.setattr("persistence_assembly.open_persistence", unavailable)
    assert _call("delete_one", hosted) == {"message": reply["message"]}
    assert str(home) not in str(reply["message"]) and "state.db" not in str(reply["message"])


def test_an_unreadable_profile_folder_is_a_store_error(
    loaded: tuple[Path, bool], monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, hosted = loaded

    def denied(scope: object) -> bool:
        raise PermissionError(13, "Permission denied", str(home / "state.db"))

    monkeypatch.setattr("persistence_assembly.store_exists", denied)
    reply = _call("read_broken", hosted)
    assert reply["caught"] == [8, 8]
    assert _call("delete_one", hosted) == {"message": reply["message"]}
    assert str(home) not in str(reply["message"]) and "state.db" not in str(reply["message"])


@pytest.mark.platforms("posix")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads any folder")
def test_a_blocked_profile_folder_does_not_read_as_empty(loaded: tuple[Path, bool]) -> None:
    home, hosted = loaded
    _seed(home)
    home.chmod(0)
    try:
        reply = _call("read_broken", hosted)
        assert reply["caught"] == [8, 8]
        assert _call("delete_one", hosted) == {"message": reply["message"]}
    finally:
        home.chmod(0o700)
    assert str(home) not in str(reply["message"])


def test_cron_jobs_named_paused_and_previewed(loaded: tuple[Path, bool]) -> None:
    home, hosted = loaded
    users = create_job(prompt="water", schedule="1h", name="plants", deliver="telegram:42")
    for _ in range(2):
        create_job(prompt="p", schedule="1h", name="twins", owner_plugin="reader")
    reply = _call("use_cron", hosted, foreign=users["id"], twin="twins")
    made_id, state, next_run, zone, reason, output = reply["made"]
    assert [state, next_run, zone, reason] == ["paused", None, "Asia/Tokyo", "needs approval"]
    assert Path(output) == home / "cron" / "output" / made_id
    assert reply["resumed"] == ["scheduled", None]
    first, second, prompt = reply["named"]
    assert first == second and prompt == "answer"
    assert reply["theirs"] != users["id"]
    assert reply["ambiguous"] is True and reply["get"] == [None, None]
    upcoming, past = reply["preview"]
    assert past is None
    fires = datetime.fromisoformat(upcoming)
    assert (fires.hour, fires.utcoffset().total_seconds()) == (9, 9 * 3600)
    assert reply["refused"] == ["ValueError"] * 4
    assert reply["delivery"] == [None, [], ["telegram"], None]
    assert reply["allowed"] is False
    stored = {job["id"]: job for job in load_jobs()}
    assert len(stored) == 6
    assert [stored[made_id]["enabled_toolsets"], stored[first]["enabled_toolsets"]] == [["web"], []]
    assert stored[first]["owner_plugin"] == "reader"

    token = enter_cron_execution({"id": "nightly", "deliver": "telegram:42"}, "run-1", {"source": "builtin"})
    try:
        assert _call("cron_in_run", hosted) == {"delivery": ["telegram"], "refused": "PermissionError"}
    finally:
        exit_cron_execution(token)


def test_an_existing_named_job_is_registered_again(loaded: tuple[Path, bool], monkeypatch: pytest.MonkeyPatch) -> None:
    _home, hosted = loaded
    create_job(prompt="p", schedule="1h", name="follow up", owner_plugin="reader")
    registered: list[object] = []

    class Scheduler:
        def register_job(self, job: dict[str, object]) -> None:
            registered.append(job["name"])
            raise ConnectionError("offline")

        def on_jobs_changed(self) -> None:
            pass

    monkeypatch.setattr("cron.scheduler_provider.effective_cron_scheduler", lambda *a, **k: Scheduler())
    refused = str(_call("use_cron_again", hosted)["refused"])
    assert refused in {"RuntimeError", "PluginHostError"}  # both are RuntimeError to the plugin
    assert registered == ["follow up"]
    assert len(load_jobs()) == 1


def test_call_facts_come_from_the_calling_context(loaded: tuple[Path, bool], monkeypatch: pytest.MonkeyPatch) -> None:
    _home, hosted = loaded
    quiet = {"source": "", "platform": "", "fork": "", "origin": None, "client": None, "viewers": [], "webhook": None,
             "child": [False, False], "kanban": None, "prefix": "hermes"}
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    platforms = _call("call_facts", hosted)
    assert platforms.pop("platforms") == {}
    assert platforms == quiet

    scope = plugins.get_plugin_manager().scope_key
    entry = PlatformEntry(name="probe-chat", label="Probe", adapter_factory=lambda config: None, check_fn=lambda: True,
                          source="plugin", plugin_name="probe-plugin")
    platform_registry.register(entry, scope=scope)
    platform_registry.register(PlatformEntry(name="probe-away", label="Away", adapter_factory=lambda config: None,
                                             check_fn=lambda: True, plugin_name="away"), scope="/another/profile")
    imported: list[str] = []
    platform_registry.register_deferred("probe-later", lambda: imported.append("loaded"), scope=scope)
    monkeypatch.setenv("HERMES_KANBAN_TASK", "task-7")
    viewer = {"name": "desk", "kind": "desktop", "idle_seconds": 2.5, "basis": "page", "can_alert": True, "connection_id": "c1"}
    for name, value in (("session_viewers", [viewer]), ("turn_client", {"name": "phone", "kind": "mobile"}),
                        ("turn_origin", "kanban_wake"), ("webhook_delivery_platforms", ("push",)),
                        ("fork_origin", "side_question"), ("session_source", "tui")):
        monkeypatch.setattr(f"hermes_cli.plugin_session.{name}", lambda value=value: value)
    tokens = set_session_vars(platform="local", chat_id="desk-1", session_key="k")
    try:
        assert _call("call_facts", hosted) == {
            "source": "tui", "platform": "local", "fork": "side_question", "origin": "kanban_wake",
            "client": {"name": "phone", "version": None, "kind": "mobile"}, "viewers": [viewer], "webhook": ["push"],
            "child": [False, False], "kanban": "task-7", "prefix": "hermes",
            "platforms": {"probe-chat": "probe-plugin", "probe-later": ""},
        }
        with delegated_child_context("child"):
            child = _call("call_facts", hosted)
        assert [child["child"], child["kanban"]] == [[True, True], None]
        assert imported == []
    finally:
        clear_session_vars(tokens)
        for name, owner in (("probe-chat", scope), ("probe-later", scope), ("probe-away", "/another/profile")):
            platform_registry.unregister(name, scope=owner)


def test_a_named_profile_keeps_its_prefix_and_creates_a_named_job_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _home_with_plugins(tmp_path, monkeypatch, {}, isolation="in_process")
    home = root / "profiles" / "work"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("{}\n")
    manifest = plugins.PluginManifest(name="demo", path=str(home / "plugins/demo"))

    def services() -> Services:  # a tool and a dashboard backend each hold a context of their own
        return bind_services(PluginContext(manifest, plugins.PluginManager(scope_key=str(home), owner_home=home)))

    assert services().cli_prefix == "hermes -p work"
    together = threading.Barrier(4)

    def ensure(bound: Services) -> str:
        together.wait(timeout=30)
        return bound.cron.ensure_named("follow up", "in 1h", "answer").id

    with ThreadPoolExecutor(4) as pool:
        made = set(pool.map(ensure, [services() for _ in range(4)]))
    assert len(made) == 1 and [job.id for job in services().cron.list()] == list(made)
    assert load_jobs() == []  # the default profile, bound here, got nothing


def test_configure_sqlite_follows_the_profiles_journal_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {}, isolation="in_process")
    with (home / "config.yaml").open("a") as config:
        config.write("database: {journal_mode: delete}\n")
    connection = sqlite3.connect(tmp_path / "own.db")
    try:
        assert configure_sqlite(connection, label="plugin-data/reader/own.db") == "delete"
        assert connection.execute("PRAGMA journal_mode").fetchone() == ("delete",)
    finally:
        connection.close()


def test_the_memory_delimiter_is_the_one_hermes_writes() -> None:
    from tools.memory_tool_store import ENTRY_DELIMITER

    assert CURATED_MEMORY_DELIMITER == ENTRY_DELIMITER


def test_dashboard_types_load_from_the_sdk_only_when_read() -> None:
    script = (
        "import sys, hermes_sdk.services as s\n"
        "assert not [m for m in sys.modules if m.split('.')[0] in {'hermes_cli', 'gateway', 'cron', 'sqlite_support'}]\n"
        "assert not {'fastapi', 'sqlite3'} & set(sys.modules)\n"
        "from hermes_cli import plugin_events as e\n"
        "assert (s.DashboardServices, s.DashboardBackend, s.RegisteredPlatform) == "
        "(e.DashboardServices, e.DashboardBackend, e.RegisteredPlatform)\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)


def test_fakes_answer_the_new_members_until_disposed() -> None:
    viewer = ClientPresence(name="desk", idle_seconds=1.0)
    session = FakeSession("s", source="tui", platform="local", turn_client=ClientInfo("phone"), viewers=[viewer],
                          turn_origin="kanban_wake", fork_origin="side_question", webhook_delivery_platforms=["push"],
                          delegated_child=True, kanban_task_id="task-7")
    fake = FakeServices(session=session, profile="work")
    services, bound = fake.to_services(), session.to_session_service()
    assert services.cli_prefix == "hermes -p work"
    assert (bound.source, bound.platform, bound.fork_origin, bound.turn_origin) == ("tui", "local", "side_question", "kanban_wake")
    assert (bound.turn_client, bound.viewers, bound.webhook_delivery_platforms) == (ClientInfo("phone"), (viewer,), ("push",))
    assert bound.in_delegated_child() and bound.kanban_task_id == "task-7"
    unsupplied = (
        lambda: services.sessions.get("s"), lambda: services.sessions.lineage("s"),
        lambda: services.sessions.last_messages(["s"]), lambda: services.sessions.original_messages("s", ["uid"]),
        lambda: services.cron.get("j"),
        lambda: services.cron.ensure_named("n", "1h", "p"), lambda: services.cron.preview_next_run("1h"),
        lambda: services.cron.delivery_platforms(), lambda: services.cron.agent_scheduling_allowed,
    )
    for call in unsupplied:
        with pytest.raises(RuntimeError, match="Supply a test implementation"):
            call()
    fake.dispose()
    for call in (*unsupplied, lambda: services.cli_prefix, lambda: bound.source, lambda: bound.viewers,
                 lambda: bound.in_delegated_child()):
        with pytest.raises(RuntimeError, match="disposed"):
            call()


def test_a_session_service_built_without_facts_reads_as_outside_a_turn() -> None:
    def unused(*args: object) -> None:
        return None

    session = SessionService("s", unused, unused, unused, unused, unused, unused, unused)  # type: ignore[arg-type]
    assert (session.source, session.platform, session.fork_origin) == ("", "", "")
    assert (session.turn_origin, session.turn_client, session.kanban_task_id) == (None, None, None)
    assert (session.viewers, session.webhook_delivery_platforms, session.in_delegated_child()) == ((), None, False)
