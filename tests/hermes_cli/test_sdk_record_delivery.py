"""``SessionReader.record_delivery``: a notification channel saves a delivery as its own session, through the real
plugin loader (both isolation modes), the gateway's real control socket and the real store."""

import asyncio
import importlib
import json
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_yaml as yaml
from gateway import delivery_record
from gateway import run as gateway_run
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.delivery_record import INLINE_TEXT_BYTES, MAX_TEXT_BYTES, record_delivery, staged_text
from gateway.outbound.send import _send_to_platform
from gateway.run_bootstrap import _start_gateway_start_control_socket
from gateway.session import SessionStore
from gateway.session_authority import initialize_session_authority
from gateway.session_controls import AuthorityConnection
from hermes_cli import plugins
from hermes_cli.main import _latest_session_id
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from hermes_sdk.services import SessionStoreError
from hermes_sdk.testing import FakeServices
from persistence.conversation.sessions import SessionQuery
from persistence.core.errors import StoreUnavailable
from persistence.housekeeping.maintenance import PruneCriteria
from persistence.sqlite.conversation.messages import SQLiteMessageRepository
from persistence.sqlite.conversation.sessions import SQLiteSessionRepository
from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.registry import registry

pytestmark = pytest.mark.platforms("posix")  # the control socket; Windows serves the same handler over a pipe

_PLUGIN = """
from dataclasses import asdict
from hermes_sdk import Plugin, ToolCall
from hermes_sdk.platform import Platform, Receipt, SendPolicy

plugin = Plugin()


async def deliver(services, message):
    facts = dict(message.metadata or {})
    linked = facts.get("session_id")
    if linked is None:
        linked = services.sessions.record_delivery(message.text, title="Notice", scheduled="job_id" in facts).session_id
    return Receipt(True, message_id=linked)


for name in ("ferry", *EXTRA):
    plugin.platform(Platform(name=name, label=name, available=lambda: True, create=lambda services: None,
                             standalone_send=deliver, send_policy=SendPolicy(text_direct=False)))


@plugin.tool
def record(ctx: ToolCall, calls: list[dict]):
    rows = []
    for options in calls:
        try:
            rows.append(asdict(ctx.services.sessions.record_delivery(options.pop("text"), **options)))
        except Exception as error:
            rows.append([type(error).__name__, str(error)])
    return {"rows": rows}
"""


_SHA = "a" * 40
_GIT_RECORD = {"source": "https://github.com/example/ferry", "revision": _SHA, "pinned": True}
_COMMUNITY = {**_GIT_RECORD, "catalog": {
    "name": "ferry", "repo": _GIT_RECORD["source"], "tier": "community", "pin": _SHA, "sha": _SHA}}


def _source(*names: str) -> str:
    return _PLUGIN.replace('"ferry", *EXTRA', "".join(f"{name!r}, " for name in names))


@pytest.fixture(params=["in_process", "host"])
def load(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[..., Path]]:
    managers = []

    def start(record: dict | None = None, extra: tuple[str, ...] = (), **others: str) -> Path:
        sources = {"ferry": _source("ferry", *extra)} | others
        home = _home_with_plugins(tmp_path, monkeypatch, sources, isolation=request.param)
        for name in sources:
            (home / "plugins" / name / "plugin.yaml").write_text(yaml.safe_dump(
                {"name": name, "version": "1.0", "kind": "platform"}), encoding="utf-8")
        if record is not None:
            (home / "plugins" / ".install-metadata.json").write_text(json.dumps({"ferry": record}), encoding="utf-8")
        manager = plugins.get_plugin_manager()
        manager.discover_and_load(force=True)
        managers.append(manager)
        assert not manager.failed_loads()
        return home

    yield start
    for manager in managers:
        manager.unload()
        if host := manager._running_plugin_host():
            host.shutdown()


def _runner(home: Path, served: dict[str, Path] | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        session_runtime_descriptor={}, session_ticket_store=None, session_control_server=None, _draining=False,
        _primary_platform_home=lambda: home, _served_profile_homes=served or {})


@contextmanager
def _gateway(home: Path, served: dict[str, Path] | None = None) -> Iterator[None]:
    """The control socket a real gateway start binds, on its own loop as in another process."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    starting = _start_gateway_start_control_socket(_runner(home, served))
    server = asyncio.run_coroutine_threadsafe(starting, loop).result(30)
    assert server is not None
    try:
        yield
    finally:
        asyncio.run_coroutine_threadsafe(server.stop(), loop).result(30)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(10)
        loop.close()


def _record(*calls: dict[str, object]) -> list:
    result = registry.dispatch("record", {"calls": list(calls)}, scope=plugins.get_plugin_manager().scope_key)
    assert isinstance(result, str)
    reply = json.loads(result)
    assert "rows" in reply, reply
    return reply["rows"]


def _stored(home: Path) -> dict[str, tuple[str, str | None, list[tuple[str, object]]]]:
    if not (home / "state.db").exists():
        return {}
    with open_persistence_reader(home) as store:
        return {str(entry.session.session_id): (
            entry.session.source, entry.session.title,
            [(row.role, row.content) for row in store.messages.read_transcript(entry.session.session_id)])
            for entry in store.sessions.list_sessions(SessionQuery())}


def test_a_delivery_is_saved_by_the_serving_gateway(load: Callable[..., Path]) -> None:
    home = load()
    longest = "é" * (MAX_TEXT_BYTES // 2)
    inline = "i" * INLINE_TEXT_BYTES
    with _gateway(home):
        rows = _record({"text": "All good.\nDétails", "title": "Backup"},
                       {"text": "again", "title": "Backup", "scheduled": True},
                       {"text": longest}, {"text": "chat", "title": "Bot Chat"}, {"text": "long", "title": "x" * 300},
                       {"text": inline}, {"text": inline + "i"})
    assert all(row["session_id"].startswith("ferry_delivery_") for row in rows)
    assert all(len(row["session_id"].removeprefix("ferry_delivery_")) == 32 for row in rows)
    assert [(row["source"], row["title"], row["message_count"]) for row in rows] == [
        ("ferry", "Backup", 1), ("cron", "Backup #2", 1), ("ferry", None, 1), ("ferry", "Bot Chat #2", 1),
        ("ferry", "x" * 80, 1), ("ferry", None, 1), ("ferry", None, 1)]
    texts = ("All good.\nDétails", "again", longest, "chat", "long", inline, inline + "i")
    assert _stored(home) == {row["session_id"]: (row["source"], row["title"], [("assistant", text)])
                             for row, text in zip(rows, texts)}
    assert not list((home / "runtime").glob("delivery-*"))


def test_title_is_shortened_before_the_socket_request(load: Callable[..., Path]) -> None:
    home = load()
    report = "x" * INLINE_TEXT_BYTES
    with _gateway(home):
        [row] = _record({"text": report, "title": report})
    assert isinstance(row, dict), row
    assert _stored(home) == {row["session_id"]: ("ferry", report[:80], [("assistant", report)])}


def test_without_a_gateway_nothing_is_saved(load: Callable[..., Path]) -> None:
    home = load()
    for kind, message in _record({"text": "hello"}, {"text": "x" * MAX_TEXT_BYTES}):
        assert kind == SessionStoreError.__name__ and "no running gateway serves this profile" in message
    assert not (home / "state.db").exists() and not list(home.rglob("delivery-*"))


@pytest.mark.parametrize("record", [
    pytest.param(None, id="local"), pytest.param(_GIT_RECORD, id="git-url"), pytest.param(_COMMUNITY, id="community")])
def test_any_install_can_save_wherever_it_came_from(load: Callable[..., Path], record: dict | None) -> None:
    home = load(record)
    with _gateway(home):
        [row] = _record({"text": "hello"})
    assert isinstance(row, dict), row
    assert _stored(home) == {row["session_id"]: ("ferry", None, [("assistant", "hello")])}


def test_another_plugins_or_a_builtin_platform_is_refused(load: Callable[..., Path]) -> None:
    home = load(barge=_source("barge").replace("def record(", "def record_barge("))
    names = ("barge", "telegram", "cli", "cron", "Ferry", "../ferry", "")
    with _gateway(home):
        rows = _record(*({"text": "x", "platform": name} for name in names))
    assert rows == [["PermissionError", f"ferry did not register the platform {name!r}"] for name in names]
    assert _stored(home) == {}


_OWN_SOURCES = ("cli", "tui", "gui", "desktop", "oneshot", "tool", "acp", "local", "cron", "kanban", "subagent")


def _reserved(name: str) -> str:
    return f"Hermes uses the name {name!r} for its own sessions, so no delivery can be saved for a platform called that"


def test_a_platform_named_like_a_hermes_source_is_refused_over_the_socket(load: Callable[..., Path]) -> None:
    names = _OWN_SOURCES
    home = load(extra=names)
    with _gateway(home):
        rows = _record(*({"text": "x", "platform": name, "scheduled": flag} for name in names for flag in (False, True)))
        assert rows == [["PermissionError", _reserved(name)] for name in names for _flag in (False, True)]
        assert _stored(home) == {}
        [plain, scheduled] = _record({"text": "x", "platform": "ferry"},
                                     {"text": "x", "platform": "ferry", "scheduled": True})
    assert (plain["source"], scheduled["source"]) == ("ferry", "cron")


def test_the_gateway_ignores_case_in_a_reserved_name(tmp_path: Path) -> None:
    for name in ("CLI", "Cron", "SubAgent"):
        assert record_delivery(_runner(tmp_path), _params(tmp_path, platform=name)) == {
            "error": _reserved(name), "outcome": "refused"}
    assert _stored(tmp_path) == {}


def test_a_platform_named_cli_is_refused_inside_the_gateway(
    load: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    home = load(ferry=_source("cli"))
    runner = _runner(home)
    monkeypatch.setattr(gateway_run, "_gateway_runner_ref", lambda: runner)
    assert _record({"text": "x"}, {"text": "x", "platform": "cli"}) == [["PermissionError", _reserved("cli")]] * 2
    assert _stored(home) == {}


@pytest.mark.parametrize("name", ["cli", "oneshot", "tui"])
def test_continue_never_picks_a_delivery(load: Callable[..., Path], name: str) -> None:
    """``hermes --continue`` keeps the user's own session, though the delivery is newer."""
    home = load(ferry=_source(name))
    with open_persistence(profile_scope(home=home)) as store:
        seed_session(store, "mine", "tui" if name == "tui" else "cli")
        seed_messages(store, "mine", {"role": "user", "content": "hi"})
    with _gateway(home):
        _record({"text": "x", "title": "Looks like a chat"})
    assert _latest_session_id(use_tui=name == "tui") == "mine"


def test_a_plugin_that_replaces_a_builtin_adapter_still_saves(load: Callable[..., Path]) -> None:
    home = load(ferry=_source("telegram"))
    with _gateway(home):
        [row] = _record({"text": "x"})
    assert isinstance(row, dict) and row["source"] == "telegram" and list(_stored(home)) == [row["session_id"]]


def test_a_platform_another_plugin_took_over_is_refused(load: Callable[..., Path]) -> None:
    home = load(zebra=_source("ferry").replace("def record(", "def record_zebra("))
    with _gateway(home):
        rows = _record({"text": "x"}, {"text": "x", "platform": "ferry"})
    assert [kind for kind, _message in rows] == ["PermissionError"] * 2 and _stored(home) == {}


def test_the_plugins_own_profile_is_written_whichever_is_active(load: Callable[..., Path]) -> None:
    home = load()
    other = home / "profiles" / "other"
    other.mkdir(parents=True)
    scope = plugins.get_plugin_manager().scope_key
    calls = [{"text": "hello"}, {"text": "hello", "home": str(other)}]
    with _gateway(home, {"other": other}):
        token = set_hermes_home_override(other)
        try:
            result = registry.dispatch("record", {"calls": calls}, scope=scope)
        finally:
            reset_hermes_home_override(token)
    assert isinstance(result, str)
    row, refused = json.loads(result)["rows"]
    assert refused[0] == "TypeError" and list(_stored(home)) == [row["session_id"]] and _stored(other) == {}


def test_only_an_owned_platform_and_bounded_text(load: Callable[..., Path]) -> None:
    home = load(extra=("skiff",))
    with _gateway(home):
        *refused, saved = _record(
            {"text": "x", "platform": "telegram"}, {"text": "x"}, {"text": " ", "platform": "skiff"},
            {"text": "x" * (MAX_TEXT_BYTES + 1), "platform": "skiff"}, {"text": "ok", "platform": "skiff"})
    assert [kind for kind, _message in refused] == ["PermissionError", "ValueError", "ValueError", "ValueError"]
    assert saved["source"] == "skiff" and list(_stored(home)) == [saved["session_id"]]


def test_the_standalone_sender_records_or_links(load: Callable[..., Path]) -> None:
    """The path of ``hermes send`` and of a cron run outside the gateway."""
    home = load()

    def send(**facts: object) -> str:
        config = PlatformConfig(enabled=True)
        result = asyncio.run(_send_to_platform(Platform("ferry"), config, "me", "report", **facts))
        assert result.get("success"), result
        return str(result["message_id"])

    with _gateway(home):
        sent, cron = send(), send(job_id="j1")
        assert send(job_id="j1", session_id="cron_run_7") == "cron_run_7"  # the run's own session: no copy
    assert {sid: row[:2] for sid, row in _stored(home).items()} == {
        sent: ("ferry", "Notice"), cron: ("cron", "Notice #2")}


def test_inside_the_gateway_the_loop_never_waits_on_its_own_socket(
    load: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    home = load()
    runner = _runner(home)
    monkeypatch.setattr(gateway_run, "_gateway_runner_ref", lambda: runner)

    text = "x" * MAX_TEXT_BYTES

    async def on_the_loop() -> list:
        server = await _start_gateway_start_control_socket(runner)
        assert server is not None
        try:
            return _record({"text": text})
        finally:
            await server.stop()

    [row] = asyncio.run(on_the_loop())
    assert _stored(home) == {row["session_id"]: ("ferry", None, [("assistant", text)])}


def _params(profile: Path, **changes: object) -> dict[str, object]:
    return {"home": str(profile), "platform": "ferry", "text": "aGk=", "title": None, "scheduled": False, **changes}


def test_a_served_profile_gets_its_own_row_and_an_unserved_one_none(tmp_path: Path) -> None:
    primary, work, other = tmp_path / "root", tmp_path / "root/profiles/work", tmp_path / "root/profiles/other"
    for home in (primary, work, other):
        home.mkdir(parents=True)
    runner = _runner(primary, {"work": work})
    session = record_delivery(runner, _params(work))["session"]
    assert isinstance(session, dict) and list(_stored(work)) == [session["session_id"]]
    assert record_delivery(runner, _params(other)) == {"error": "this gateway does not serve the profile"}
    for bad in ({"platform": "../x"}, {"platform": None}, {"text": "%"}, {"text": ""}, {"title": 3}, {"home": None}):
        assert set(record_delivery(runner, _params(primary, **bad))) == {"error"}
    assert _stored(primary) == _stored(other) == {}


def test_only_a_private_staged_file_is_read(tmp_path: Path) -> None:
    runner, runtime = _runner(tmp_path), tmp_path / "runtime"
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")
    with staged_text(tmp_path, b"whole report") as field:
        staged = runtime / str(field["text_file"])
        assert staged.stat().st_mode & 0o777 == 0o600
        assert "session" in record_delivery(runner, _params(tmp_path, **field))
        (runtime / "delivery-hard.txt").hardlink_to(staged)
        assert set(record_delivery(runner, _params(tmp_path, **field))) == {"error"}
    assert not staged.exists()
    (runtime / "delivery-link.txt").symlink_to(tmp_path / "secret.txt")
    (runtime / "delivery-dir.txt").mkdir()
    (runtime / "delivery-big.txt").write_bytes(b"x" * (MAX_TEXT_BYTES + 1))
    (runtime / "delivery-bad.txt").write_bytes(b"\xff")
    for name in ("delivery-link.txt", "delivery-dir.txt", "delivery-big.txt", "delivery-bad.txt", "delivery-gone.txt",
                 "../secret.txt", str(tmp_path / "secret.txt"), 7):
        assert set(record_delivery(runner, _params(tmp_path, text_file=name))) == {"error"}, name
    assert [row[2] for row in _stored(tmp_path).values()] == [[("assistant", "whole report")]]


def test_a_failed_save_leaves_no_empty_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_args: object, **_kwargs: object) -> None:
        raise StoreUnavailable("/secret/state.db is locked")

    monkeypatch.setattr(SQLiteMessageRepository, "append", broken)
    answer = record_delivery(_runner(tmp_path), _params(tmp_path))
    assert answer == {"error": "the profile's session store is unavailable"}
    assert _stored(tmp_path) == {}


_LEAK = "/secret/state.db"
_FAILURES = [StoreUnavailable(_LEAK), OSError(5, "I/O error", _LEAK), sqlite3.OperationalError(_LEAK)]


def _fail(monkeypatch: pytest.MonkeyPatch, owner: object, name: str, error: Exception) -> None:
    def broken(*_args: object, **_kwargs: object) -> None:
        raise error

    monkeypatch.setattr(owner, name, broken)


@pytest.mark.parametrize("error", _FAILURES, ids=lambda error: type(error).__name__)
@pytest.mark.parametrize("owner, name", [
    ("persistence_assembly", "open_persistence"), (SQLiteSessionRepository, "create"),
    (SQLiteMessageRepository, "append")], ids=["open", "create", "append"])
def test_a_store_failure_is_the_documented_error_without_paths(
    load: Callable[..., Path], monkeypatch: pytest.MonkeyPatch, owner: object, name: str, error: Exception
) -> None:
    home = load()
    with _gateway(home), monkeypatch.context() as patch:
        _fail(patch, importlib.import_module(owner) if isinstance(owner, str) else owner, name, error)
        [answer] = _record({"text": "hello"})
    assert answer == ["SessionStoreError",
                      "The delivery was not saved: the profile's session store is unavailable"]
    assert _stored(home) == {}


@pytest.mark.parametrize("error", _FAILURES, ids=lambda error: type(error).__name__)
def test_a_failed_last_active_read_still_returns_the_saved_row(
    load: Callable[..., Path], monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    home = load()
    with _gateway(home), monkeypatch.context() as patch:
        _fail(patch, SQLiteSessionRepository, "last_active", error)
        [row] = _record({"text": "hello"})
    assert isinstance(row, dict), row
    assert row["last_active"] is None and list(_stored(home)) == [row["session_id"]]


@pytest.mark.parametrize("error", [*_FAILURES, None], ids=lambda error: type(error).__name__)
def test_an_unreadable_saved_row_is_reported_as_saved(
    load: Callable[..., Path], monkeypatch: pytest.MonkeyPatch, error: Exception | None
) -> None:
    home = load()
    with _gateway(home), monkeypatch.context() as patch:
        if error is None:
            patch.setattr(SQLiteSessionRepository, "get", lambda *_args: None)
        else:
            _fail(patch, SQLiteSessionRepository, "get", error)
        [(kind, message)] = _record({"text": "hello"})
    [saved] = _stored(home)
    assert (kind, message) == (
        "SessionStoreError", f"The delivery was saved: its session {saved} could not be read back")


def test_a_gateway_that_does_not_answer_leaves_the_save_unconfirmed(
    load: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    home = load()
    with _gateway(home), monkeypatch.context() as patch:
        _fail(patch, delivery_record, "record_delivery", RuntimeError(_LEAK))
        [(kind, message)] = _record({"text": "hello"})
    assert kind == "SessionStoreError" and message.startswith("The save of the delivery is unconfirmed: ")
    assert "not saved" not in message and _LEAK not in message


def test_a_failed_end_leaves_no_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_args: object, **_kwargs: object) -> None:
        raise StoreUnavailable("/secret/state.db is locked")

    monkeypatch.setattr(SQLiteSessionRepository, "end", broken)
    assert set(record_delivery(_runner(tmp_path), _params(tmp_path))) == {"error"}
    assert _stored(tmp_path) == {}


@pytest.mark.parametrize("owner, name, transcript", [
    (SQLiteMessageRepository, "append", []), (SQLiteSessionRepository, "end", [("assistant", "hello")])],
    ids=["append", "end"])
def test_a_failed_cleanup_leaves_the_save_unconfirmed(
    load: Callable[..., Path], monkeypatch: pytest.MonkeyPatch, owner: object, name: str, transcript: list
) -> None:
    home = load()
    with _gateway(home), monkeypatch.context() as patch:
        _fail(patch, owner, name, StoreUnavailable(_LEAK))
        _fail(patch, SQLiteSessionRepository, "discard_unadmitted", StoreUnavailable(_LEAK))
        [(kind, message)] = _record({"text": "hello"})
    assert list(_stored(home).values()) == [("ferry", None, transcript)]
    assert kind == "SessionStoreError" and message.startswith("The save of the delivery is unconfirmed: ")
    assert "not saved" not in message and _LEAK not in message


@pytest.mark.asyncio
async def test_a_saved_delivery_is_ended_yet_opens_lists_and_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retention prunes only ended sessions. A client still finds the delivery, opens it and replies in it."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(gateway_run, "_load_gateway_config", lambda: {
        "model": {"default": "m1", "provider": "openrouter"}, "platform_toolsets": {"cli": []}})
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    db = store.persistence
    runner = SimpleNamespace(
        session_store=store, _session_db=db, adapters={}, _draining=False, _cached_agent_for=lambda route: None,
        _adapter_for_source=lambda source: None, _primary_platform_home=lambda: tmp_path, _served_profile_homes={})
    replied, unread = (record_delivery(runner, _params(tmp_path))["session"] for _ in range(2))
    assert isinstance(replied, dict) and isinstance(unread, dict)
    sid = replied["session_id"]
    assert replied["ended_at"] is not None and set(_stored(tmp_path)) == {sid, unread["session_id"]}

    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id="i")
    client = AuthorityConnection(authority, object(), {
        "user_id": "owner", "provider": "local", "profile_id": str(tmp_path), "instance_id": "i"})
    turns = []

    async def execute(_authority: object, ref: object, _row: object) -> str:
        routed = store.get_or_create_session(authority.sessions[sid].source).session_id
        turns.append((routed, db.sessions.get(sid).ended_at))
        return "ok"

    monkeypatch.setattr("gateway.session_finite.execute_finite_admission", execute)

    async def ask(method: str, **params: object) -> dict:
        reply = await client.dispatch({"id": 1, "method": method, "params": params})
        assert "result" in reply, reply
        return reply["result"]

    try:
        listed = await ask("session.list", scope="stored")
        assert {sid, unread["session_id"]} <= {row["id"] for row in listed["sessions"]}
        opened = await ask("session.resume", session_id=sid)
        assert opened["session_id"] == sid and [row["content"] for row in opened["messages"]] == ["hi"]
        await ask("prompt.submit", session_id=sid, text="and then?", submission_id="s1")
        await authority.sessions[sid].task
        assert turns == [(sid, None)]  # the turn ran in this session, reopened
        due = db.maintenance.list_prune_candidates(older_than_days=0, criteria=PruneCriteria())
        assert [str(row.session_id) for row in due] == [unread["session_id"]]
    finally:
        await client.close()


def test_the_fake_asks_for_an_implementation() -> None:
    with pytest.raises(RuntimeError, match="Supply a test implementation"):
        FakeServices().to_services().sessions.record_delivery("x")
