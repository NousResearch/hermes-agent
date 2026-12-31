"""``SessionReader.record_delivery``: a notification channel saves a delivery as its own session, through the real
plugin loader (both isolation modes), the gateway's real control socket and the real store."""

import asyncio
import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_yaml as yaml
from gateway import run as gateway_run
from gateway.config import Platform, PlatformConfig
from gateway.delivery_record import INLINE_TEXT_BYTES, MAX_TEXT_BYTES, record_delivery, staged_text
from gateway.outbound.send import _send_to_platform
from gateway.run_bootstrap import _start_gateway_start_control_socket
from hermes_cli import plugins
from hermes_sdk.services import SessionStoreError
from hermes_sdk.testing import FakeServices
from persistence.conversation.sessions import SessionQuery
from persistence.core.errors import StoreUnavailable
from persistence.sqlite.conversation.messages import SQLiteMessageRepository
from persistence_assembly import open_persistence_reader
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


def _install(home: Path, tier: str | None) -> None:
    (home / "plugins" / "ferry" / "plugin.yaml").write_text(yaml.safe_dump(
        {"name": "ferry", "version": "1.0", "kind": "platform"}), encoding="utf-8")
    if tier is not None:
        repo, sha = "https://github.com/example/ferry", "a" * 40
        (home / "plugins" / ".install-metadata.json").write_text(json.dumps({"ferry": {
            "source": repo, "revision": sha, "pinned": True,
            "catalog": {"name": "ferry", "repo": repo, "tier": tier, "pin": sha, "sha": sha}}}), encoding="utf-8")


@pytest.fixture(params=["in_process", "host"])
def load(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[..., Path]]:
    managers = []

    def start(tier: str | None = "verified", extra: tuple[str, ...] = ()) -> Path:
        source = _PLUGIN.replace("*EXTRA", "".join(f"{name!r}, " for name in extra))
        home = _home_with_plugins(tmp_path, monkeypatch, {"ferry": source}, isolation=request.param)
        _install(home, tier)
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
def _gateway(home: Path) -> Iterator[None]:
    """The control socket a real gateway start binds, on its own loop as in another process."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    server = asyncio.run_coroutine_threadsafe(_start_gateway_start_control_socket(_runner(home)), loop).result(30)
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


@pytest.mark.parametrize("tier", ["community", None])
def test_other_installs_are_refused(load: Callable[..., Path], tier: str | None) -> None:
    home = load(tier)
    with _gateway(home):
        [(kind, message)] = _record({"text": "hello"})
    assert kind == "PermissionError" and "at tier verified or official" in message
    assert _stored(home) == {}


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


def test_the_fake_asks_for_an_implementation() -> None:
    with pytest.raises(RuntimeError, match="Supply a test implementation"):
        FakeServices().to_services().sessions.record_delivery("x")
