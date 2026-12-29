"""A profile scope the gateway loop re-enters inside a body that prepared it reads no profile file.

One inbound message or turn enters the same profile's scope many times from synchronous helpers on
the event loop (authorization, media delivery, the agent-run wrapper). Each entry used to re-read the
profile's ``.env`` and ``config.yaml`` there; on an antivirus-scanned Windows disk those reads held
the loop until the liveness watchdog exited the gateway with 75 (#153063).
"""
import asyncio
import gc
import sys
import threading
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli.profile_env import invalidate_env_file_cache
from agent.secret_scope import get_secret
from gateway.run import _async_profile_runtime_scope, _profile_runtime_scope

_WATCH: dict = {"thread": None, "files": (), "opens": []}


def _audit(event, args):
    if event != "open" or threading.get_ident() != _WATCH["thread"] or not args or isinstance(args[0], int):
        return
    if str(args[0]) in _WATCH["files"]:
        _WATCH["opens"].append(str(args[0]))


sys.addaudithook(_audit)


@pytest.fixture
def profile_home(tmp_path):
    home = tmp_path / "profiles" / "coder"
    home.mkdir(parents=True)
    (home / ".env").write_text("PROBE_TOKEN=coder-secret\n", encoding="utf-8")
    (home / "config.yaml").write_text("terminal:\n  backend: local\n", encoding="utf-8")
    _WATCH["files"] = (str(home / ".env"), str(home / "config.yaml"))
    yield home
    _WATCH.update(thread=None, files=(), opens=[])


def _reenter(home: Path) -> str | None:
    """A synchronous helper's bind of *home* (``_under_authorization_profile``, ``_run_agent``)."""
    with _profile_runtime_scope(home):
        return get_secret("PROBE_TOKEN")


@pytest.mark.asyncio
async def test_loop_reentry_of_a_prepared_scope_reads_no_profile_file(profile_home):
    async with _async_profile_runtime_scope(profile_home):
        _WATCH.update(thread=threading.get_ident(), opens=[])
        value = _reenter(profile_home)
        opens, _WATCH["thread"] = list(_WATCH["opens"]), None

    assert value == "coder-secret"
    assert opens == [], f"the event loop re-read the profile's files: {opens}"


@pytest.mark.asyncio
async def test_reentry_after_a_hermes_env_write_reads_the_new_value(profile_home):
    """A record prepared before a Hermes ``.env`` write is never served after it, and a worker
    thread inside the body always reads the files (the loop is the only place the record applies)."""
    async with _async_profile_runtime_scope(profile_home):
        (profile_home / ".env").write_text("PROBE_TOKEN=rotated\n", encoding="utf-8")
        invalidate_env_file_cache(profile_home / ".env")
        assert _reenter(profile_home) == "rotated"
        (profile_home / ".env").write_text("PROBE_TOKEN=rotated-again\n", encoding="utf-8")
        assert await asyncio.to_thread(_reenter, profile_home) == "rotated-again"


@pytest.mark.asyncio
async def test_a_task_spawned_inside_the_body_reads_the_files_afresh(profile_home):
    """A task created inside the body (an authority drain, a watcher) copies its context but is a
    separate activity: it must read the operator's current ``.env``, never the body's snapshot."""
    async with _async_profile_runtime_scope(profile_home):
        (profile_home / ".env").write_text("PROBE_TOKEN=edited-by-operator\n", encoding="utf-8")
        spawned = await asyncio.create_task(_async_reenter(profile_home))
        same_task = _reenter(profile_home)

    assert spawned == "edited-by-operator"
    assert same_task == "coder-secret"  # one activity keeps the snapshot it prepared


async def _async_reenter(home: Path) -> str | None:
    return _reenter(home)


@pytest.mark.asyncio
async def test_reentry_after_a_hermes_config_write_reads_the_new_terminal_policy(profile_home):
    """A record prepared before a Hermes config write is never served after it: media delivery
    inside the same body must see the backend the turn just switched to."""
    from hermes_cli.config import atomic_config_write
    from terminal_backends.terminal_scope import terminal_env

    async with _async_profile_runtime_scope(profile_home):
        await asyncio.to_thread(atomic_config_write, profile_home / "config.yaml", {"terminal": {"backend": "docker"}})
        with _profile_runtime_scope(profile_home):
            backend = terminal_env("TERMINAL_ENV")

    assert backend == "docker"


@pytest.mark.asyncio
async def test_a_chain_of_drained_follow_ups_keeps_no_finished_turn_alive(profile_home):
    """The adapter drain starts each follow-up from inside its predecessor, copying its context.
    Thirty chained turns must not keep the thirty finished tasks (and their prepared secrets)."""
    from tests.gateway.test_busy_followup_guard_release import _Adapter, _event
    from agent.prepared_scopes import _PREPARED

    adapter = _Adapter()
    adapter.gateway_runner = SimpleNamespace(
        config=SimpleNamespace(multiplex_profiles=True),
        _authorization_home_for_source=lambda _s: profile_home,
        _resolve_profile_home_for_source=lambda _s: profile_home)
    key = adapter._event_session_key(_event("0"))
    sizes, tasks, done = [], [], asyncio.Event()

    async def handler(event):
        sizes.append(len(_PREPARED.get()))
        tasks.append(weakref.ref(asyncio.current_task()))
        turn = int(event.text)
        if turn < 30:
            adapter._pending_messages[key] = _event(str(turn + 1))
        else:
            done.set()

    adapter._message_handler = handler
    adapter._start_session_processing(_event("0"), key)
    try:
        await asyncio.wait_for(done.wait(), 10)
        gc.collect()
        retained = sum(ref() is not None for ref in tasks[:-1])
    finally:
        await adapter.cancel_background_tasks()

    assert len(tasks) == 31
    assert retained <= 1, f"{retained} finished follow-up tasks are still alive"
    assert sizes[-1] == sizes[0], f"prepared records grew along the chain: {sizes}"


@pytest.mark.asyncio
async def test_a_config_outage_while_prefetching_is_left_to_the_body(profile_home, monkeypatch):
    """``ConfigBackendUnavailable`` is a ``SystemExit`` the message task contains to one turn. Raised
    while prefetching (before that task's handler exists) it must not escape: the scope stays
    unprepared and the body's own bind meets the outage where it is handled."""
    import gateway.run as gateway_run
    from gateway.profile_scope_prefetch import prefetched_profile_scopes
    from hermes_cli.config_backend import ConfigBackendUnavailable

    def outage(_home):
        raise ConfigBackendUnavailable("remote config backend unreachable")

    monkeypatch.setattr(gateway_run, "_load_profile_secret_scope", outage)
    async with prefetched_profile_scopes([profile_home]):
        _WATCH.update(thread=threading.get_ident(), opens=[])
        assert _reenter(profile_home) == "coder-secret"  # read inline, as without the prefetch
        assert _WATCH["opens"], "an unprepared home is read by the body's own bind"


@pytest.mark.asyncio
async def test_a_home_that_cannot_be_keyed_leaves_the_prefetch_best_effort():
    """A prefetch is best effort: a home whose preparation fails before it can even be keyed (an
    unknown ``~user``) is left to the body's own bind, never raised out of the prefetch."""
    from gateway.profile_scope_prefetch import prefetched_profile_scopes

    async with prefetched_profile_scopes([Path("~no-such-user-164109/profile")]):
        pass

@pytest.mark.asyncio
async def test_a_failed_fresh_prefetch_never_serves_the_older_record(profile_home, monkeypatch):
    """A fresh re-read that fails leaves its home unprepared, as any failed preparation does: the body's
    own bind reads it, and the record an enclosing prefetch made before the edit never answers."""
    import gateway.run as gateway_run
    from gateway.profile_scope_prefetch import prefetched_profile_scopes
    from hermes_cli.config_backend import ConfigBackendUnavailable

    def outage(_home):
        raise ConfigBackendUnavailable("remote config backend unreachable")

    async with prefetched_profile_scopes([profile_home]):
        (profile_home / ".env").write_text("PROBE_TOKEN=externally-revoked\n", encoding="utf-8")
        monkeypatch.setattr(gateway_run, "_load_profile_secret_scope", outage)
        async with prefetched_profile_scopes([profile_home], fresh=True):
            value = _reenter(profile_home)

    assert value == "externally-revoked", "a failed fresh re-read served the record made before the edit"

@pytest.mark.asyncio
async def test_fresh_prefetch_observes_external_env_edit_off_loop(profile_home):
    """After an async network yield (e.g. role reauthorization), a fresh prefetch reloads external
    ``.env`` edits in a worker thread without reading profile files on the event loop."""
    from gateway.profile_scope_prefetch import prefetched_profile_scopes

    async with prefetched_profile_scopes([profile_home]):
        (profile_home / ".env").write_text("PROBE_TOKEN=externally-revoked\n", encoding="utf-8")
        _WATCH.update(thread=threading.get_ident(), opens=[])  # the re-read itself, too, stays off the loop
        async with prefetched_profile_scopes([profile_home], fresh=True):
            value = _reenter(profile_home)
        opens, _WATCH["thread"] = list(_WATCH["opens"]), None

    assert value == "externally-revoked"
    assert opens == [], f"the event loop read profile files during fresh prefetch reentry: {opens}"


@pytest.mark.asyncio
async def test_line_button_tap_reads_no_profile_file_on_the_loop(profile_home, monkeypatch):
    """LINE answers a "Get answer" tap in its webhook, outside the message task that prepares scopes, so
    the tap's own access check must prepare the launch profile's scope off the loop."""
    from unittest.mock import AsyncMock, MagicMock

    from agent import secret_scope
    from gateway.config import GatewayConfig, PlatformConfig
    from gateway.pairing import PairingStore
    from gateway.run import GatewayRunner
    from plugins.platforms.line.adapter import LineAdapter

    (profile_home / ".env").write_text("LINE_ALLOWED_USERS=Uchat\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    monkeypatch.setenv("GATEWAY_ALLOWED_USERS", "Uother")
    bot = LineAdapter(PlatformConfig(enabled=True, extra={"allowed_users": ["Uchat"]}))
    bot._client = MagicMock(reply=AsyncMock(), push=AsyncMock())
    runner = bot.gateway_runner = object.__new__(GatewayRunner)
    runner.config, runner.adapters, runner.pairing_store = GatewayConfig(), {bot.platform: bot}, PairingStore()
    rid = bot._cache.register_pending("Uchat")
    bot._cache.set_ready(rid, "answer")
    was = secret_scope.is_multiplex_active()
    secret_scope.set_multiplex_active(True)
    try:
        with runner._standalone_launch_scope():  # a booted gateway has discovered its plugins already
            runner._is_user_authorized_for_source(bot.build_source(chat_id="Uchat", chat_type="dm", user_id="Uchat"))
        _WATCH.update(thread=threading.get_ident(), opens=[])
        await bot._dispatch_event({
            "type": "postback", "source": {"type": "user", "userId": "Uchat"}, "replyToken": "t",
            "postback": {"data": f'{{"action": "show_response", "request_id": "{rid}"}}'}})
    finally:
        opens, _WATCH["thread"] = list(_WATCH["opens"]), None
        secret_scope.set_multiplex_active(was)

    bot._client.reply.assert_awaited_once()
    assert opens == [], f"the event loop read the profile's files: {opens}"


@pytest.mark.asyncio
async def test_a_turn_starts_on_its_own_profile_while_settings_are_saved(profile_home, monkeypatch):
    """#178522: saves landing during both preparation attempts must not fail the admitted turn. It runs on
    its own profile's values, read off the loop, and records nothing for later bodies."""
    from agent.prepared_scopes import prepared_for
    from gateway import run_profile_scope
    from hermes_cli.config_backend import write_config_key

    other = profile_home.parent / "writer"
    other.mkdir()
    (other / ".env").write_text("PROBE_TOKEN=writer-secret\n", encoding="utf-8")
    real, saves = run_profile_scope.prepare_profile_runtime_scope, []

    def prepare_during_a_save(*args, **kwargs):
        saves.append(1)
        write_config_key(other / "config.yaml", "display.skin", f"skin-{len(saves)}")
        return real(*args, **kwargs)

    monkeypatch.setattr(run_profile_scope, "prepare_profile_runtime_scope", prepare_during_a_save)
    _WATCH.update(thread=threading.get_ident(), files=(str(profile_home / ".env"), str(profile_home / "config.yaml")), opens=[])
    try:
        async with _async_profile_runtime_scope(profile_home):
            opens, _WATCH["thread"] = list(_WATCH["opens"]), None
            assert get_secret("PROBE_TOKEN") == "coder-secret"
            assert prepared_for(profile_home) is None
    finally:
        _WATCH["thread"] = None

    assert len(saves) >= 2
    assert opens == [], f"the event loop read the profile's files: {opens}"


@pytest.mark.asyncio
async def test_cache_expiry_compaction_builds_profile_scope_off_the_loop(profile_home):
    """Cache-expiry compaction is a background task with no prepared scope: entering the
    chat's profile scope must not read its ``.env``/``config.yaml`` on the event loop,
    where a stalled open blocks liveness probes until the watchdog exits (#178889)."""
    from gateway.run import GatewayRunner

    seen = {}

    async def compact_claimed(key, entry, live_agent, action):
        seen["secret"] = get_secret("PROBE_TOKEN")

    runner = SimpleNamespace(
        config=SimpleNamespace(multiplex_profiles=True),
        _resolve_profile_home_for_source=lambda _s: profile_home,
        _cache_expiry_route=lambda _k: (None, entry, None),
        _compact_claimed_session=compact_claimed,
    )
    runner._profile_scope_key_for_source = GatewayRunner._profile_scope_key_for_source.__get__(runner)
    runner._async_profile_scope_for_source = GatewayRunner._async_profile_scope_for_source.__get__(runner)
    runner._profile_scope_for_source = GatewayRunner._profile_scope_for_source.__get__(runner)
    runner._standalone_launch_scope = GatewayRunner._standalone_launch_scope
    entry = SimpleNamespace(
        origin=SimpleNamespace(platform="slack", chat_id="C1"), session_id="s1")
    live_agent = SimpleNamespace(session_id="s1")

    _WATCH.update(thread=threading.get_ident(), opens=[])
    try:
        await GatewayRunner._compact_before_cache_expiry(
            runner, "k", live_agent, asyncio.Semaphore(1))
    finally:
        opens, _WATCH["thread"] = list(_WATCH["opens"]), None

    assert seen["secret"] == "coder-secret"
    assert opens == [], f"the event loop read the profile's files: {opens}"


@pytest.mark.asyncio
async def test_background_scope_falls_back_uncached_when_preparation_is_invalidated(
        profile_home, monkeypatch):
    """Background work (``/bg``, compaction, heartbeat) has no retry of its own: a preparation
    invalidated by concurrent config/``.env`` writes must bind a fresh uncached scope built off
    the loop, not drop the work silently, and record nothing for later bodies."""
    from gateway import profile_scope_prefetch as prefetch
    from agent.prepared_scopes import prepared_for
    from gateway.run import GatewayRunner

    async def invalidated(_home, *, fresh=False):
        raise prefetch._ScopeInvalidatedError("profile scope generation changed during preparation")

    monkeypatch.setattr(prefetch, "prepare_profile_scope", invalidated)
    runner = SimpleNamespace(
        config=SimpleNamespace(multiplex_profiles=True),
        _resolve_profile_home_for_source=lambda _s: profile_home)
    runner._profile_scope_key_for_source = GatewayRunner._profile_scope_key_for_source.__get__(runner)
    runner._async_profile_scope_for_source = GatewayRunner._async_profile_scope_for_source.__get__(runner)
    source = SimpleNamespace(platform="slack", chat_id="C1")

    _WATCH.update(thread=threading.get_ident(), opens=[])
    try:
        async with runner._async_profile_scope_for_source(source, uncached_fallback=True):
            opens, _WATCH["thread"] = list(_WATCH["opens"]), None
            value = get_secret("PROBE_TOKEN")
    finally:
        _WATCH["thread"] = None

    assert value == "coder-secret"  # the work still runs on the right profile's secrets
    assert opens == [], f"the event loop read the profile's files preparing the fallback: {opens}"
    assert prepared_for(profile_home) is None
