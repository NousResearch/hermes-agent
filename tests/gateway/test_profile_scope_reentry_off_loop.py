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
@pytest.mark.parametrize("secrets_section", ["", "secrets:\n  command:\n    enabled: false\n"],
                         ids=["loaded", "pending"])
async def test_photon_file_check_reads_no_profile_file_on_the_loop(profile_home, monkeypatch, secrets_section):
    """Photon checks a file's sender on its only reader: whether the receiving bot's secrets are loaded, and its
    policy, are read off the loop. A section with no active source never counts as loaded, so there the policy
    prepared last answers."""
    from unittest.mock import AsyncMock

    from agent import secret_scope
    from gateway import profile_scope_prefetch as prefetch
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.pairing import PairingStore
    from gateway.run import GatewayRunner
    from plugins.platforms.photon.adapter import PhotonAdapter

    root, photon, user = profile_home.parent.parent, Platform("photon"), "+15550001111"
    config = profile_home / "config.yaml"
    config.write_text("terminal:\n  backend: local\n" + secrets_section, encoding="utf-8")
    (profile_home / ".env").write_text(f"PHOTON_ALLOWED_USERS={user}\n", encoding="utf-8")
    for key, value in {"HERMES_HOME": str(root), "PHOTON_PROJECT_ID": "p", "PHOTON_PROJECT_SECRET": "s"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr("hermes_cli.profiles.profiles_to_serve",
                        lambda *_a, **_k: [("default", root), ("coder", profile_home)])
    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", lambda name: root / "profiles" / name)
    bot = PhotonAdapter(PlatformConfig(enabled=True, token="", extra={}))
    runner = bot.gateway_runner = object.__new__(GatewayRunner)
    runner.config, runner.adapters = GatewayConfig(multiplex_profiles=True), {}
    runner.pairing_store, runner.pairing_stores = PairingStore(profile="default"), {}
    runner._primary_profile_name, runner._profile_adapters = "default", {"coder": {photon: bot}}
    bot.handle_message = AsyncMock()
    bot.set_owner_profile("coder")

    async def send_file(message_id):
        await bot._dispatch_inbound({
            "messageId": message_id, "space": {"id": user, "type": "dm", "phone": user}, "sender": {"id": user},
            "content": {"type": "attachment", "name": "n.pdf", "mimeType": "application/pdf", "data": "aGVsZA=="}})

    was = secret_scope.is_multiplex_active()
    secret_scope.set_multiplex_active(True)
    try:
        await prefetch.prepare_profile_scope(profile_home)
        await send_file("first")  # a booted gateway has discovered its plugins already
        await asyncio.gather(*prefetch._REFRESHING.values())
        config.write_text(config.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8")
        _WATCH.update(thread=threading.get_ident(), opens=[])
        await send_file("second")
    finally:
        opens, _WATCH["thread"] = list(_WATCH["opens"]), None
        secret_scope.set_multiplex_active(was)
        await asyncio.gather(*prefetch._REFRESHING.values())

    assert [bool(call.args[0].media_urls) for call in bot.handle_message.await_args_list] == [True, True]
    assert opens == [], f"the event loop read the profile's files: {opens}"
