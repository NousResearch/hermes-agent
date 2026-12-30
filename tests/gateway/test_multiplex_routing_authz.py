"""Routing/authorization invariants for a multiplexed gateway (#104933, #103717).

Every test builds a bare ``GatewayRunner`` with stub adapters against a temp ``HERMES_HOME`` and
exercises the real resolvers (no patched predicates).
"""

import asyncio
import threading
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.pairing import PairingStore
from gateway.platforms.base import BasePlatformAdapter
from gateway.profile_routing import parse_profile_routes
from gateway.session import SessionSource


class _Stub(BasePlatformAdapter):
    pass


_Stub.__abstractmethods__ = frozenset()


def _stub(platform, runner, label):
    adapter = _Stub.__new__(_Stub)
    adapter.platform, adapter.gateway_runner, adapter.label = platform, runner, label
    adapter._pending_messages, adapter._active_sessions = {}, {}
    return adapter


@pytest.fixture
def mux(tmp_path, monkeypatch):
    """Default home allows user 777; profile ``ops`` is a shared-bot satellite; ``team_b`` owns a bot."""
    from agent import secret_scope
    from gateway.run import GatewayRunner

    home = tmp_path / "hh"
    for name in ("ops", "team_b"):
        (home / "profiles" / name).mkdir(parents=True)
    (home / ".env").write_text("TELEGRAM_ALLOWED_USERS=777\n")
    (home / "profiles" / "team_b" / ".env").write_text("TELEGRAM_ALLOWED_USERS=72719239\n")
    (home / "profiles" / "ops" / ".env").write_text("")
    monkeypatch.setenv("HERMES_HOME", str(home))
    for key in ("TELEGRAM_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS", "GATEWAY_ALLOWED_USERS"):
        monkeypatch.delenv(key, raising=False)
    prev = secret_scope.is_multiplex_active()
    secret_scope.set_multiplex_active(True)

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(multiplex_profiles=True)
    runner.config.platforms = {Platform.TELEGRAM: PlatformConfig(enabled=True, extra={})}
    runner.config.profile_routes = parse_profile_routes(
        [{"name": "admin-dm", "platform": "telegram", "profile": "ops", "chat_id": "72719239"}])
    runner.pairing_store = PairingStore(profile="default")
    runner.pairing_stores = {}
    runner._primary_profile_name = "default"
    primary = _stub(Platform.TELEGRAM, runner, "PRIMARY")
    team_b = _stub(Platform.TELEGRAM, runner, "TEAM_B")
    team_b.set_owner_profile("team_b")
    runner.adapters = {Platform.TELEGRAM: primary}
    runner._profile_adapters = {"team_b": {Platform.TELEGRAM: team_b}, "ops": {}}
    served = [("default", home), ("ops", home / "profiles" / "ops"), ("team_b", home / "profiles" / "team_b")]
    with patch("hermes_cli.profiles.profiles_to_serve", return_value=served), \
            patch("hermes_cli.profiles.get_profile_dir", side_effect=lambda n: home / "profiles" / n), \
            patch("hermes_cli.profiles.profile_exists", return_value=True):
        yield SimpleNamespace(runner=runner, home=home, primary=primary, team_b=team_b)
    secret_scope.set_multiplex_active(prev)


def test_shared_bot_route_does_not_hijack_dedicated_secondary_bot(mux):
    """A chat_id route for the shared bot must not re-home the same user's DM with team_b's own bot;
    the same DM to the shared bot still routes to ``ops`` (#104933)."""
    via_team_b = mux.team_b.build_source(chat_id="72719239", chat_type="dm", user_id="72719239")
    assert via_team_b.profile == "team_b"
    assert mux.runner._session_key_for_source(via_team_b) == "agent:team_b:telegram:dm:72719239"
    via_primary = mux.primary.build_source(chat_id="72719239", chat_type="dm", user_id="72719239")
    assert via_primary.profile == "ops"


def test_secondary_busy_followup_authorized_against_its_own_allowlist(mux):
    """The busy-session handler of a secondary adapter must run under that profile's scope, so its
    owner (absent from the default allowlist) is admitted (#103717)."""
    from agent import secret_scope

    seen = {}

    async def _busy(event, session_key):
        seen["scoped"] = secret_scope.current_secret_scope() is not None
        return mux.runner._is_user_authorized(event.source)

    mux.runner._handle_active_session_busy_message = _busy
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="72719239", chat_type="dm", user_id="72719239")
    source._transport_adapter_ref = weakref.ref(mux.team_b)
    handler = mux.runner._make_profile_busy_session_handler("team_b")
    assert asyncio.run(handler(SimpleNamespace(source=source), "k")) is True
    assert seen["scoped"] is True


@pytest.mark.parametrize("reload_during_check", [False, True])
@pytest.mark.parametrize("route_to, paired_in, answered", [
    ("ops", "ops", True), ("ops", "team_b", False), ("unserved", "team_b", False)])
def test_line_postback_on_a_routed_secondary_bot_uses_the_pairing_its_messages_use(
        mux, monkeypatch, route_to, paired_in, answered, reload_during_check):
    """team_b's LINE bot routes this chat elsewhere: a "Get answer" tap follows the routed profile's
    pairings, as the chat's messages do, not team_b's; a route to an unserved profile drops both. A
    reload that invalidates a profile's scope while the tap waits for it changes neither verdict."""
    from unittest.mock import AsyncMock, MagicMock

    from gateway import profile_scope_prefetch, run_profile_scope
    from plugins.platforms.line.adapter import LineAdapter

    line, user = Platform("line"), "Uchat"
    (mux.home / "profiles" / "team_b" / ".env").write_text("GATEWAY_ALLOWED_USERS=Uother\n")
    mux.runner.config.profile_routes = parse_profile_routes(
        [{"name": "r", "platform": "line", "profile": route_to, "chat_id": user, "bot_profile": "team_b"}])
    mux.runner.pairing_stores = {name: PairingStore(profile=name) for name in ("ops", "team_b")}
    store = mux.runner.pairing_stores[paired_in]
    assert store.approve_code("line", store.generate_code("line", user))
    bot = LineAdapter(PlatformConfig(enabled=True, extra={"allowed_users": [user]}))
    bot.gateway_runner, bot._client = mux.runner, MagicMock(reply=AsyncMock(), push=AsyncMock())
    bot.set_owner_profile("team_b")
    bot.set_authorization_check(mux.runner._make_adapter_auth_check(line, profile_name="team_b"))
    mux.runner._profile_adapters["team_b"][line] = bot
    rid = bot._cache.register_pending(user)
    bot._cache.set_ready(rid, "answer")
    message = bot.build_source(chat_id=user, chat_type="dm", user_id=user)
    bot._canonicalize(message)
    accepted = not message.profile_route_rejected and mux.runner._is_user_authorized_for_source(message)
    assert accepted is answered
    if reload_during_check:
        prepare = run_profile_scope.prepare_profile_runtime_scope

        def prepare_across_a_reload(home, *args):
            prepared = prepare(home, *args)
            profile_scope_prefetch._clear_last_prepared(home)
            return prepared

        monkeypatch.setattr(run_profile_scope, "prepare_profile_runtime_scope", prepare_across_a_reload)
    asyncio.run(bot._dispatch_event({
        "type": "postback", "source": {"type": "user", "userId": user}, "replyToken": "t",
        "postback": {"data": f'{{"action": "show_response", "request_id": "{rid}"}}'}}))
    assert bot._client.reply.await_count == int(answered)


def _photon_file_on_routed_team_b_bot(mux, monkeypatch, route_to, paired_in):
    """team_b's Photon bot receives a file in a chat routed to *route_to* from a sender paired with
    *paired_in*: ``(the dispatched event, whether its bytes are on disk)``."""
    import base64
    from unittest.mock import AsyncMock

    from plugins.platforms.photon.adapter import PhotonAdapter

    photon, user = Platform("photon"), "+15550001111"
    monkeypatch.setenv("PHOTON_PROJECT_ID", "p")
    monkeypatch.setenv("PHOTON_PROJECT_SECRET", "s")
    (mux.home / "profiles" / "team_b" / ".env").write_text("GATEWAY_ALLOWED_USERS=+15550009999\n")
    mux.runner.config.profile_routes = parse_profile_routes(
        [{"name": "r", "platform": "photon", "profile": route_to, "chat_id": user, "bot_profile": "team_b"}])
    mux.runner.pairing_stores = {name: PairingStore(profile=name) for name in ("ops", "team_b")}
    store = mux.runner.pairing_stores[paired_in]
    assert store.approve_code("photon", store.generate_code("photon", user))
    bot = PhotonAdapter(PlatformConfig(enabled=True, token="", extra={}))
    bot.gateway_runner, bot.handle_message = mux.runner, AsyncMock()
    bot.set_owner_profile("team_b")
    bot.set_authorization_check(mux.runner._make_adapter_auth_check(photon, profile_name="team_b"))
    mux.runner._profile_adapters["team_b"][photon] = bot
    # The check prepares the receiving bot's profile itself: no scope of the routed runtime around it.
    monkeypatch.setattr(mux.runner, "_async_profile_scope_for_source", None, raising=False)

    asyncio.run(bot._dispatch_inbound({
        "messageId": "m1", "space": {"id": user, "type": "dm", "phone": user}, "sender": {"id": user},
        "content": {"type": "attachment", "name": "notes.pdf", "mimeType": "application/pdf",
                    "data": base64.b64encode(b"routed file").decode("ascii")}}))

    (event,) = (call.args[0] for call in bot.handle_message.await_args_list)
    on_disk = bool([f for f in mux.home.rglob("*") if f.is_file() and f.read_bytes() == b"routed file"])
    assert bool(event.media_urls) is on_disk
    return event, on_disk


@pytest.mark.parametrize("route_to, paired_in, saved", [
    ("ops", "ops", True), ("ops", "team_b", False), ("unserved", "team_b", False)])
def test_photon_file_on_a_routed_secondary_bot_is_saved_for_the_pairing_its_messages_use(
        mux, monkeypatch, caplog, route_to, paired_in, saved):
    """team_b's Photon bot routes this chat elsewhere: its file reaches the media cache exactly when
    the gateway admits the message, which follows the routed profile's pairings, not team_b's. A
    route to a profile that is not served is a refusal, not a check that failed."""
    event, on_disk = _photon_file_on_routed_team_b_bot(mux, monkeypatch, route_to, paired_in)
    assert "Cannot check a sender's access" not in caplog.text
    mux.team_b._canonicalize(event.source)
    admitted = not event.source.profile_route_rejected and mux.runner._is_user_authorized_for_source(event.source)
    assert admitted is saved
    assert on_disk is saved


def test_photon_file_is_not_saved_when_the_receiving_bots_policy_cannot_be_loaded(mux, monkeypatch, caplog):
    """A failed load is not a refusal: the file of a sender the loaded policy would admit is still not
    saved, and a warning says access could not be checked."""
    from gateway import run_profile_scope

    def unavailable(*_args):
        raise OSError("secret source down")

    monkeypatch.setattr(run_profile_scope, "prepare_profile_runtime_scope", unavailable)
    _event, on_disk = _photon_file_on_routed_team_b_bot(mux, monkeypatch, "ops", "ops")
    assert on_disk is False
    assert [r.levelname for r in caplog.records if "Cannot check a sender's access" in r.getMessage()] == ["WARNING"]


def test_mid_turn_authorization_reads_admitting_transport_allowlist(mux):
    """Inside a routed satellite's turn (its scope has no allowlist) ``_is_user_authorized_for_source``
    must admit the shared bot's owner without an ingress stamp — the seam /topic, sibling /stop, plugin
    injection, voice and auto-resume now use."""
    from gateway.run import _profile_runtime_scope

    source = SessionSource(platform=Platform.TELEGRAM, chat_id="777", chat_type="dm", user_id="777", profile="ops")
    source._transport_adapter_ref = weakref.ref(mux.primary)
    with _profile_runtime_scope(mux.home / "profiles" / "ops"):
        assert mux.runner._is_user_authorized(source) is False  # the bug the call sites had
        assert mux.runner._is_user_authorized_for_source(source) is True
    stranger = SessionSource(platform=Platform.TELEGRAM, chat_id="1", chat_type="dm", user_id="1", profile="ops")
    stranger._transport_adapter_ref = weakref.ref(mux.primary)
    with _profile_runtime_scope(mux.home / "profiles" / "ops"):
        assert mux.runner._is_user_authorized_for_source(stranger) is False


def test_shared_bot_satellite_resolves_primary_transport_for_restored_sources(mux):
    """A routed satellite with no bot of its own drains through the primary for restored/cached
    sources (no transport ref); a disconnected secondary that owns a credential stays fail-closed."""
    restored = SessionSource(platform=Platform.TELEGRAM, chat_id="72719239", chat_type="dm", user_id="7", profile="ops")
    assert mux.runner._authorization_adapter(Platform.TELEGRAM, "ops") is mux.primary
    assert mux.runner._delivery_adapter_for(restored) is mux.primary
    assert mux.runner._resolve_injection_adapter("telegram", restored) is mux.primary
    mux.runner._profile_adapters["team_b"] = {}  # team_b's bot is down: never borrow the primary
    assert mux.runner._authorization_adapter(Platform.TELEGRAM, "team_b") is None


def test_completion_preflight_runs_in_target_profile_scope(mux):
    """An async-delegation completion for a secondary session must be classified against THAT
    profile's state.db (the watcher runs unscoped, where the row does not exist → ``terminal``)."""
    from gateway import run as run_module
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    db_home = mux.home / "profiles" / "team_b"
    with open_persistence(profile_scope(home=db_home)) as store:
        seed_session(store, "sess-b", "telegram", session_key="agent:team_b:telegram:dm:1", profile_name="team_b")
    runner = mux.runner
    runner._session_db_pinned = run_module._SESSION_DB_UNPINNED
    runner._session_db_handles, runner._session_db_handles_lock = {}, threading.Lock()
    runner.session_store, runner._session_sources = None, {}
    evt = {"type": "async_delegation", "session_key": "agent:team_b:telegram:dm:1", "parent_session_id": "sess-b"}

    async def _run():
        unscoped = await runner._classify_completion_target("sess-b")
        async with runner._completion_event_scope(evt):
            scoped = await runner._classify_completion_target("sess-b")
        return unscoped, scoped

    assert asyncio.run(_run()) == ("terminal", "deliver")


@pytest.mark.parametrize(("launch_policy", "served_policy"), [(False, True), (True, False)])
def test_raw_api_server_child_notice_follows_the_served_profile_policy(
    tmp_path, monkeypatch, private_db_probe_cleanup, launch_policy, served_policy,
):
    """A served profile's raw api_server session names no profile: the child-process notice policy
    of the profile whose own store holds the session decides, not the launch profile's."""
    import queue
    from typing import cast

    from gateway import run as run_module
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    home = tmp_path / "home"
    served = home / "profiles" / "builder"
    served.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    policy = "delegation:\n  surface_child_process_notifications: {}\ndisplay:\n  background_process_notifications: all\n"
    (home / "config.yaml").write_text(policy.format(str(launch_policy).lower()))
    (served / "config.yaml").write_text(policy.format(str(served_policy).lower()))
    db = open_persistence(profile_scope(home=served))
    seed_session(db, "raw-session", "api_server", profile_name="builder")
    turns = []

    async def api_turn(**kw):
        turns.append((kw["session_id"], kw["profile"]))

    evt = {"type": "watch_match", "session_id": "proc_abcd1234", "session_key": "raw-session",
           "platform": "api_server", "chat_id": "raw-session", "owner_task_id": "sa-child",
           "pattern": "READY", "command": "build", "output": "READY"}

    async def _run():
        with run_module._profile_runtime_scope(home), patch.object(
            run_module, "_multiplex_profile_homes", return_value=[("builder", served)],
        ):
            runner = run_module.GatewayRunner(GatewayConfig(multiplex_profiles=True, sessions_dir=home / "sessions"))
            runner.adapters[Platform.API_SERVER] = cast(BasePlatformAdapter, SimpleNamespace(
                supports_async_delivery=False, run_internal_session_turn=api_turn))
            runner._primary_profile_name = "default"
            runner._profile_adapters = {"builder": {}}
            completions = queue.Queue()
            completions.put(evt)
            try:
                await runner._drain_watch_notifications(completions)
            finally:
                runner.session_store.close_all_db_handles()
                runner.close_all_session_db_handles()

    try:
        asyncio.run(_run())
    finally:
        db.close()
    assert turns == ([("raw-session", "builder")] if served_policy else [])


def _pair(store, user_id):
    code = store.generate_code("telegram", user_id, "")
    assert store.approve_code("telegram", code)


def test_unregistered_secondary_ignores_launch_profile_pairing_grants(mux):
    """A secondary adapter is live before its PairingStore is registered (and stays so when the store
    cannot be created); a grant in the launch profile's store must not authorize its senders, while
    the launch profile and unstamped sources keep using that store."""
    _pair(mux.runner.pairing_store, "555")
    via_team_b = mux.team_b.build_source(chat_id="555", chat_type="dm", user_id="555")
    assert via_team_b.profile == "team_b"
    assert mux.runner._pairing_store_for(via_team_b) is None
    assert mux.runner._is_user_authorized(via_team_b) is False

    unstamped = SessionSource(platform=Platform.TELEGRAM, chat_id="555", chat_type="dm", user_id="555")
    launch = SessionSource(platform=Platform.TELEGRAM, chat_id="555", chat_type="dm", user_id="555",
                           profile="default")
    for source in (unstamped, launch):
        assert mux.runner._pairing_store_for(source) is mux.runner.pairing_store
        assert mux.runner._is_user_authorized(source) is True

    own = PairingStore(profile="team_b")
    mux.runner.pairing_stores["team_b"] = own
    assert mux.runner._is_user_authorized(via_team_b) is False
    _pair(own, "555")
    assert mux.runner._is_user_authorized(via_team_b) is True


def test_sender_authorization_never_waits_for_another_profiles_vault_pull(mux, tmp_path, monkeypatch):
    """#152902: team_b's sender check enters team_b's scope on the event loop while another profile's
    secret-source pull is in flight; it must finish without waiting for that pull."""
    from agent.secret_sources import registry
    from hermes_cli import env_loader

    vault = tmp_path / "vault_home"
    vault.mkdir()
    (vault / "config.yaml").write_text("secrets:\n  command:\n    enabled: true\n    command: \"true\"\n")
    entered, release = threading.Event(), threading.Event()

    def _slow_pull(cfg, home, environ=None):
        entered.set()
        release.wait(timeout=20)
        raise RuntimeError("vault unreachable")

    monkeypatch.setattr(registry, "apply_all", _slow_pull)
    env_loader.reset_secret_source_cache()
    source = mux.team_b.build_source(chat_id="72719239", chat_type="dm", user_id="72719239")
    puller = threading.Thread(target=env_loader.hydrate_profile_secret_sources, args=(vault,), daemon=True)
    puller.start()
    result, done = {}, threading.Event()

    def _authorize():
        result["allowed"] = mux.runner._is_user_authorized_for_source(source)
        done.set()

    try:
        assert entered.wait(timeout=10)
        threading.Thread(target=_authorize, daemon=True).start()
        assert done.wait(timeout=5), "sender authorization waited for another profile's vault pull"
    finally:
        release.set()
        puller.join(timeout=10)
        env_loader.reset_secret_source_cache()
    assert result["allowed"] is True


def _vault_allowlist(mux, monkeypatch):
    """team_b's allowlist comes only from its secret source, which prints ``allow.txt`` (an operator edits
    it, then a reload re-pulls) after ``delay.txt`` seconds; every pull records its thread."""
    from agent.secret_sources import registry
    from hermes_cli import env_loader

    team_b = mux.home / "profiles" / "team_b"
    (team_b / "allow.txt").write_text("TELEGRAM_ALLOWED_USERS=99\n")
    (team_b / "delay.txt").write_text("0")
    (team_b / "config.yaml").write_text(
        "secrets:\n  command:\n    enabled: true\n"
        f"    command: \"sleep $(cat {team_b / 'delay.txt'}); cat {team_b / 'allow.txt'}\"\n")
    (team_b / ".env").write_text("")
    pulls, real = [], registry.apply_all

    def _spy(cfg, home, environ=None):
        pulls.append(threading.current_thread())
        return real(cfg, home, environ=environ)

    monkeypatch.setattr(registry, "apply_all", _spy)
    env_loader.reset_secret_source_cache()
    source = mux.team_b.build_source(chat_id="99", chat_type="dm", user_id="99")
    return team_b, source, pulls


@pytest.mark.platforms("posix")  # the real secrets.command provider resolves nothing on Windows
def test_platform_event_on_a_cold_profile_waits_off_loop_and_is_delivered(mux, monkeypatch):
    """#152902: the secondary platform-event wrapper on a cold profile pulls its secret source off the
    loop, then authorizes the vault-allowlisted sender and dispatches the hook (never on-loop, never dropped)."""
    from hermes_cli import lifecycle

    _, source, pulls = _vault_allowlist(mux, monkeypatch)
    delivered = []
    monkeypatch.setattr(lifecycle, "has_hook", lambda name: name == "gateway_platform_event")
    monkeypatch.setattr(lifecycle, "invoke_hook", lambda name, **kw: delivered.append(kw))
    handler = mux.runner._make_profile_platform_event_handler("team_b")

    async def _run():
        loop_thread = threading.current_thread()
        await handler({"kind": "reaction"}, source)
        return loop_thread

    loop_thread = asyncio.run(_run())
    assert delivered == [{"kind": "reaction"}]
    assert pulls and loop_thread not in pulls


def _photon_bot_on_a_held_vault(mux, monkeypatch):
    """team_b's Photon bot, whose allowlist only its secret source supplies: ``(bot, what reached the
    gateway as (id, saved its file), allow(user ids) for the next pull, gate, pulls)``. A pull waits while
    *gate* is clear."""
    from agent.secret_sources import registry
    from plugins.platforms.photon.adapter import PhotonAdapter

    photon = Platform("photon")
    team_b, _source, pulls = _vault_allowlist(mux, monkeypatch)
    gate, pull = threading.Event(), registry.apply_all
    gate.set()

    def held(*args, **kwargs):
        pulls.append(threading.current_thread())
        assert gate.wait(10)
        return pull(*args, **kwargs)

    monkeypatch.setattr(registry, "apply_all", held)
    monkeypatch.setenv("PHOTON_PROJECT_ID", "p")
    monkeypatch.setenv("PHOTON_PROJECT_SECRET", "s")
    mux.runner.config.profile_routes = []
    bot = PhotonAdapter(PlatformConfig(enabled=True, token="", extra={}))
    seen = []

    async def handle_message(event):
        seen.append((event.message_id, bool(event.media_urls)))

    async def stop_sidecar():
        pass

    bot.gateway_runner, bot.handle_message = mux.runner, handle_message
    monkeypatch.setattr(bot, "_stop_sidecar", stop_sidecar)
    bot.set_owner_profile("team_b")
    bot.set_authorization_check(mux.runner._make_adapter_auth_check(photon, profile_name="team_b"))
    mux.runner._profile_adapters["team_b"][photon] = bot

    def allow(user_ids):
        (team_b / "allow.txt").write_text(f"PHOTON_ALLOWED_USERS={user_ids}\n")

    return bot, seen, allow, gate, pulls


def _photon_line(message_id, content):
    import json

    user = "+15550001111"
    return json.dumps({"messageId": message_id, "space": {"id": user, "type": "dm", "phone": user},
                       "sender": {"id": user}, "content": content})


_PHOTON_FILE = {"type": "attachment", "name": "notes.pdf", "mimeType": "application/pdf", "data": "aGVsZCBmaWxl"}


@pytest.mark.platforms("posix")  # the real secrets.command provider resolves nothing on Windows
@pytest.mark.parametrize("before, after, saved_during, saved_after", [
    (None, "+15550001111", False, True),
    ("+15550001111", "+15550001111", True, True),
    ("+15550009999", "+15550001111", False, True),
    ("+15550001111", "+15550009999", True, False),
], ids=["cold", "still-admitted", "added", "removed"])
def test_photon_file_never_waits_for_a_secret_load(
        mux, monkeypatch, caplog, before, after, saved_during, saved_after):
    """While team_b's secrets load (*before*: the allowlist loaded earlier, *after*: the one being loaded)
    a file, a /stop and a text reach the gateway at once and in order, so a teardown meanwhile finds
    nothing to lose. Only the earlier policy can admit the file; the next one is judged on the new policy."""
    from gateway import profile_scope_prefetch as prefetch
    from hermes_cli import env_loader

    bot, seen, allow, gate, pulls = _photon_bot_on_a_held_vault(mux, monkeypatch)
    team_b = mux.home / "profiles" / "team_b"

    async def _run():
        if before is not None:
            allow(before)
            await prefetch.prepare_profile_scope(team_b)
        allow(after)
        env_loader.reset_secret_source_cache(team_b)
        gate.clear()
        try:
            for message_id, content in [("file", _PHOTON_FILE), ("stop", {"type": "text", "text": "/stop"}),
                                        ("text", {"type": "text", "text": "later"})]:
                await asyncio.wait_for(bot._on_inbound_line(_photon_line(message_id, content)), 5)
            assert seen == [("file", saved_during), ("stop", False), ("text", False)]
            assert threading.current_thread() not in pulls
            await mux.runner._bounded_adapter_teardown(bot, Platform("photon"))
            assert not gate.is_set() and len(seen) == 3
            (refresh,) = prefetch._REFRESHING.values()  # started by the file, for the next message
        finally:
            gate.set()
        await refresh
        await bot._on_inbound_line(_photon_line("next", _PHOTON_FILE))

    asyncio.run(_run())
    assert seen[3:] == [("next", saved_after)]
    # An earlier policy that does not know the sender is no refusal: the log says it could not be checked.
    unchecked = [r for r in caplog.records if "Cannot check a sender's access" in r.getMessage()]
    assert len(unchecked) == int(not saved_during)


@pytest.mark.platforms("posix")  # the real secrets.command provider resolves nothing on Windows
@pytest.mark.parametrize("lands", ["before-the-read", "after-the-read"])
def test_photon_file_does_not_wait_for_a_reload_that_starts_during_its_check(mux, monkeypatch, lands):
    """The policy was loaded when the check began, and a reload drops it before the verdict, while the read of
    the profile's files still waits for a worker or after it: the file is not saved, and the message goes
    on. Neither the reader nor the event loop waits for the source."""
    from gateway import profile_scope_prefetch as prefetch, run_profile_scope
    from hermes_cli import env_loader

    bot, seen, allow, gate, pulls = _photon_bot_on_a_held_vault(mux, monkeypatch)
    team_b = mux.home / "profiles" / "team_b"
    prepare = run_profile_scope.prepare_profile_runtime_scope

    def prepare_across_a_reload(home, *args):
        monkeypatch.setattr(run_profile_scope, "prepare_profile_runtime_scope", prepare)
        prepared = prepare(home, *args) if lands == "after-the-read" else None
        gate.clear()
        env_loader.reset_secret_source_cache(home)
        prefetch._clear_last_prepared(home)
        return prepared or prepare(home, *args)

    async def _run():
        allow("+15550001111")
        await prefetch.prepare_profile_scope(team_b)
        monkeypatch.setattr(run_profile_scope, "prepare_profile_runtime_scope", prepare_across_a_reload)
        try:
            await asyncio.wait_for(bot._on_inbound_line(_photon_line("file", _PHOTON_FILE)), 5)
            assert not gate.is_set() and threading.current_thread() not in pulls
        finally:
            gate.set()
        await asyncio.gather(*prefetch._REFRESHING.values())

    asyncio.run(_run())
    assert seen == [("file", False)]


@pytest.mark.platforms("posix")  # the real secrets.command provider resolves nothing on Windows
@pytest.mark.parametrize("during_the_read, saved", [
    ("a-reload-removes-them", False), ("a-reload-keeps-them", True), ("the-read-fails", False)])
def test_photon_file_is_not_judged_on_a_policy_that_was_replaced_or_failed(mux, monkeypatch, during_the_read, saved):
    """The sender was admitted when the check began. By its verdict a reload has finished, or the profile could
    not be read: this file and one sent during the next load follow the reloaded policy, never the old one."""
    from gateway import profile_scope_prefetch as prefetch, run_profile_scope
    from hermes_cli import env_loader

    bot, seen, allow, gate, _pulls = _photon_bot_on_a_held_vault(mux, monkeypatch)
    team_b = mux.home / "profiles" / "team_b"
    prepare = run_profile_scope.prepare_profile_runtime_scope

    def overtaken(home, *args):
        monkeypatch.setattr(run_profile_scope, "prepare_profile_runtime_scope", prepare)
        if during_the_read == "the-read-fails":
            raise OSError("unreadable")
        prepared = prepare(home, *args)
        allow("+15550001111" if saved else "+15550009999")
        env_loader.reset_secret_source_cache(home)
        env_loader.hydrate_profile_secret_sources(home)
        return prepared

    async def _run():
        allow("+15550001111")
        await prefetch.prepare_profile_scope(team_b)
        monkeypatch.setattr(run_profile_scope, "prepare_profile_runtime_scope", overtaken)
        await bot._on_inbound_line(_photon_line("file", _PHOTON_FILE))
        env_loader.reset_secret_source_cache(team_b)
        gate.clear()
        try:
            await asyncio.wait_for(bot._on_inbound_line(_photon_line("next", _PHOTON_FILE)), 5)
        finally:
            gate.set()
        await asyncio.gather(*prefetch._REFRESHING.values())

    asyncio.run(_run())
    assert seen == [("file", saved), ("next", saved)]


_SENDER_CHANGES = {"added": ("99", "99,77"), "removed": ("99,77", "99"), "unchanged": ("99,77", "99,77")}


@pytest.mark.platforms("posix")  # the real secrets.command provider resolves nothing on Windows
def test_sender_checks_never_deny_on_pending_policy_and_only_unawaited_entries_stall(mux, monkeypatch):
    """#152902, generated over (cold | warm | reloading) x (sender added | removed | unchanged) x (awaited |
    unawaited entry), for sender 77 on team_b's secondary bot, whose allowlist only its secret source
    supplies: a check never denies a sender the loaded policy allows, never allows one it denies once
    loaded, and only an unawaited entry may hold the loop for the pull. Plus the reviewer's Telegram
    paths during a reload that adds 77: group text intake (predicate called unawaited) and the root-DM
    topic transfer (called on its first invocation)."""
    from types import SimpleNamespace as NS

    from gateway import profile_scope_prefetch as prefetch
    from gateway.platforms.helpers import authorization_ready
    from hermes_cli import env_loader
    from hermes_cli.profile_env import invalidate_env_file_cache

    from tests.waiting import async_wait_until

    team_b, _, pulls = _vault_allowlist(mux, monkeypatch)
    adapter = mux.team_b
    adapter.set_authorization_check(mux.runner._make_adapter_auth_check(Platform.TELEGRAM, profile_name="team_b"))

    def policy(ids, delay=0.0):
        (team_b / "allow.txt").write_text(f"TELEGRAM_ALLOWED_USERS={ids}\n")
        (team_b / "delay.txt").write_text(str(delay))

    def reset(cold=False):
        invalidate_env_file_cache()
        env_loader.reset_secret_source_cache(team_b)
        if cold:
            prefetch._LAST_PREPARED.clear()

    async def pull_in_flight():
        """A worker reload (``session_tui_ops``'s pull), returned once its source command is running."""
        started = len(pulls)
        reload = asyncio.ensure_future(asyncio.to_thread(env_loader.hydrate_profile_secret_sources, team_b))
        await async_wait_until(lambda: len(pulls) > started, timeout=10, what="the reload's pull to start")
        return reload

    async def stalled_for(coro):
        gaps, done = [0.0], asyncio.Event()

        async def ticker():
            last = asyncio.get_running_loop().time()
            while not done.is_set():
                await asyncio.sleep(0.02)
                now = asyncio.get_running_loop().time()
                gaps[0], last = max(gaps[0], now - last), now
        tick = asyncio.ensure_future(ticker())
        await asyncio.sleep(0)  # the ticker takes its first timestamp
        result = await coro
        done.set()
        await tick
        return result, gaps[0]

    async def check(awaited):
        if awaited:
            await authorization_ready(adapter)
        return adapter._is_sender_authorized("77", "dm", "77")

    async def case(state, old, new, awaited):
        reload = None
        if state == "cold":
            policy(new, 0.4)
            reset(cold=True)
        else:
            policy(old if state == "reloading" else new)
            reset()
            await asyncio.to_thread(env_loader.hydrate_profile_secret_sources, team_b)
            assert await check(awaited=False) in (True, False)  # a ready bind records the loaded snapshot
            if state == "reloading":
                policy(new, 0.4)
                reset()
                reload = await pull_in_flight()
        verdict, stall = await stalled_for(check(awaited))
        if reload is not None:
            await reload
        loaded = "77" in new.split(",")
        snapshot_allow = state == "reloading" and not awaited and "77" in old.split(",")
        assert verdict is loaded or (verdict is True and snapshot_allow), (state, old, new, awaited, verdict)
        assert await check(awaited) is loaded, ("once loaded", state, old, new, awaited)
        if awaited:
            assert stall < 0.3, ("awaited entry held the loop", state, old, new, stall)

    async def telegram_cases():
        from plugins.platforms.telegram.adapter import TelegramAdapter
        from plugins.platforms.telegram.telegram_topic_transfer import apply_root_dm_topic_transfer
        from gateway.platforms.event import MessageEvent, MessageType

        bot = object.__new__(TelegramAdapter)
        bot.platform, bot.gateway_runner = Platform.TELEGRAM, mux.runner
        bot.config = PlatformConfig(enabled=True, extra={"allow_from": ["99"]})
        bot.set_authorization_check(mux.runner._make_adapter_auth_check(Platform.TELEGRAM, profile_name="team_b"))
        transfers = []

        async def transfer(source):
            transfers.append(source.user_id)
        bot.set_topic_transfer_fn(transfer)
        for intake in (True, False):
            policy("99")
            reset()
            await asyncio.to_thread(env_loader.hydrate_profile_secret_sources, team_b)
            policy("99,77", 0.4)
            reset()
            reload = await pull_in_flight()
            if intake:  # group text from 77 (intake.py): never "Blocked unauthorized user" mid-reload
                group = NS(from_user=NS(id=77, is_bot=False, username=None, first_name="n"),
                           chat=NS(id=-100001, type="group"), text="hello", message_thread_id=None)
                assert bot._is_user_authorized_from_message(group) is True
            else:  # root-DM topic transfer (testcases.py): runs on its first invocation
                event = MessageEvent(text="hello", message_type=MessageType.TEXT,
                                     source=adapter.build_source(chat_id="77", chat_type="dm", user_id="77"))
                await apply_root_dm_topic_transfer(bot, event)
                assert transfers == ["77"]
            await reload

    async def _run():
        policy("99")  # warm-up: first contact loads the platform registry/plugins once, on any path
        await asyncio.to_thread(env_loader.hydrate_profile_secret_sources, team_b)
        await check(awaited=True)
        for state in ("cold", "warm", "reloading"):
            for old, new in _SENDER_CHANGES.values():
                for awaited in (True, False):
                    await case(state, old, new, awaited)
        await telegram_cases()

    asyncio.run(_run())


@pytest.mark.platforms("posix")  # the real secrets.command provider resolves nothing on Windows
def test_off_loop_refresh_config_backend_unavailable_does_not_crash_loop_and_clears_stale_policy(mux, monkeypatch):
    """ConfigBackendUnavailable (a SystemExit) in a background refresh must neither terminate the
    shared gateway event loop nor leave a stale fallback policy cached forever."""
    from gateway import profile_scope_prefetch as prefetch
    from hermes_cli import env_loader
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from hermes_constants import hermes_home_key

    team_b, _source, _pulls = _vault_allowlist(mux, monkeypatch)

    async def _run():
        async with prefetch.prefetched_profile_scopes([team_b]):
            pass
        assert prefetch._last_prepared(team_b) is not None
        env_loader.reset_secret_source_cache(team_b)

        async def _boom(_home, *, fresh=False):
            raise ConfigBackendUnavailable("remote backend unavailable")

        monkeypatch.setattr(prefetch, "prepare_profile_scope", _boom)
        with prefetch.authorization_scope(team_b, hydrate_secrets=False):
            pass
        task = prefetch._REFRESHING.get(hermes_home_key(team_b))
        assert task is not None
        await asyncio.wait_for(task, timeout=5)
        # Event loop survived (SystemExit did not escape) and stale policy was cleared.
        await asyncio.sleep(0)
        assert prefetch._last_prepared(team_b) is None

    asyncio.run(_run())


@pytest.mark.platforms("posix")  # the real secrets.command provider resolves nothing on Windows
def test_async_auth_does_not_admit_on_stale_policy_when_preparation_fails(mux, monkeypatch):
    """When async preparation fails with ConfigBackendUnavailable, authorize_prepared clears
    _LAST_PREPARED and fails closed (returns False) without hydrating inline on the event loop."""
    from gateway import profile_scope_prefetch as prefetch
    from hermes_cli import env_loader
    from hermes_cli.config_backend import ConfigBackendUnavailable

    team_b, source, _pulls = _vault_allowlist(mux, monkeypatch)

    async def _run():
        async with prefetch.prefetched_profile_scopes([team_b]):
            pass
        assert prefetch._last_prepared(team_b) is not None
        env_loader.reset_secret_source_cache(team_b)

        async def _boom(_home, *, fresh=False):
            raise ConfigBackendUnavailable("remote backend unavailable")

        monkeypatch.setattr(prefetch, "prepare_profile_scope", _boom)
        verdict = await prefetch.authorize_prepared(mux.runner, source)
        assert verdict is False
        assert prefetch._last_prepared(team_b) is None

    asyncio.run(_run())
