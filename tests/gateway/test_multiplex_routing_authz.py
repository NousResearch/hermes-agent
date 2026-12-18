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
    """#152902: team_b's sender check enters team_b's scope on the event loop. It must finish without
    waiting for another profile's secret-source pull, nor for team_b's OWN pull while team_b is cold
    (that pull runs on a worker thread for the next check; the .env allowlist still admits)."""
    from pathlib import Path

    from agent.secret_sources import registry
    from hermes_cli import env_loader

    command = "secrets:\n  command:\n    enabled: true\n    command: \"true\"\n"
    vault = tmp_path / "vault_home"
    vault.mkdir()
    for home in (vault, mux.home / "profiles" / "team_b"):
        (home / "config.yaml").write_text(command)
    entered, release = {"vault_home": threading.Event(), "team_b": threading.Event()}, threading.Event()

    def _slow_pull(cfg, home, environ=None):
        entered[Path(home).name].set()
        release.wait(timeout=20)
        raise RuntimeError("vault unreachable")

    monkeypatch.setattr(registry, "apply_all", _slow_pull)
    env_loader.reset_secret_source_cache()
    source = mux.team_b.build_source(chat_id="72719239", chat_type="dm", user_id="72719239")
    puller = threading.Thread(target=env_loader.hydrate_profile_secret_sources, args=(vault,), daemon=True)
    puller.start()
    result, done = {}, threading.Event()

    async def _authorize_on_loop():
        result["allowed"] = mux.runner._is_user_authorized_for_source(source)

    def _authorize():
        asyncio.run(_authorize_on_loop())
        done.set()

    try:
        assert entered["vault_home"].wait(timeout=10)
        threading.Thread(target=_authorize, daemon=True).start()
        assert done.wait(timeout=5), "sender authorization waited for a vault pull on the event loop"
        assert entered["team_b"].wait(timeout=10), "the cold transport's own pull never started off-loop"
    finally:
        release.set()
        puller.join(timeout=10)
        env_loader.reset_secret_source_cache()
    assert result["allowed"] is True


def test_busy_followup_pulls_a_reset_source_backed_allowlist_before_judging_it(mux, monkeypatch, caplog):
    """#152902 review: a busy follow-up arrives on the adapter's busy handler, not the inbound path. When
    the transport's allowlist comes only from a secret source and a reset (a cron fire) dropped it, the
    handler prepares the transport scope off-loop first, so an allowed sender is not dropped."""
    from types import SimpleNamespace as NS

    from agent.secret_sources import registry
    from gateway.run import GatewayRunner
    from hermes_cli import env_loader

    team_b_home = mux.home / "profiles" / "team_b"
    (team_b_home / ".env").write_text("")
    (team_b_home / "config.yaml").write_text("secrets:\n  command:\n    enabled: true\n    command: \"true\"\n")

    def _apply_all(cfg, home, environ=None):
        environ["TELEGRAM_ALLOWED_USERS"] = "72719239"
        ok = NS(name="fake", result=NS(ok=True), skipped_existing=())
        return NS(sources=[ok], provenance={"TELEGRAM_ALLOWED_USERS": NS(source="fake", authoritative=True)})

    monkeypatch.setattr(registry, "apply_all", _apply_all)
    env_loader.reset_secret_source_cache()
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="72719239", chat_type="dm", user_id="72719239")
    source._transport_adapter_ref = weakref.ref(mux.team_b)
    event = NS(source=source, internal=False, allow_gateway_control=False)
    verdicts, real_check = [], mux.runner._is_user_authorized_for_source

    def _recording(src, **kwargs):
        verdicts.append(real_check(src, **kwargs))
        return verdicts[-1]

    mux.runner._is_user_authorized_for_source = _recording
    try:
        with caplog.at_level("WARNING", logger="gateway.run"):
            try:
                asyncio.run(GatewayRunner._handle_active_session_busy_message(mux.runner, event, "k"))
            except Exception:  # health: allow BLE001 -- only the authorization gate is under test; later steps need a full runner
                pass
    finally:
        env_loader.reset_secret_source_cache()
    assert verdicts[:1] == [True], verdicts
    assert "Dropping message from unauthorized user" not in caplog.text
