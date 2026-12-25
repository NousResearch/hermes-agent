"""Regression: a multiplexed SECONDARY profile whose Telegram is a bundled platform
re-registered by a catalog plugin under its built-in name must have that bot recorded
into ``_profile_adapters`` / ``_profile_bot_platforms`` at secondary startup, so cron
delivery's ``SharedRouteAdapters.owns()`` sees the profile's own bot and
``_resolve_target_transport`` selects it — instead of falling through to the primary/
shared path and failing with ``platform 'telegram' not configured/enabled``.

Root cause: the multiplexed secondary credential gate (``_platform_has_bot_credential``,
called on the event loop from ``GatewayRunner._prepare_one_profile_platform`` and the
reconcile mirrors) only understood the built-in ``.token``/``.api_key`` convention. A
BUNDLED token platform (Telegram, Discord, Slack, Mattermost) re-registered by a catalog
plugin under its built-in name keeps its place in ``PLATFORM_TOKEN_ENV_NAMES`` (so the
gate does not skip it) but may carry its credential outside ``.token`` (``extra`` / a
plugin field); the built-in-only check read an empty ``.token`` and evicted the
secondary's bot before it was built, so it never landed in ``_profile_adapters`` /
``_profile_bot_platforms``. (The left-core platforms that left core — homeassistant,
feishu, ... — are NOT in ``PLATFORM_TOKEN_ENV_NAMES`` and return True earlier; they never
reach this check.) The primary profile is not subject to the secondary gate, so inbound
DMs/replies worked.

Fix: on the secondary path only, ``_platform_has_bot_credential`` additionally consults the
platform's own plugin verdict — off-loop-safe: ``_plugin_platform_configured`` reads only
ALREADY-LOADED entries via ``platform_registry.loaded_entry_any_scope`` (never runs plugin
discovery and never resolves a deferred adapter import), so the on-loop gate call stays
import-free. An entry that declares no configured verdict is not trusted, and the primary/
shared path (``consult_plugins=False``) keeps the byte-for-byte built-in verdict.
"""
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platform_registry import PlatformEntry, platform_registry
from gateway.run import GatewayRunner, _platform_has_bot_credential
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

PROFILE = "second"
SECONDARY_TOKEN = "123:SECONDARY-TG-TOKEN"
PRIMARY_TOKEN = "123:PRIMARY-TG-TOKEN"


class _FakePluginTelegramAdapter:
    """A stand-in for the plugin's Telegram adapter: its credential lives on ``.token``
    (so the multiplexer's fingerprint/claim logic sees a real, distinct credential) while
    the ``PlatformConfig.token`` field is left empty — the plugin's credential convention."""

    def __init__(self, platform, config):
        self.platform = platform
        self.config = config
        self.token = (config.extra or {}).get("bot_token") or config.token or None
        self.gateway_runner = None
        self.connected = False
        self.disconnected = False

    async def disconnect(self):
        self.disconnected = True

    def __getattr__(self, name):
        if name.startswith("set_"):
            return lambda *a, **k: None
        if name in ("has_fatal_error",):
            return False
        if name in ("fatal_error_retryable", "fatal_error_code", "fatal_error_message",
                    "send_path_degraded", "credential_exclusive"):
            return None if name != "credential_exclusive" else True
        raise AttributeError(name)


def _register_plugin_telegram(adapter_holder):
    """Register a catalog-plugin entry for the left-core ``telegram`` platform: its credential
    lives in ``config.extra['bot_token']`` (NOT ``PlatformConfig.token``), exactly how a plugin
    that keeps Telegram's name but stores its token elsewhere behaves."""
    def factory(config):
        adapter = _FakePluginTelegramAdapter(Platform.TELEGRAM, config)
        adapter_holder["secondary"] = adapter
        return adapter

    entry = PlatformEntry(
        name="telegram", label="Telegram (plugin)", adapter_factory=factory,
        check_fn=lambda: True,
        config_connected_fn=lambda cfg: bool((getattr(cfg, "extra", None) or {}).get("bot_token")),
        source="plugin",
    )
    platform_registry.register(entry, scope=None)
    return entry


def _primary_holder():
    holder = {}
    primary = _FakePluginTelegramAdapter(
        Platform.TELEGRAM, PlatformConfig(enabled=True, token=PRIMARY_TOKEN))
    holder["primary"] = primary
    return primary


def _build_runner(monkeypatch, profile_cfg, primary_tg):
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig(multiplex_profiles=True)
    runner._primary_profile_name = "default"
    runner._running = True
    # The primary (default) profile owns its OWN telegram bot (distinct token) -> shared ingress.
    runner.adapters = {Platform.TELEGRAM: primary_tg}
    runner._profile_adapters = {}
    runner._profile_bot_platforms = {}
    runner._profile_failed_platforms = {}
    runner._secondary_held_claims = {}
    runner._teardown_held_claims = {}
    runner._profile_configs = {}
    runner._background_tasks = set()
    runner.session_store = object()
    runner.pairing_stores = {}
    # --- stubs around the essential secondary path (the credential gate + plugin dispatch stay REAL) ---
    runner._load_secondary_profile_config = AsyncMock(return_value=profile_cfg)
    runner._multiplex_on = lambda: True
    runner._snapshot_profile_busy_modes = lambda *a, **k: None
    runner._renew_systemd_boot_during_prep = lambda batch, platform=None: None
    runner._extend_systemd_boot_for = lambda *a, **k: None
    runner._secondary_build_print = lambda *a, **k: object()
    runner._note_secondary_build = lambda *a, **k: None
    runner._note_unbuilt_secondary_platform = lambda *a, **k: None
    runner._note_unserved_secondary_platform = lambda *a, **k: None
    runner._serves_on_shared_listener = lambda *a: False
    runner._refuse_listenerless_secondary = lambda *a: None
    runner._configure_profile_adapter = lambda *a, **k: None
    runner._sync_voice_mode_state_to_adapter = lambda *a: None
    runner._schedule_secondary_profile_startup_reconnect = lambda *a, **k: None
    runner._mark_adapter_unavailable = lambda *a, **k: None
    runner._adapter_may_heal = lambda *a, **k: False

    class _NullInstallTurn:
        async def __aenter__(self):
            return None
        async def __aexit__(self, *a):
            return False
    runner._install_turn = lambda platform: _NullInstallTurn()

    async def connect_ok(adapter, platform, **k):
        adapter.connected = True
        return True

    runner._connect_initial_adapter_with_timeout = connect_ok
    runner._connect_adapter_with_timeout = connect_ok
    runner._safe_adapter_disconnect = AsyncMock()
    # Run the off-loop credential/deps + adapter-build steps inline (same event loop) so the REAL
    # plugin dispatch (`_create_adapter_off_loop_deps` -> `ensure_deps` -> `_create_adapter` ->
    # `_instantiate_adapter` -> `platform_registry.create_adapter`) executes without a thread pool in
    # this minimal harness. It is a method on the runner (run.py), so shadow it on the instance.
    async def _run_inline(func, *args, **kwargs):
        return func(*args, **kwargs)
    runner._run_in_executor_with_context = _run_inline
    # Plugin discovery must not scan the real tree in-process; the explicit registration above is
    # what matters for the credential gate and the plugin dispatch.
    monkeypatch.setattr("hermes_cli.plugins.discover_plugins", lambda: None)
    return runner


def _secondary_profile_cfg():
    # Telegram enabled for the secondary profile; its credential is in ``extra`` (the plugin's
    # convention), NOT in ``PlatformConfig.token`` — so the built-in-only credential gate sees
    # an empty token and (pre-fix) evicts the bot.
    profile_cfg = GatewayConfig(multiplex_profiles=True)
    profile_cfg.platforms = {
        Platform.TELEGRAM: PlatformConfig(enabled=True, extra={"bot_token": SECONDARY_TOKEN}),
    }
    return profile_cfg


@pytest.mark.asyncio
async def test_secondary_plugin_telegram_bot_is_registered_and_owned_by_cron(
    monkeypatch, tmp_path
):
    """A secondary profile owning a plugin-registered (left-core) Telegram bot must have that bot
    recorded into ``_profile_adapters``/``_profile_bot_platforms`` on secondary startup, so cron's
    ``owns()`` selects the profile's own bot instead of the primary/shared one.

    The secondary uses a DISTINCT credential from the primary's telegram, so it must not be refused
    as a duplicate. Pre-fix the credential gate evicted the bot (empty ``.token``), so neither table
    recorded it, ``owns()`` was False, and ``_resolve_target_transport`` could not select the bot.
    """
    from cron.scheduler_delivery import _resolve_target_transport
    from cron.scheduler_preflight import SharedRouteAdapters

    root = tmp_path / "root"
    second_home = root / "profiles" / PROFILE
    (second_home / "cron").mkdir(parents=True)
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)

    holder = {}
    entry = _register_plugin_telegram(holder)
    primary_tg = _primary_holder()
    # The primary's claim uses the PRIMARY token; the secondary's distinct token is a distinct
    # fingerprint, so it is NOT refused as a duplicate of the primary's telegram.
    claimed = {GatewayRunner._adapter_credential_claim(Platform.TELEGRAM, primary_tg): "default"}

    runner = _build_runner(monkeypatch, _secondary_profile_cfg(), primary_tg)
    token = set_hermes_home_override(str(second_home))
    try:
        connected = await runner._start_one_profile_adapters(PROFILE, second_home, claimed)

        # The secondary's own distinct-credential bot connected and was recorded (the regression).
        assert connected == 1, "secondary plugin-Telegram bot was not connected on secondary startup"
        own_map = runner._profile_adapters.get(PROFILE, {})
        owned_set = runner._profile_bot_platforms.get(PROFILE, set())
        assert holder.get("secondary") is not None, "plugin adapter was never built for the secondary"
        assert own_map.get(Platform.TELEGRAM) is holder["secondary"], (
            "secondary's own Telegram adapter is missing from _profile_adapters "
            f"(got { {str(p): type(a).__name__ for p, a in own_map.items()} })")
        assert Platform.TELEGRAM in owned_set, (
            "secondary's Telegram is missing from _profile_bot_platforms — cron owns() can't see it")

        # The distinct credential is a distinct claim, now owned by THIS profile (not refused as the
        # primary's duplicate): after startup the secondary's claim is registered and mapped to it.
        sec_claim = GatewayRunner._adapter_credential_claim(Platform.TELEGRAM, holder["secondary"])
        assert sec_claim is not None and claimed.get(sec_claim) == PROFILE, (
            "secondary's distinct-credential Telegram claim was not registered to the secondary profile")

        # Cron delivery view built from the runner's LIVE tables — exactly the SharedRouteAdapters a
        # scheduled fire hands to _resolve_target_transport (own_adapters/owned from this profile's maps).
        view = SharedRouteAdapters(
            runner.adapters, (),
            own_adapters=lambda: (runner._profile_adapters or {}).get(PROFILE) or {},
            owned=lambda: (runner._profile_bot_platforms or {}).get(PROFILE),
        )
        assert view.owns(Platform.TELEGRAM) is True, (
            "cron resolver does not see the secondary's own Telegram bot")

        config = runner.config
        config.platforms = {Platform.TELEGRAM: PlatformConfig(enabled=True)}
        resolved, error = _resolve_target_transport(
            {"id": "job1", "name": "brief", "deliver": "telegram:123"},
            Platform.TELEGRAM, "telegram",
            {"platform": "telegram", "chat_id": "123"},
            view, config,
        )
        assert error is None, error
        assert resolved is not None
        _transport, _pconfig, runtime_adapter, target_adapters = resolved
        assert runtime_adapter is holder["secondary"], (
            "cron delivery did not select the secondary's own Telegram bot")
        assert target_adapters == {Platform.TELEGRAM: holder["secondary"]}
    finally:
        reset_hermes_home_override(token)
        platform_registry.unregister("telegram", scope=None)
        _ = entry


def test_credential_gate_is_plugin_aware_and_native_untouched(monkeypatch):
    """The *secondary* path (``consult_plugins=True``) extends the built-in ``.token`` check with
    the platform's own plugin verdict for a plugin-registered platform (credential in ``extra``,
    empty ``.token``), while native platforms and the *primary/shared* path (``consult_plugins=
    False``) keep the byte-for-byte built-in verdict — no regression for primary/native."""
    from gateway.config import PlatformConfig as PC

    # Keep the registry state exactly what we register below (no live plugin re-scan to disturb it).
    monkeypatch.setattr("hermes_cli.plugins.discover_plugins", lambda: None)
    holder = {}
    entry = _register_plugin_telegram(holder)
    try:
        plugin_cfg = PC(enabled=True, extra={"bot_token": SECONDARY_TOKEN})
        # Secondary path (consult_plugins=True): the plugin's own verdict is consulted.
        assert _platform_has_bot_credential(Platform.TELEGRAM, plugin_cfg, consult_plugins=True) is True
        # Same plugin with NO credential -> the plugin verdict says not configured.
        assert _platform_has_bot_credential(
            Platform.TELEGRAM, PC(enabled=True, extra={}), consult_plugins=True) is False
        # A plugin telegram that puts its credential in .token reads True via the built-in path first.
        assert _platform_has_bot_credential(
            Platform.TELEGRAM, PC(enabled=True, token=SECONDARY_TOKEN), consult_plugins=True) is True
        # Primary/shared path (consult_plugins=False): built-in verdict only — the plugin is NOT
        # consulted, so an empty-.token plugin telegram reads False (the built-in result stands).
        assert _platform_has_bot_credential(Platform.TELEGRAM, plugin_cfg, consult_plugins=False) is False
    finally:
        platform_registry.unregister("telegram", scope=None)
        _ = entry

    # Native (unregistered) platforms are untouched by plugin-awareness even on the secondary path:
    # empty token -> False, non-token platform -> True (no plugin entry loads for these).
    assert _platform_has_bot_credential(Platform.DISCORD, PC(enabled=True), consult_plugins=True) is False
    assert _platform_has_bot_credential(Platform.SIGNAL, PC(enabled=True), consult_plugins=True) is True


def test_distinct_credential_not_refused_as_duplicate_of_primary():
    """The secondary's distinct Telegram credential must not trip the duplicate-claim refusal that
    guards same-credential bots: a distinct fingerprint is not the primary's claim."""
    primary = _FakePluginTelegramAdapter(Platform.TELEGRAM, PlatformConfig(enabled=True, token=PRIMARY_TOKEN))
    secondary = _FakePluginTelegramAdapter(Platform.TELEGRAM, PlatformConfig(enabled=True, token=SECONDARY_TOKEN))
    primary_claim = GatewayRunner._adapter_credential_claim(Platform.TELEGRAM, primary)
    secondary_claim = GatewayRunner._adapter_credential_claim(Platform.TELEGRAM, secondary)
    assert primary_claim is not None and secondary_claim is not None
    assert primary_claim != secondary_claim  # distinct credential -> distinct claim
    # A claimed-table holding only the primary's claim does not contain the secondary's claim.
    claimed = {primary_claim: "default"}
    owner = claimed.get(secondary_claim)
    assert owner is None, "a distinct secondary credential must not be refused as the primary's"


def test_credential_gate_is_import_free_no_deferred_adapter_load(monkeypatch):
    """Off-loop safety: the on-loop secondary credential gate must NOT resolve a deferred bundled
    adapter. For a bundled platform (telegram) with an empty config and no plugin entry loaded, the
    gate falls back to the built-in verdict (empty ``.token`` -> False) without importing the
    ``plugins.platforms.*`` adapter — so calling it on the event loop adds no blocking import.

    This is the guard for the regression the v1 fix introduced: v1's ``platform_registry.get()``
    triggered a deferred adapter import (up to ~0.3 s) inside the on-loop gate call.
    """
    import sys

    from gateway.config import PlatformConfig as PC

    # No plugin entry loaded for telegram (discover no-op'd; nothing registered) -> the gate finds
    # no loaded entry to consult and uses the built-in verdict, importing nothing.
    monkeypatch.setattr("hermes_cli.plugins.discover_plugins", lambda: None)
    before = set(sys.modules)
    assert _platform_has_bot_credential(Platform.TELEGRAM, PC(enabled=True), consult_plugins=True) is False
    imported = [m for m in set(sys.modules) - before if m.startswith("plugins.platforms.")]
    assert not imported, f"credential gate imported a deferred adapter on the hot path: {imported}"
