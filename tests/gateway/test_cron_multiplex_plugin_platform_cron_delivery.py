"""Regression: a multiplexed SECONDARY profile whose Telegram is a PLUGIN-registered
(left-core) platform must have that bot recorded into ``_profile_adapters`` /
``_profile_bot_platforms`` at secondary startup, so cron delivery's
``SharedRouteAdapters.owns()`` sees the profile's own bot and
``_resolve_target_transport`` selects it — instead of falling through to the
primary/shared path and failing with ``platform 'telegram' not configured/enabled``.

Root cause: the multiplexed secondary credential gate
(``gateway.run._platform_has_bot_credential``, called from
``GatewayRunner._prepare_one_profile_platform``) only understands the built-in
``.token``/``.api_key`` convention. A left-core platform re-registered by a
catalog plugin (Telegram, Discord, ...) keeps its built-in token name but often
carries its credential outside ``.token`` (``extra`` / a plugin-specific field).
For those the gate returned ``False`` on the secondary profile, so the plugin
adapter was never built/connected and never landed in ``_profile_adapters`` /
``_profile_bot_platforms``. The primary profile (which is not subject to the
secondary credential gate) connected it fine, so inbound DMs and replies worked
while cron delivery from the secondary profile could not find its own bot.

The fix makes ``_platform_has_bot_credential`` delegate to a registered plugin
platform's own ``config_connected_fn``/``is_connected``/``validate_config``
verdict (mirroring ``GatewayConfig._is_platform_connected``). Native (unregistered)
platforms are untouched: the registry lookup is a no-op for them.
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
    """``_platform_has_bot_credential`` returns the plugin's own verdict for a registered plugin
    platform (credential in ``extra``, empty ``.token``) but keeps the built-in ``.token`` behavior
    for a native (unregistered) platform — so no regression for primary/native platforms."""
    from gateway.config import PlatformConfig as PC

    # Keep the registry state exactly what we register below (no live plugin re-scan to disturb it).
    monkeypatch.setattr("hermes_cli.plugins.discover_plugins", lambda: None)
    holder = {}
    entry = _register_plugin_telegram(holder)
    try:
        # Plugin telegram: credential in extra, empty .token -> the plugin says configured.
        plugin_cfg = PC(enabled=True, extra={"bot_token": SECONDARY_TOKEN})
        assert _platform_has_bot_credential(Platform.TELEGRAM, plugin_cfg) is True

        # Same plugin with NO credential -> the plugin says not configured.
        assert _platform_has_bot_credential(Platform.TELEGRAM, PC(enabled=True, extra={})) is False

        # A plugin telegram that DOES put its credential in .token still reads True via the builtin path.
        assert _platform_has_bot_credential(
            Platform.TELEGRAM, PC(enabled=True, token=SECONDARY_TOKEN)) is True
    finally:
        platform_registry.unregister("telegram", scope=None)
        _ = entry

    # Native (unregistered) platforms are untouched by the plugin-awareness: empty token -> False,
    # non-token platform -> True. (No plugin registered under these names in this scope.)
    assert _platform_has_bot_credential(Platform.DISCORD, PC(enabled=True)) is False
    assert _platform_has_bot_credential(Platform.SIGNAL, PC(enabled=True)) is True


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
