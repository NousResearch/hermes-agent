"""Leaf helpers shared by ``gateway/run.py`` and its ``run_*`` mixin modules.

Kept import-cycle free (imports nothing from ``gateway.run``) because these values
are used as default-argument sentinels, which must resolve at ``def`` time.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # annotation-only: keeps run_common runtime-import-free (no gateway.config cycle)
    from gateway.config import Platform, PlatformConfig

logger = logging.getLogger(__name__)

# Sentinel for "caller did not pass metadata" vs "caller passed None".
_UNSET = object()


def _csv_or_list_to_set(raw: Any) -> set[str]:
    """Normalize a config list or comma-separated scalar into a string set."""
    if raw is None:
        return set()
    if isinstance(raw, list):
        return {str(part).strip() for part in raw if str(part).strip()}
    return {part.strip() for part in str(raw).split(",") if part.strip()}


def startup_should_abort(runner: Any) -> bool:
    """Single predicate for whether shutdown, drain, or restart must abort startup."""
    shutdown_event = getattr(runner, "_shutdown_event", None)
    return bool(
        getattr(runner, "_stop_task", None) is not None
        or getattr(runner, "_restart_requested", False)
        or getattr(runner, "_draining", False)
        or getattr(runner, "_stop_requested_by_signal", False)
        or getattr(runner, "_planned_takeover_shutdown", False)
        or (isinstance(shutdown_event, asyncio.Event) and shutdown_event.is_set())
    )


async def abort_startup_if_shutdown_requested(runner: Any, *, check: bool = True) -> bool:
    """Await any active stop task or invoke ``runner.stop`` when startup must abort."""
    if check and not startup_should_abort(runner):
        return False
    stop_task = getattr(runner, "_stop_task", None)
    if stop_task is not None and stop_task is not asyncio.current_task():
        await stop_task
        return True
    shutdown_event = getattr(runner, "_shutdown_event", None)
    if isinstance(shutdown_event, asyncio.Event) and shutdown_event.is_set():
        return True
    stop = getattr(runner, "stop", None)
    if callable(stop):
        await stop(
            restart=bool(getattr(runner, "_restart_requested", False)),
            detached_restart=bool(getattr(runner, "_restart_detached", False)),
            service_restart=bool(getattr(runner, "_restart_via_service", False)),
        )
    return True


def _plugin_platform_configured(platform: Platform, platform_config: PlatformConfig) -> bool:
    """A plugin-registered platform's own configured verdict, from an ALREADY-LOADED ``PlatformEntry``.

    Off-loop-safe (it may run on the event loop from the multiplexed secondary credential gate,
    ``gateway.run._platform_has_bot_credential``): it never runs plugin discovery and never resolves a
    deferred loader — it only reads entries that are already materialized, via
    ``platform_registry.loaded_entry_any_scope`` (the same lookup ``registered_trait`` uses). A platform
    whose entry has not loaded yet is reported as not configured here, so the caller keeps the built-in
    ``.token`` behaviour for it.

    Why the gate needs it: a bundled token platform (Telegram, Discord, Slack, Mattermost) that a catalog
    plugin re-registers under its built-in name keeps its place in ``PLATFORM_TOKEN_ENV_NAMES`` — so the
    gate does not skip it — but the plugin may carry its credential outside ``PlatformConfig.token``
    (``extra`` / a plugin field). The built-in-only check then reads an empty ``.token`` and evicts a fully
    configured secondary bot before it is built, so cron delivery reports
    ``platform '<p>' not configured/enabled``. The left-core platforms that left core (homeassistant,
    feishu, …) never reach this check: they are not in ``PLATFORM_TOKEN_ENV_NAMES`` and the gate returns
    True for them earlier. This helper delegates to the entry's own verdict
    (``config_connected_fn`` / ``is_connected`` / ``validate_config``), mirroring
    ``GatewayConfig._is_platform_connected``; an entry that declares no configured verdict is not trusted
    (the built-in check stands), and a verdict that raises reads as "not configured". Only the secondary
    (multiplex) gate consults this — the primary path keeps its built-in behaviour unchanged.
    """
    from gateway.platform_registry import platform_registry

    name = str(getattr(platform, "value", platform) or "").strip().lower()
    entry = platform_registry.loaded_entry_any_scope(name) if name else None
    if entry is None:
        # Not registered, or registered but still deferred (not loaded): the built-in check stands.
        return False
    check = entry.config_connected_fn
    if check is None:
        check = entry.is_connected if entry.is_connected is not None else entry.validate_config
    if check is None:
        # The entry declares no configured verdict: trusting it would pass an empty config through the
        # gate, so stay conservative and let the built-in ``.token`` behaviour decide.
        return False
    try:
        return bool(check(platform_config))
    except Exception as exc:  # health: allow BLE001 -- the verdict is third-party plugin code; a raising check reads as "not configured"
        logger.warning("Platform '%s' configured-check raised: %s", entry.name, exc, exc_info=True)
        return False


def _platform_has_bot_credential(platform: Platform, platform_config: PlatformConfig,
                                 *, consult_plugins: bool = False) -> bool:
    """Return True when a token-authenticated platform has a usable bot credential; platforms not using
    ``PlatformConfig.token`` (Signal session paths, port-binding HTTP adapters) always return True.

    ``consult_plugins`` (set only by the multiplexed *secondary* credential gate) extends the built-in
    ``.token``/``.api_key`` check with the platform's own plugin verdict when a catalog plugin
    re-registered it under its built-in name (``_plugin_platform_configured`` — off-loop-safe: it never
    imports an adapter or runs plugin discovery). The primary profile's gate and every shared caller
    leave it False, so their verdict is byte-for-byte the built-in one."""
    from gateway.config import PLATFORM_TOKEN_ENV_NAMES, Platform
    if platform is Platform.WHATSAPP:
        from hermes_constants import get_hermes_dir
        session = Path(platform_config.extra.get(
            "session_path", get_hermes_dir("platforms/whatsapp/session", "whatsapp/session")))
        return (session / "creds.json").exists()
    if platform not in PLATFORM_TOKEN_ENV_NAMES:
        return True
    for attr in ("token", "api_key"):  # some adapters accept api_key as the primary credential
        value = getattr(platform_config, attr, None) or ""
        if isinstance(value, str) and value.strip():
            return True
    # A bundled token platform re-registered by a plugin may carry its credential outside ``.token``:
    # on the secondary path, ask the platform's own verdict before evicting it. Matrix keeps its
    # built-in extra-only password gate below (an env-reading plugin verdict would resurrect the
    # incomplete-config eviction bug #64674 exists to evict). WhatsApp is handled above.
    if (consult_plugins and platform is not Platform.MATRIX
            and _plugin_platform_configured(platform, platform_config)):
        return True
    # Matrix also authenticates by password; a token-only check would evict a reconnectable config from
    # the retry queue. Read ONLY extra (build_config() copies env there): env fallback = every config OK.
    # Those credentials land in ``extra`` rather than ``.token``, so a token-only check reads a perfectly
    # reconnectable password-auth config as credential-less and evicts it from the retry queue on the first
    # transient failure — after which it stays down until the gateway is restarted by hand. Mirror the
    # adapter's own gate: homeserver + user_id + password. Read ONLY from extra, never os.getenv:
    # build_config() already copies all three env vars onto extra, and the gateway process loads
    # ~/.hermes/.env at boot, so an env fallback would report "has credential" for every Matrix config on
    # the box — including the empty-primary multiplex case (#64674) this check exists to evict.
    if platform is not Platform.MATRIX:
        return False
    extra = getattr(platform_config, "extra", None) or {}
    return all(str(extra.get(key) or "").strip() for key in ("homeserver", "user_id", "password"))
