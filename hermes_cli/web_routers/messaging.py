"""Messaging dashboard routes: WhatsApp/Telegram onboarding and per-platform enable/config/test.

Extracted from ``hermes_cli.web_server``; helpers/state that tests monkeypatch on
``web_server`` stay there and are resolved late at call time (cycle-safe).
"""

import asyncio
import contextlib
import json
import logging
import os
import re
import secrets
import subprocess
import threading
import time
import urllib.parse
from datetime import datetime, timezone, UTC
from pathlib import Path
from collections.abc import Callable, Collection
from functools import cache
from typing import Any, Optional

from fastapi import APIRouter, HTTPException

from gateway import config as gateway_config_module
from gateway.config import SHARED_LISTENER_MIRROR_PLATFORMS as _LISTENER_MIRRORS
from gateway.status import resolve_gateway_liveness, retained_gateway_state
from hermes_cli._subprocess_compat import windows_hide_flags
from hermes_cli.catalog_platform_listing import (
    available_catalog_platforms,
    install_catalog_platform,
    platform_list_signature,
)
from hermes_cli.config import OPTIONAL_ENV_VARS, get_env_path
from hermes_cli.process_identity import release_process_group_once_empty, spawn_owned
from hermes_constants import get_hermes_home, get_process_hermes_home
from hermes_cli.web_deps import LateState, late
from hermes_cli.web_server_gateway import _restart_gateway_after
from hermes_cli.web_whatsapp_session import _backup_whatsapp_session
from hermes_cli.web_server_messaging import (
    _TelegramOnboardingPairing, _WhatsAppOnboardingSession, _messaging_platform_catalog, _telegram_onboarding_error_message, _telegram_onboarding_lock, _telegram_onboarding_pairings, _whatsapp_onboarding_payload, _whatsapp_onboarding_sessions,
)
from hermes_cli.web_routers._common import (
    REDACTED_CREDENTIAL_WRITE_DETAIL, config_write_allowed_or_409, env_write_allowed_or_409,
    http_failure, is_redacted_credential_preview, redacted_credential_preview,
)
from hermes_cli.web_routers.save_gate import SAVE_GATE
from hermes_cli.web_models import (
    MessagingCatalogInstall, MessagingPlatformUpdate, TelegramOnboardingApply, TelegramOnboardingStart,
    WhatsAppOnboardingApply, WhatsAppOnboardingStart,
)

_log = logging.getLogger("hermes_cli.web_server")
router = APIRouter()

# Late-bound so a test's monkeypatch on the owning module wins at call time.
_config_profile_scope = late("_config_profile_scope", "hermes_cli.web_server_profiles")
_profile_scope = late("_profile_scope", "hermes_cli.web_server_profiles")
_resolve_profile_dir = late("_resolve_profile_dir", "hermes_cli.web_server_profiles")
_restart_gateway_after_whatsapp_onboarding = late("_restart_gateway_after_whatsapp_onboarding", "hermes_cli.web_server_messaging")
_telegram_onboarding_request_sync = late("_telegram_onboarding_request_sync", "hermes_cli.web_server_messaging")
_whatsapp_session_path = late("_whatsapp_session_path", "hermes_cli.web_server_messaging")
_write_platform_enabled = late("_write_platform_enabled", "hermes_cli.web_server_messaging")
load_env = late("load_env", "hermes_cli.config")
get_secret_source_values = late("get_secret_source_values", "hermes_cli.env_loader")
builtin_platform_status = late("builtin_platform_status", "gateway.config_env")
load_config = late("load_config", "hermes_cli.config")
read_runtime_status = late("read_runtime_status", "gateway.status")
remove_env_value = late("remove_env_value", "hermes_cli.config")
save_env_value = late("save_env_value", "hermes_cli.config")
_gateway_subcommand = late("_gateway_subcommand", "hermes_cli.web_server_gateway")
_probe_gateway_health = late("_probe_gateway_health", "hermes_cli.web_server_gateway")
get_running_pid_cached = late("get_running_pid_cached", "gateway.status")
get_runtime_status_running_pid = late("get_runtime_status_running_pid", "gateway.status")
served_profile_runtime = late("served_profile_runtime", "gateway.status_served")
_GATEWAY_HEALTH_URL = LateState("_GATEWAY_HEALTH_URL")
# Display labels for env vars not in OPTIONAL_ENV_VARS (bridge toggles, Twilio, Email, ...)
# so the UI can still render a friendly label. Rows: (key, description, prompt, extra flags).
_MESSAGING_ENV_FALLBACKS: dict[str, dict[str, Any]] = {
    key: {"description": description, "prompt": prompt, **extra}
    for key, description, prompt, extra in (
        ("SIGNAL_HTTP_URL", "signal-cli REST API base URL, e.g. http://127.0.0.1:8080", "Signal bridge URL", {"url": "https://github.com/bbernhard/signal-cli-rest-api"}),
        ("SIGNAL_ACCOUNT", "Signal account phone number registered with the bridge", "Signal account", {}),
        ("SIGNAL_ALLOWED_USERS", "Comma-separated Signal users allowed to use the bot", "Allowed Signal users", {}),
        ("WHATSAPP_ENABLED", "Enable the WhatsApp gateway adapter", "Enable WhatsApp", {"advanced": True}),
        ("WHATSAPP_MODE", "WhatsApp bridge mode", "WhatsApp mode", {"advanced": True}),
        ("WHATSAPP_DM_POLICY", "How WhatsApp direct messages are authorized", "WhatsApp DM policy", {"advanced": True}),
        ("WHATSAPP_ALLOWED_USERS", "Comma-separated WhatsApp users allowed to use the bot", "Allowed WhatsApp users", {}),
        ("EMAIL_ADDRESS", "Email address to send and receive from", "Email address", {}),
        ("EMAIL_PASSWORD", "Email account password or app password", "Email password", {"password": True}),
        ("EMAIL_IMAP_HOST", "IMAP server host (e.g. imap.gmail.com)", "IMAP host", {}),
        ("EMAIL_SMTP_HOST", "SMTP server host (e.g. smtp.gmail.com)", "SMTP host", {}),
        ("TWILIO_ACCOUNT_SID", "Twilio Account SID", "Twilio Account SID", {"url": "https://www.twilio.com/console"}),
        ("TWILIO_AUTH_TOKEN", "Twilio Auth Token", "Twilio Auth Token", {"password": True}),
        ("DINGTALK_CLIENT_ID", "DingTalk client ID (App key)", "Client ID", {}),
        ("DINGTALK_CLIENT_SECRET", "DingTalk client secret (App secret)", "Client secret", {"password": True}),
        ("QQ_APP_ID", "QQ Bot App ID from QQ Open Platform (q.qq.com)", "QQ App ID", {"url": "https://q.qq.com"}),
        ("QQ_CLIENT_SECRET", "QQ Bot Client Secret from QQ Open Platform", "QQ Client Secret", {"password": True}),
    )
}


def _env_value_rules(platform_id: str) -> dict[str, tuple[Any, str]]:
    """``{env key: (accepts(value), 400 detail)}`` declared on the platform plugin's PlatformEntry
    (``env_value_rules``; e.g. Telegram/Slack reject credentials clearly in the wrong field).

    Resolve this in the target profile's scope, right after :func:`_require_platform`: the catalog build
    there has just materialized that profile's plugin entries, so the lookup imports nothing, whereas in
    a scope whose catalog was never built the registry's overlay may not hold the entry and every rule
    would silently stop applying. Without rules on the entry (the dashboard's own profile disabled the
    plugin, a user plugin overrides it) a bundled platform's ``dashboard_card.py`` answers, read from
    its file: the rules guard the edited profile's values whatever the dashboard's profile loads."""
    from gateway.platform_env import bundled_sibling
    from gateway.platform_registry import platform_registry
    entry = platform_registry.get(platform_id)
    if entry is not None and entry.env_value_rules:
        return dict(entry.env_value_rules)
    card = getattr(bundled_sibling(platform_id, "dashboard_card"), "DASHBOARD_CARD", None) or {}
    return dict(card.get("env_value_rules") or {})


def _validate_messaging_env_value(rules: dict[str, tuple[Any, str]], key: str, value: str) -> None:
    rule = rules.get(key)
    if value and rule and not rule[0](value):
        raise HTTPException(status_code=400, detail=rule[1])


# Allowlists (``*_ALLOWED_USERS``, ``LINE_ALLOWED_GROUPS``, ``SIMPLEX_GROUP_ALLOWED``) are
# comma-separated IDs, not secrets: clients render them as one editable entry per ID, which
# needs the saved value instead of a redacted preview.
_ALLOWLIST_KEY_RE = re.compile(r"_ALLOWED(?:_[A-Z]+)?$")


def _messaging_env_info(key: str, declared: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Field copy and secrecy for *key*: ``declared`` is the card's own declaration (its plugin
    manifest, read when the card was built), so a plugin installed mid-run is labelled and masked."""
    info = declared or OPTIONAL_ENV_VARS.get(key) or _MESSAGING_ENV_FALLBACKS.get(key) or {}
    is_password = bool(info.get("password", False))
    return {
        "description": info.get("description", ""),
        "prompt": info.get("prompt", key),
        "help": info.get("help", ""),
        "url": info.get("url"),
        "is_password": is_password,
        "is_list": not is_password and bool(_ALLOWLIST_KEY_RE.search(key)),
        "advanced": info.get("advanced", False),
    }


def _catalog_lookup(platform_id: str) -> dict[str, Any] | None:
    return next((e for e in _messaging_platform_catalog() if e["id"] == platform_id), None)


def _require_platform(platform_id: str) -> dict[str, Any]:
    entry = _catalog_lookup(platform_id)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Unknown messaging platform: {platform_id}")
    return entry


def _platform_enablement(
    platform_id: str, entry: dict[str, Any], env_on_disk: dict[str, str], scoped: bool,
    source_keys: Collection[str] = (), read_config: Optional[Callable[[], Any]] = None,
) -> tuple[bool, bool, dict | None]:
    """(enabled, configured, home_channel). Profile-scoped: the profile's config.yaml, .env and
    enabled secret sources only, never ``load_gateway_config()`` (see ``builtin_platform_status``).
    *read_config*: the response's shared read of that config (``_platform_payloads``)."""
    required = entry["required_env"]
    if scoped:
        # ``source_keys``: names the profile's enabled secret sources resolved (1Password, Bitwarden, a plugin).
        configured = bool(required) and all(env_on_disk.get(key) or key in source_keys for key in required)
        try:
            config = (read_config or load_config)()
            plat_cfg = (config.get("platforms") or {}).get(platform_id)
            plat_cfg = plat_cfg if isinstance(plat_cfg, dict) else {}
            if platform_id == "whatsapp":
                # Baileys has no required env credentials: pairing lives in this
                # profile's session. An empty required_env tuple must not turn a
                # live named-profile WhatsApp account into "not_configured". The
                # creds read follows the ADAPTER-resolved dir (extra.session_path
                # moves it), the same one the identity route reads; resolved from
                # the shared config read above, so no extra config read is added.
                from plugins.platforms.whatsapp.adapter import _session_dir
                configured = (_session_dir(plat_cfg.get("extra")) / "creds.json").is_file()
            hc = plat_cfg.get("home_channel")
            status = None if required else builtin_platform_status(platform_id, config)
            if status is not None:
                enabled, configured = status  # token-free built-in: nothing to judge but the gateway's verdict
            else:
                # Setup writes credentials without a platforms entry; explicit disable wins.
                raw_enabled = plat_cfg.get("enabled")
                enabled = False if raw_enabled is False else bool(raw_enabled) or configured
            home_channel = hc if isinstance(hc, dict) else None
        except Exception:  # health: allow BLE001 -- one platform's bad config must not blank the page
            _log.debug("Profile-scoped status for %s failed", platform_id, exc_info=True)
            enabled, home_channel = False, None
        return enabled, configured, home_channel
    try:
        from gateway.config import Platform, _discovered_registry_entry
        from gateway.config_env import seeded_platform_config

        gateway_config = (read_config or gateway_config_module.load_gateway_config)()
        platform = Platform(platform_id)
        platform_config = gateway_config.platforms.get(platform)
        enabled = bool(platform_config and platform_config.enabled)
        if not enabled and (registered := _discovered_registry_entry(platform)) is not None \
                and registered.is_connected_reads_config:
            platform_config = seeded_platform_config(registered, platform_config)  # the load seeds only enabled ones
        configured = bool(platform_config and gateway_config._is_platform_connected(platform, platform_config))
        home_channel = platform_config.home_channel.to_dict() if platform_config and platform_config.home_channel else None
    except Exception:
        enabled, home_channel = False, None
        configured = all(env_on_disk.get(key) or os.getenv(key, "") for key in required)
    return enabled, configured, home_channel


def _relay_disabled_platform_ids(read_config: Callable[[], Any]) -> frozenset[str]:
    """Platforms the GATEWAY_RELAY_URL relay-exclusive rule switches off at gateway load
    (#141175), read from the same load_gateway_config() the unscoped enablement arm uses, so the
    page can say "Team Gateway" instead of a bare "Disabled" that reverts every restart.
    Unscoped arm only: profile-scoped status is judged per profile (``_platform_enablement``)."""
    try:
        platforms = read_config().platforms
        return frozenset(p.value for p, cfg in platforms.items() if cfg.disabled_by_relay)
    except Exception:  # health: allow BLE001 -- advisory label; an unreadable config keeps the plain state
        _log.debug("relay-disabled platform lookup failed", exc_info=True)
        return frozenset()


def _messaging_platform_payload(
    entry: dict[str, Any], env_on_disk: dict[str, str], runtime: dict | None,
    *, scoped: bool, gateway_running: bool, read_config: Callable[[], Any], source_keys: Collection[str] = (),
    relay_disabled: frozenset[str] = frozenset(), relay_view: tuple[frozenset[str], bool] = (frozenset(), False),
) -> dict[str, Any]:
    platform_id = entry["id"]
    rt = runtime if isinstance(runtime, dict) else {}
    runtime_platforms = rt.get("platforms")
    runtime_platform = runtime_platforms.get(platform_id, {}) if isinstance(runtime_platforms, dict) else {}
    if not isinstance(runtime_platform, dict):
        runtime_platform = {}
    if not gateway_running:
        # gateway_state.json outlives its writer and keeps per-platform entries across
        # restarts, so a stopped gateway that once ran WITHOUT credentials still says
        # "fatal / No bot token configured" after the user saved a token. Only a live
        # process's verdict describes the current config; a dead one's is history.
        runtime_platform = {}

    def env_value(key: str) -> str:
        # Profile-scoped: judge only the profile's own .env — the dashboard process's
        # os.environ carries the ROOT install's .env and would report root credentials as the profile's.
        return env_on_disk.get(key) or ("" if scoped else os.getenv(key, ""))

    env_vars = []
    for key in entry["env_vars"]:
        value, info = env_value(key), _messaging_env_info(key, entry.get("env_info", {}).get(key))
        env_vars.append({
            "key": key, "required": key in entry["required_env"], "is_set": bool(value) or key in source_keys,
            "redacted_value": redacted_credential_preview(value),
            "value": value if info["is_list"] else None, **info,
        })

    enabled, configured, home_channel = _platform_enablement(platform_id, entry, env_on_disk, scoped, source_keys, read_config)
    if gateway_running and runtime_platform.get("mirrored_from") and platform_id in _LISTENER_MIRRORS:
        # Served secondary: the default's shared listener already answers this platform at
        # /p/<profile>/... (enabling it locally 409s), so the secondary's own empty config
        # must not project Disabled over the live mirror (#121125). A mirrored Relay keeps the
        # profile's own verdict: Relay has a per-profile opt-out, and a disabled one stays Disabled.
        enabled, configured = True, True
    elif runtime_platform.get("mirrored_from") and not (enabled and configured):
        runtime_platform = {}  # the default's Relay is not this profile's channel: none of its errors either

    state = runtime_platform.get("state")
    if not enabled:
        state = "disabled"
    elif not configured:
        state = "not_configured"
    elif gateway_running and not state:
        state = "pending_restart"
    elif not gateway_running and not state:
        # Same verdict /api/status gives: ``hermes gateway stop`` keeps the last failure on disk,
        # and a profile the operator stopped must not wear a "Start failed" badge for it.
        state = "startup_failed" if retained_gateway_state(rt) == "startup_failed" else "gateway_stopped"

    error_code = runtime_platform.get("error_code")
    error_message = runtime_platform.get("error_message")
    if state == "startup_failed":
        error_code = error_code or "startup_failed"
        error_message = error_message or rt.get("exit_reason")

    payload = {
        "id": platform_id, "name": entry["name"], "description": entry["description"],
        "docs_url": entry["docs_url"], "enabled": enabled, "configured": configured,
        "gateway_running": gateway_running, "state": state, "error_code": error_code,
        "error_message": error_message, "updated_at": runtime_platform.get("updated_at"),
        "home_channel": home_channel, "env_vars": env_vars,
        "disabled_by_relay": not enabled and platform_id in relay_disabled,
        # Team Gateway's shared bot carries this platform: setup is linking an account to it, and a
        # direct bot is switched off at every start when ``relay_exclusive`` (#141546).
        "relay_fronted": platform_id in relay_view[0],
        "relay_exclusive": platform_id in relay_view[0] and relay_view[1],
        # Multiplex secondary served on the default's shared listener: the vendor callback URL.
        "ingress_url": runtime_platform.get("ingress_url") if gateway_running else None,
    }
    if platform_id == "whatsapp":
        whatsapp_mode = env_value("WHATSAPP_MODE").strip()
        payload["whatsapp_setup"] = {
            "mode": whatsapp_mode if whatsapp_mode in {"bot", "self-chat"} else "",
            "allowed_users_set": bool(env_value("WHATSAPP_ALLOWED_USERS").strip()),
            "home_channel_set": bool(home_channel),
        }
    return payload


def _platform_payloads(scoped_dir: Optional[Path], entries) -> list[dict[str, Any]]:
    """Payloads for ``entries``; call inside ``_profile_scope`` (load_env honors the
    HERMES_HOME contextvar; the gateway status readers do not, hence the explicit path)."""
    if not entries:
        return []  # nothing to describe: no gateway, config or liveness read
    env_on_disk = load_env()
    runtime = read_runtime_status(path=scoped_dir / "gateway_state.json") if scoped_dir is not None else read_runtime_status()
    # A profile served by the multiplexer writes no live record of its own; its adapters live in the
    # multiplexer's record under ``<profile>:<platform>``. A leftover ``gateway_state.json`` from the
    # profile's standalone days outranks nothing: only a record proving a live own gateway does —
    # the same rung order ``resolve_gateway_liveness`` uses (own runtime PID before the multiplexer),
    # so the two surfaces cannot disagree. Unscoped, the profile is the process's own home (a pooled
    # ``hermes --profile X serve``).
    own_home = scoped_dir if scoped_dir is not None else get_process_hermes_home()
    runtime = served_profile_runtime(own_home, runtime) or runtime
    # Credentials a secret manager supplies have no .env line; only values the profile's enabled
    # sources resolved (into its secret scope, by ``_profile_scope``) count, and an empty one is unset.
    scoped = scoped_dir is not None
    source_values = get_secret_source_values(scoped_dir) if scoped else {}
    source_keys = frozenset(key for key, value in source_values.items() if str(value).strip())
    # One response must agree on liveness and relay policy, even during a restart.
    # Keep the cache inside the bound profile and preserve each card's error fallback: ``cache``
    # keeps only a successful read, so a failed config read is retried by the next card, as before.
    # Liveness is the ladder /api/status uses, so the sidebar strip and the Channels page agree; it takes
    # ``scoped_dir`` because gateway/status readers do NOT follow the HERMES_HOME contextvar override.
    read_config = cache(load_config if scoped else gateway_config_module.load_gateway_config)
    relay_disabled = frozenset() if scoped else _relay_disabled_platform_ids(read_config)
    gateway_running = resolve_gateway_liveness(
        profile_dir=scoped_dir, runtime=runtime,
        health_probe=_probe_gateway_health if _GATEWAY_HEALTH_URL else None,
        pid_probe=get_running_pid_cached, runtime_reader=read_runtime_status,
        runtime_pid_probe=get_runtime_status_running_pid,
    ).running
    relay_view = _relay_channel_view(own_home)
    return [_messaging_platform_payload(entry, env_on_disk, runtime, scoped=scoped, gateway_running=gateway_running,
                                        read_config=read_config,
                                        source_keys=source_keys, relay_disabled=relay_disabled,
                                        relay_view=relay_view)
            for entry in entries]


def _relay_channel_view(home: Path) -> tuple[frozenset[str], bool]:
    """The relay serves only the gateway's own (launch) profile; other profiles keep direct setup."""
    if Path(home).resolve() != Path(get_process_hermes_home()).resolve():
        return frozenset(), False
    from gateway.relay.link import relay_channel_view

    return relay_channel_view()


@contextlib.contextmanager
def _onboarding_save_errors(log_msg: str, detail: str):
    """Map onboarding env/config write failures: ValueError -> 400 (its text),
    anything else -> logged + fixed 500 ``detail``; HTTPException passes through."""
    try:
        yield
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        _log.exception(log_msg)
        raise HTTPException(status_code=500, detail=detail) from exc


# ── WhatsApp QR onboarding ─────────────────────────────────────

_WHATSAPP_ONBOARDING_TTL_SECONDS = 600
_WHATSAPP_ONBOARDING_TERMINAL_STATUSES = {"connected", "error", "expired", "cancelled"}
_WHATSAPP_SESSION_NOT_FOUND = "WhatsApp setup session was not found. Start a new setup."
_whatsapp_onboarding_lock = threading.RLock()


def _normalize_whatsapp_onboarding_mode(value: Any) -> str:
    mode = str(value or "bot").strip().lower()
    if mode not in {"bot", "self-chat"}:
        raise HTTPException(status_code=400, detail="WhatsApp mode must be 'bot' or 'self-chat'.")
    return mode


def _normalize_whatsapp_allowed_users(value: Any) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    return ",".join(part.replace(" ", "") for part in raw.split(",") if part.strip())


def _whatsapp_phone_from_identifier(value: Any) -> str | None:
    """Return a phone number only for a phone-addressable WhatsApp JID."""
    raw = str(value or "").strip()
    match = re.fullmatch(r"([1-9][0-9]{6,14})(?::[0-9]+)?@s\.whatsapp\.net", raw)
    return match.group(1) if match else None


def _first_str(candidate: Any, keys: tuple[str, ...]) -> str | None:
    if not isinstance(candidate, dict):
        return None
    return next((v for v in (str(candidate.get(k) or "").strip() for k in keys) if v), None)


def _whatsapp_linked_account_from_session(session_path: Path) -> tuple[str | None, str | None, str | None]:
    try:
        payload = json.loads((session_path / "creds.json").read_text(encoding="utf-8-sig"))
    except Exception:
        return None, None, None
    if not isinstance(payload, dict):
        # Fail closed: valid JSON that is not an object (null, a list, a string, a number) proves no account.
        return None, None, None
    candidates = (payload.get("me"), payload.get("account"), payload)
    account_id = next((v for v in (_first_str(c, ("id", "jid", "lid")) for c in candidates) if v), None)
    account_name = next((v for v in (_first_str(c, ("name", "verifiedName", "notify", "pushName")) for c in candidates) if v), None)
    return account_id, account_name, _whatsapp_phone_from_identifier(account_id)


def _ensure_whatsapp_bridge_dependencies(bridge_dir: Path) -> None:
    """Install bridge dependencies when the dashboard is the setup surface."""
    if (bridge_dir / "node_modules").exists():
        return

    from utils import env_int
    import pm

    try:
        npm, env = pm.npm_command(explicit=True)
        # npm output is UTF-8; encoding= guards the Windows ANSI-code-page
        # default against undefined bytes crashing the reader thread.
        result = subprocess.run(
            [npm, "install", "--silent"], cwd=str(bridge_dir), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=env_int("WHATSAPP_NPM_INSTALL_TIMEOUT", 300),
            env=env, creationflags=windows_hide_flags(),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(status_code=500, detail="Installing WhatsApp bridge dependencies timed out.") from exc
    except (pm.InstallError, OSError) as exc:
        raise HTTPException(status_code=500, detail=f"Failed to install WhatsApp bridge dependencies: {exc}") from exc

    if result.returncode != 0:
        detail = "\n".join((result.stderr or result.stdout or "").strip().splitlines()[-10:])
        raise HTTPException(status_code=500, detail=f"npm install failed for WhatsApp bridge: {detail or 'no output'}")


def _spawn_whatsapp_pairing_process(session_path: Path, mode: str, web_version: str = "") -> subprocess.Popen:
    """*web_version* is the pin the start route validated before it touched the session ("" = automatic)."""
    from gateway.platforms.whatsapp_common import apply_web_version_env, resolve_whatsapp_bridge_dir
    from hermes_constants import ensure_private_store, find_node_executable, with_hermes_node_path

    bridge_dir = resolve_whatsapp_bridge_dir()
    bridge_script = bridge_dir / "bridge.js"
    if not bridge_script.exists():
        raise HTTPException(status_code=500, detail=f"WhatsApp bridge script was not found at {bridge_script}.")
    _ensure_whatsapp_bridge_dependencies(bridge_dir)
    node = find_node_executable("node")
    if not node:
        import pm

        try:
            pm.ensure("node", explicit=True)
            installed = pm.installed_package("node")
            if installed is None or installed.binary is None:
                raise pm.InstallError("node", "Node.js binary is missing after preparation")
            node = str(installed.binary)
        except pm.InstallError as exc:
            raise HTTPException(status_code=500, detail=f"Node.js preparation failed: {exc}") from exc
    store_umask = ensure_private_store(session_path)  # pairing writes creds.json + signal keys (#80090)

    from terminal_backends.local import hermes_subprocess_env
    # bridge.js and its npm deps never see Hermes' credentials; it needs only the mode, policy and version pin below.
    env = with_hermes_node_path(hermes_subprocess_env())
    env["WHATSAPP_MODE"] = mode
    env["WHATSAPP_DM_POLICY"] = "pairing"
    apply_web_version_env(env, web_version)
    # Owned: a SIGKILLed dashboard must not leave a pairing bridge holding the session dir.
    return spawn_owned(
        [node, str(bridge_script), "--pair-only", "--pair-json", "--session", str(session_path)],
        purpose="whatsapp-pairing", cwd=str(bridge_dir), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", env=env, creationflags=windows_hide_flags(), umask=store_umask,
    )


def _terminate_whatsapp_pairing(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            with contextlib.suppress(Exception):
                proc.kill()
                proc.wait(timeout=3)
    if proc.poll() is not None:
        # Stopped; one we failed to stop stays covered by the owner-death supervisor. timeout=0:
        # callers run on the event loop.
        release_process_group_once_empty(proc.pid, proc=proc, timeout=0)


def _fail_whatsapp_pairing(pairing_id: str, error: str, *, proc=None, unless=_WHATSAPP_ONBOARDING_TERMINAL_STATUSES) -> None:
    """Mark the session errored unless its status is in ``unless`` (or, when
    ``proc`` is given, it has since been superseded by another process)."""
    with _whatsapp_onboarding_lock:
        record = _whatsapp_onboarding_sessions.get(pairing_id)
        if record and (proc is None or record.proc is proc) and record.status not in unless:
            record.status = "error"
            record.error = error


# Readable text for bridge pairing error codes the dashboard displays; other codes show as the bridge sent them.
_WHATSAPP_PAIRING_ERROR_TEXT = {
    "passkey_required": "This WhatsApp account requires passkey verification, which dashboard setup cannot do. "
                        "In a local terminal, run hermes whatsapp --passkey-browser followed by the path to your "
                        "Chrome or Edge executable.",
}


def _apply_pairing_event(record, payload: dict) -> None:
    event = str(payload.get("event") or "").strip()
    if event == "qr":
        qr = str(payload.get("qr") or "").strip()
        if qr:
            record.qr_payload = qr
            record.status = "waiting"
            record.error = None
    elif event == "connected":
        user = payload.get("user")
        if isinstance(user, dict):
            account_id = str(user.get("id") or "").strip()
            record.account_id = account_id or None
            record.account_name = str(user.get("name") or "").strip() or None
            record.account_phone = _whatsapp_phone_from_identifier(account_id)
        record.status = "connected"
        record.error = None
    elif event == "error":
        record.status = "error"
        code = str(payload.get("error") or "WhatsApp pairing failed.")
        record.error = _WHATSAPP_PAIRING_ERROR_TEXT.get(code, code)
    elif event == "disconnected" and record.status == "starting":
        record.status = "waiting"


def _watch_whatsapp_pairing(pairing_id: str, proc: subprocess.Popen) -> None:
    try:
        for line in proc.stdout or ():
            raw = line.strip()
            if not raw:
                continue
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                continue
            with _whatsapp_onboarding_lock:
                record = _whatsapp_onboarding_sessions.get(pairing_id)
                if not record or record.proc is not proc:
                    return
                if record.status not in {"cancelled", "expired"}:
                    _apply_pairing_event(record, payload)
        returncode = proc.wait()
        release_process_group_once_empty(proc.pid, proc=proc)
    except Exception as exc:
        _fail_whatsapp_pairing(pairing_id, str(exc), proc=proc)
        return
    # An error the bridge streamed names the cause; the exit code only says it stopped.
    _fail_whatsapp_pairing(
        pairing_id, "WhatsApp pairing process exited before pairing completed." if returncode == 0
        else f"WhatsApp pairing process exited with code {returncode}.",
        proc=proc)


def _run_whatsapp_pairing(pairing_id: str, session_path: Path, mode: str, web_version: str = "") -> None:
    with _whatsapp_onboarding_lock:
        record = _whatsapp_onboarding_sessions.get(pairing_id)
        if not record or record.status in _WHATSAPP_ONBOARDING_TERMINAL_STATUSES:
            if record:
                _release_whatsapp_reservation(record)
            return
        record.status = "installing"
        record.starting_process = True

    try:
        try:
            proc = _spawn_whatsapp_pairing_process(session_path, mode, web_version)
        except Exception as exc:
            _fail_whatsapp_pairing(pairing_id, str(exc))
            return

        with _whatsapp_onboarding_lock:
            record.starting_process = False
            record.proc = proc
            if record.status in _WHATSAPP_ONBOARDING_TERMINAL_STATUSES:
                _terminate_whatsapp_pairing(proc)
                return
            record.status = "starting"

        _watch_whatsapp_pairing(pairing_id, proc)
    finally:
        with _whatsapp_onboarding_lock:
            record.starting_process = False
            _release_whatsapp_reservation(record)


def _release_whatsapp_reservation(record: _WhatsAppOnboardingSession) -> None:
    """Call under the onboarding lock. A live writer keeps its reservation."""
    if not record.session_reserved or record.starting_process:
        return
    if record.proc is None and record.status not in _WHATSAPP_ONBOARDING_TERMINAL_STATUSES:
        return  # A queued worker has not entered its startup section yet.
    if record.proc is not None and record.proc.poll() is None:
        return
    from gateway.status_scoped_locks import release_scoped_lock

    release_scoped_lock("whatsapp-session", record.session_path)
    record.session_reserved = False
    if record.expiry_timer is not None:
        record.expiry_timer.cancel()


def _expire_whatsapp_pairing(record: _WhatsAppOnboardingSession) -> None:
    with _whatsapp_onboarding_lock:
        if record.status not in _WHATSAPP_ONBOARDING_TERMINAL_STATUSES or record.session_reserved:
            record.status = "expired"
            record.error = "WhatsApp QR setup expired. Start a new setup."
            _terminate_whatsapp_pairing(record.proc)
        _release_whatsapp_reservation(record)


def _prune_whatsapp_onboarding_sessions() -> None:
    now = time.time()
    remove_ids: list[str] = []
    for pairing_id, record in _whatsapp_onboarding_sessions.items():
        _release_whatsapp_reservation(record)
        live = record.status not in _WHATSAPP_ONBOARDING_TERMINAL_STATUSES
        if live and record.proc is not None and record.proc.poll() is not None:
            record.status = "error"
            record.error = "WhatsApp pairing process exited before pairing completed."
        if record.expires_at_ts <= now:
            _expire_whatsapp_pairing(record)
        if record.status in _WHATSAPP_ONBOARDING_TERMINAL_STATUSES and not record.session_reserved and record.expires_at_ts + 300 <= now:
            remove_ids.append(pairing_id)
    for pairing_id in remove_ids:
        _whatsapp_onboarding_sessions.pop(pairing_id, None)


def _register_whatsapp_session(session_path: Path, record) -> str:
    """Store ``record`` under a fresh pairing id, cancelling any live session on
    the same session dir (superseded by the newer setup)."""
    pairing_id = secrets.token_urlsafe(16)
    with _whatsapp_onboarding_lock:
        _prune_whatsapp_onboarding_sessions()
        for existing in _whatsapp_onboarding_sessions.values():
            if existing.session_path == str(session_path) and existing.status not in _WHATSAPP_ONBOARDING_TERMINAL_STATUSES:
                existing.status = "cancelled"
                existing.error = "Superseded by a newer WhatsApp setup session."
                _terminate_whatsapp_pairing(existing.proc)
        _whatsapp_onboarding_sessions[pairing_id] = record
    return pairing_id


def _reserve_whatsapp_session(record: _WhatsAppOnboardingSession) -> None:
    """Reserve before moving keys or launching a writer, including its queued start."""
    from gateway.status import acquire_scoped_lock

    busy = "WhatsApp is in use. Disable WhatsApp and restart the gateway, then try re-pairing again."
    for existing in _whatsapp_onboarding_sessions.values():
        if existing.session_path == record.session_path and (
            existing.status not in _WHATSAPP_ONBOARDING_TERMINAL_STATUSES
            or existing.session_reserved or existing.starting_process
            or (existing.proc is not None and existing.proc.poll() is None)
        ):
            raise HTTPException(status_code=409, detail="Another WhatsApp QR setup is still active. Cancel it or wait for it to stop before re-pairing.")
    acquired, previous = acquire_scoped_lock("whatsapp-session", record.session_path, metadata={"owner_kind": "process"})
    if not acquired or previous and previous.get("pid") == os.getpid():
        # Self-reacquisition is allowed for gateway reconnects. Reset must not
        # borrow or release a lock already held by this process.
        raise HTTPException(status_code=409, detail=busy)
    record.session_reserved = True


def _launch_whatsapp_pairing(pairing_id: str, record: _WhatsAppOnboardingSession, session_path: Path) -> None:
    from agent.memory_provider import spawn_context_thread

    record.expiry_timer = threading.Timer(_WHATSAPP_ONBOARDING_TTL_SECONDS, _expire_whatsapp_pairing, args=(record,))
    record.expiry_timer.daemon = True
    launched = False
    try:
        record.expiry_timer.start()
        spawn_context_thread(_run_whatsapp_pairing, name="whatsapp-pairing",
                             args=(pairing_id, session_path, record.mode, record.web_version)).start()
        launched = True
    finally:
        if not launched:
            record.status = "error"
            _release_whatsapp_reservation(record)


def _validated_web_version() -> str:
    """This profile's whatsapp.web_version, read once before a reset moves the session aside and handed
    to the pairing worker, so a config edit in between cannot launch with a pin nobody validated; 400
    when malformed (the pairing meant to replace the session would fail on it)."""
    from gateway.platforms.whatsapp_common import web_version_from_config, whatsapp_web_version

    try:
        return whatsapp_web_version(web_version_from_config(get_hermes_home()))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/messaging/whatsapp/onboarding/start")
async def start_whatsapp_onboarding(body: WhatsAppOnboardingStart, profile: Optional[str] = None):
    mode = _normalize_whatsapp_onboarding_mode(body.mode)
    allowed_users = _normalize_whatsapp_allowed_users(body.allowed_users)

    target_profile = body.profile or profile
    with _config_profile_scope(target_profile), _whatsapp_onboarding_lock:
        _prune_whatsapp_onboarding_sessions()
        session_path = _whatsapp_session_path()
        if any(r.session_path == str(session_path) and r.session_reserved for r in _whatsapp_onboarding_sessions.values()):
            raise HTTPException(status_code=409, detail="Another WhatsApp QR setup is still active. Cancel it or wait for it to stop before re-pairing.")
        expires_at_ts = time.time() + _WHATSAPP_ONBOARDING_TTL_SECONDS
        fields: dict[str, Any] = dict(
            proc=None, mode=mode, allowed_users=allowed_users, session_path=str(session_path),
            expires_at=datetime.fromtimestamp(expires_at_ts, UTC).isoformat().replace("+00:00", "Z"),
            expires_at_ts=expires_at_ts, profile=target_profile,
        )
        already_linked = not body.reset_session and (session_path / "creds.json").exists()
        if already_linked:  # creds on disk: report connected without pairing
            account_id, account_name, account_phone = _whatsapp_linked_account_from_session(session_path)
            fields.update(status="connected", account_id=account_id, account_name=account_name, account_phone=account_phone)

        record = _WhatsAppOnboardingSession(**fields)
        if already_linked:
            pairing_id = _register_whatsapp_session(session_path, record)
        else:
            record.web_version = _validated_web_version()
            _reserve_whatsapp_session(record)
            launched = False
            try:
                if body.reset_session:
                    _backup_whatsapp_session(session_path)
                pairing_id = _register_whatsapp_session(session_path, record)
                _launch_whatsapp_pairing(pairing_id, record, session_path)
                launched = True
            finally:
                if not launched:
                    record.status = "error"
                    _release_whatsapp_reservation(record)
    return _whatsapp_onboarding_payload(pairing_id, record)


def _whatsapp_record_or_404(pairing_id: str):
    """Call with ``_whatsapp_onboarding_lock`` held."""
    _prune_whatsapp_onboarding_sessions()
    record = _whatsapp_onboarding_sessions.get(pairing_id)
    if not record:
        raise HTTPException(status_code=404, detail=_WHATSAPP_SESSION_NOT_FOUND)
    return record


@router.get("/api/messaging/whatsapp/onboarding/{pairing_id}")
async def get_whatsapp_onboarding_status(pairing_id: str):
    with _whatsapp_onboarding_lock:
        record = _whatsapp_record_or_404(pairing_id)
        if record.status == "expired":
            raise HTTPException(status_code=410, detail=record.error or "WhatsApp setup expired.")
        return _whatsapp_onboarding_payload(pairing_id, record)


@router.post("/api/messaging/whatsapp/onboarding/{pairing_id}/apply")
async def apply_whatsapp_onboarding(pairing_id: str, body: WhatsAppOnboardingApply, profile: Optional[str] = None):
    await _wait_whatsapp_pairing_flush(pairing_id)
    with _whatsapp_onboarding_lock:
        record = _whatsapp_record_or_404(pairing_id)
        if record.status != "connected":
            raise HTTPException(status_code=409, detail="WhatsApp setup is not connected yet.")
        mode = _normalize_whatsapp_onboarding_mode(body.mode or record.mode)
        allowed_users = _normalize_whatsapp_allowed_users(record.allowed_users if body.allowed_users is None else body.allowed_users)
        if mode == "self-chat" and not allowed_users:
            allowed_users = record.account_phone or record.account_id or ""
        record_profile = record.profile

    effective_profile = body.profile or profile or record_profile
    with _onboarding_save_errors("WhatsApp onboarding apply failed", "Failed to save WhatsApp setup."):
        with _config_profile_scope(effective_profile):
            config_write_allowed_or_409("save WhatsApp setup")
            keys = ["WHATSAPP_MODE", "WHATSAPP_DM_POLICY", "WHATSAPP_ENABLED"]
            if allowed_users:
                keys.append("WHATSAPP_ALLOWED_USERS")
            for key in keys:
                env_write_allowed_or_409(key, "set")
            save_env_value("WHATSAPP_MODE", mode)
            save_env_value("WHATSAPP_DM_POLICY", "pairing")
            # Blank means "keep the existing allowlist"; explicit clearing
            # still lives in the normal config editor where the field is visible.
            if allowed_users:
                save_env_value("WHATSAPP_ALLOWED_USERS", allowed_users)
            save_env_value("WHATSAPP_ENABLED", "true")
            _write_platform_enabled("whatsapp", True)

    with _whatsapp_onboarding_lock:
        # A connected pair-only bridge may still be flushing credentials.
        # Retain it for reset's writer guard until that process has exited.
        if record.proc is None or record.proc.poll() is not None:
            _whatsapp_onboarding_sessions.pop(pairing_id, None)

    restart_result = _restart_gateway_after_whatsapp_onboarding(effective_profile)
    return {"ok": True, "platform": "whatsapp", "needs_restart": not restart_result["restart_started"], **restart_result}


async def _wait_whatsapp_pairing_flush(pairing_id: str) -> None:
    with _whatsapp_onboarding_lock:
        record = _whatsapp_record_or_404(pairing_id)
        if record.status != "connected":
            raise HTTPException(status_code=409, detail="WhatsApp setup is not connected yet.")
    if record.session_reserved and record.proc is not None:
        try:
            await asyncio.to_thread(record.proc.wait, timeout=3)
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(status_code=409, detail="WhatsApp is still saving its linked device. Wait a moment and try Save and restart again.") from exc
    with _whatsapp_onboarding_lock:
        _release_whatsapp_reservation(record)
        if record.session_reserved:
            raise HTTPException(status_code=409, detail="WhatsApp is still finishing pairing. Wait a moment and try Save and restart again.")


@router.delete("/api/messaging/whatsapp/onboarding/{pairing_id}")
async def cancel_whatsapp_onboarding(pairing_id: str):
    with _whatsapp_onboarding_lock:
        record = _whatsapp_onboarding_sessions.get(pairing_id)
        if record:
            record.status = "cancelled"
            _terminate_whatsapp_pairing(record.proc)
            _release_whatsapp_reservation(record)
            # Keep a cancelled worker visible until its process launch has
            # finished. It may still be opening the session directory.
            if not record.starting_process and (record.proc is None or record.proc.poll() is not None):
                _whatsapp_onboarding_sessions.pop(pairing_id, None)
    return {"ok": True}


# ── Telegram QR onboarding ─────────────────────────────────────

_TELEGRAM_SESSION_NOT_FOUND = "Telegram setup session was not found. Start a new setup."
_TELEGRAM_INCOMPLETE_RESPONSE = "Telegram setup service returned an incomplete response."


def _parse_expiry_ts(value: str) -> float:
    try:
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.timestamp()
    except Exception:
        return time.time() + 600


def _prune_telegram_onboarding_pairings() -> None:
    now = time.time()
    for pairing_id in [pid for pid, record in _telegram_onboarding_pairings.items() if record.expires_at_ts <= now]:
        _telegram_onboarding_pairings.pop(pairing_id, None)


_TELEGRAM_USER_ID_RE = re.compile(r"\d+")


def _normalize_telegram_user_id(value: Any) -> str | None:
    normalized = str(value or "").strip()
    return normalized if _TELEGRAM_USER_ID_RE.fullmatch(normalized) else None


def _telegram_record_or_404(pairing_id: str):
    """Call with ``_telegram_onboarding_lock`` held."""
    _prune_telegram_onboarding_pairings()
    record = _telegram_onboarding_pairings.get(pairing_id)
    if not record:
        raise HTTPException(status_code=404, detail=_TELEGRAM_SESSION_NOT_FOUND)
    return record


def _telegram_ready_payload(record) -> dict[str, Any]:
    return {
        "status": "ready", "bot_username": record.bot_username,
        "owner_user_id": record.owner_user_id, "expires_at": record.expires_at,
    }


async def _telegram_onboarding_request(method: str, path: str, *, body=None, bearer_token=None) -> dict[str, Any]:
    return await asyncio.to_thread(_telegram_onboarding_request_sync, method, path, body=body, bearer_token=bearer_token)


@router.post("/api/messaging/telegram/onboarding/start")
async def start_telegram_onboarding(body: TelegramOnboardingStart):
    bot_name = (body.bot_name or "Hermes Agent").strip() or "Hermes Agent"
    payload = await _telegram_onboarding_request("POST", "/v1/telegram/pairings", body={"bot_name": bot_name})

    def field(key: str) -> str:
        return str(payload.get(key) or "").strip()

    pairing_id, poll_token, expires_at, deep_link = map(field, ("pairing_id", "poll_token", "expires_at", "deep_link"))
    if not pairing_id or not poll_token or not expires_at or not deep_link:
        raise HTTPException(status_code=502, detail=_TELEGRAM_INCOMPLETE_RESPONSE)

    with _telegram_onboarding_lock:
        _prune_telegram_onboarding_pairings()
        _telegram_onboarding_pairings[pairing_id] = _TelegramOnboardingPairing(
            poll_token=poll_token, expires_at=expires_at, expires_at_ts=_parse_expiry_ts(expires_at))

    return {
        "pairing_id": pairing_id, "suggested_username": field("suggested_username"), "deep_link": deep_link,
        "qr_payload": str(payload.get("qr_payload") or deep_link).strip(), "expires_at": expires_at,
    }


@router.get("/api/messaging/telegram/onboarding/{pairing_id}")
async def get_telegram_onboarding_status(pairing_id: str):
    with _telegram_onboarding_lock:
        record = _telegram_record_or_404(pairing_id)
        if record.bot_token:
            return _telegram_ready_payload(record)
        poll_token = record.poll_token

    payload = await _telegram_onboarding_request(
        "GET", f"/v1/telegram/pairings/{urllib.parse.quote(pairing_id, safe='')}", bearer_token=poll_token)
    status = str(payload.get("status") or "").strip()
    if status == "waiting":
        with _telegram_onboarding_lock:
            current = _telegram_onboarding_pairings.get(pairing_id)
            expires_at = current.expires_at if current else ""
        return {"status": "waiting", "expires_at": expires_at}

    if status == "ready":
        bot_token = str(payload.get("token") or "").strip()
        if not bot_token:
            raise HTTPException(status_code=502, detail=_TELEGRAM_INCOMPLETE_RESPONSE)
        with _telegram_onboarding_lock:
            record = _telegram_onboarding_pairings.get(pairing_id)
            if not record:
                raise HTTPException(status_code=404, detail=_TELEGRAM_SESSION_NOT_FOUND)
            record.bot_token = bot_token
            record.bot_username = str(payload.get("bot_username") or "").strip() or None
            record.owner_user_id = _normalize_telegram_user_id(payload.get("owner_user_id"))
            return _telegram_ready_payload(record)

    if status in {"expired", "claimed"}:
        with _telegram_onboarding_lock:
            _telegram_onboarding_pairings.pop(pairing_id, None)
        raise HTTPException(status_code=410, detail=_telegram_onboarding_error_message(
            status, "Telegram setup is no longer available. Start a new setup."))

    raise HTTPException(status_code=502, detail="Telegram setup service returned an unknown status.")


@router.post("/api/messaging/telegram/onboarding/{pairing_id}/apply")
async def apply_telegram_onboarding(pairing_id: str, body: TelegramOnboardingApply, profile: Optional[str] = None):
    normalized_ids = [_normalize_telegram_user_id(raw_id) for raw_id in body.allowed_user_ids]
    if not all(normalized_ids):
        raise HTTPException(status_code=400, detail="Allowed Telegram user IDs must be numeric.")
    allowed_user_ids = list(dict.fromkeys(normalized_ids))
    if not allowed_user_ids:
        raise HTTPException(status_code=400, detail="Add at least one allowed Telegram user ID.")

    with _telegram_onboarding_lock:
        record = _telegram_record_or_404(pairing_id)
        bot_token = record.bot_token
        bot_username = record.bot_username
        if not bot_token:
            raise HTTPException(status_code=409, detail="Telegram setup is not ready yet.")

    effective_profile = body.profile or profile

    def _apply():
        with _profile_scope(effective_profile):
            config_write_allowed_or_409("save Telegram setup")
            env_write_allowed_or_409("TELEGRAM_BOT_TOKEN", "set")
            env_write_allowed_or_409("TELEGRAM_ALLOWED_USERS", "set")
            with SAVE_GATE.save():
                save_env_value("TELEGRAM_BOT_TOKEN", bot_token)
                save_env_value("TELEGRAM_ALLOWED_USERS", ",".join(allowed_user_ids))
                _write_platform_enabled("telegram", True)

    with _onboarding_save_errors("Telegram onboarding apply failed", "Failed to save Telegram setup."):
        await asyncio.to_thread(_apply)

    with _telegram_onboarding_lock:
        _telegram_onboarding_pairings.pop(pairing_id, None)

    # Best-effort restart: the QR flow pulls users into Telegram on another device, so a
    # saved token waiting on a manual restart click reads as "Hermes is broken" from the
    # chat side. The save stays authoritative; a failed restart is reported for the UI banner.
    restart_result = _restart_gateway_after(effective_profile, what="Telegram onboarding", label="Telegram onboarding")
    return {
        "ok": True, "platform": "telegram", "bot_username": bot_username,
        "needs_restart": not restart_result["restart_started"], **restart_result,
    }


@router.delete("/api/messaging/telegram/onboarding/{pairing_id}")
async def cancel_telegram_onboarding(pairing_id: str):
    with _telegram_onboarding_lock:
        _telegram_onboarding_pairings.pop(pairing_id, None)
    return {"ok": True}


# ── platform list / update / test ──────────────────────────────


@router.get("/api/messaging/platforms")
async def get_messaging_platforms(profile: Optional[str] = None):
    # Profile-scoped so the global profile switcher shows the TARGET profile's channel state.
    def _run():
        # Profile-scoped so the dashboard's global profile switcher shows the TARGET profile's channel
        # credentials/state, not the root install's. load_env() honors the HERMES_HOME contextvar override;
        # the gateway status readers do NOT (they resolve process-level paths), so the profile directory is
        # passed explicitly for those (#71211).
        # Without ``_profile_scope``'s process-wide lock: this only reads, and the first read of a profile loads
        # its plugins and the plugin catalog, which made every other scoped request wait for seconds.
        with _config_profile_scope(profile) as scoped_dir:
            # Taken before the list is built: a move while it builds shows up as a changed signature on
            # the page's next poll instead of being lost.
            signature = platform_list_signature(get_hermes_home())
            return {
                "signature": signature,
                "env_path": str(get_env_path()),
                "gateway_start_command": " ".join(["hermes", *_gateway_subcommand(profile, "start")]),
                "platforms": _platform_payloads(scoped_dir, _messaging_platform_catalog()),
                # Catalog platforms this profile can add: picking one installs it (POST below).
                "available": [row.to_dict() for row in available_catalog_platforms()],
            }

    return await asyncio.to_thread(_run)


def _whatsapp_extra_config() -> dict[str, Any]:
    """``platforms.whatsapp.extra`` of the config in scope (call inside ``_profile_scope``), else {}."""
    extra = ((load_config().get("platforms") or {}).get("whatsapp") or {}).get("extra")
    return extra if isinstance(extra, dict) else {}


def _whatsapp_served_session_dir() -> Path:
    """The session dir the WhatsApp ADAPTER resolves for the profile in scope (call inside ``_profile_scope``).

    ``platforms.whatsapp.extra.session_path`` moves the session away from the onboarding default,
    so credential reads and every bridge-identity comparison must follow this dir — not the
    onboarding helper's, which would read (and compare against) another profile's session.
    """
    from plugins.platforms.whatsapp.adapter import _session_dir

    return _session_dir(_whatsapp_extra_config())


def _whatsapp_bridge_endpoint(session_path: Path) -> tuple[int, str]:
    """``(port, token)`` of the bridge that serves ``session_path`` (call inside ``_profile_scope``).

    The token is read READ-ONLY from the session's ``.bridge-token`` — never minted: only the
    adapter that spawned the bridge writes it, and a bridge spawned without a token serves
    nothing. The port comes from line 3 of the session's ``bridge.pid``, the ``--port`` the
    adapter serving THIS session wrote at spawn, so the probe is bound to the very listener
    that serves these credentials; without a pidfile it falls back to the read-only standalone
    resolution (explicit ``extra.bridge_port``, else the profile's ``bridge_port`` record, else
    3000). ValueError/OSError propagate: an unresolvable endpoint is the caller's fail-closed
    ``bridge_endpoint_unresolved``, never a guessed probe target.
    """
    from plugins.platforms.whatsapp.adapter import _read_bridge_pidfile, _read_bridge_token

    token = _read_bridge_token(session_path)
    port = _read_bridge_pidfile(session_path)[2]
    if port is None:
        from plugins.platforms.whatsapp.bridge_ownership import standalone_bridge_port

        port = standalone_bridge_port(get_hermes_home(), _whatsapp_extra_config().get("bridge_port"))
    return port, token


async def _live_whatsapp_bridge(port: int, token: str, session_path: Path) -> tuple[bool, str]:
    """``(connected, reason)``: is the bridge on 127.0.0.1:*port* LIVE and serving *session_path*?

    Probes the bridge's own authenticated ``/health`` (HMAC challenge first, so the bearer is
    never handed to an impostor) and only passes on ``status == "connected"`` for this session
    dir. Adapter state alone proves nothing: ``_wait_for_bridge`` proceeds after a 30s timeout
    and the adapter is marked connected anyway. Unreachable/unauthenticated/foreign/disconnected
    (and any probe error) all fail closed with the matching reason; "" means connected.
    """
    if not token:
        return False, "bridge_token_missing"
    try:
        import aiohttp
        from plugins.platforms.whatsapp.adapter import _authenticated_bridge_health

        # 127.0.0.1 exactly as the bridge binds it: localhost may resolve to ::1 and reach a different listener.
        async with aiohttp.ClientSession() as session:
            ok, health = await _authenticated_bridge_health(
                session, f"http://127.0.0.1:{port}", token, aiohttp.ClientTimeout(total=2),
            )
    except Exception:  # health: allow BLE001 -- fail-closed probe boundary: any failure means "no live verdict", logged with traceback
        # Fail closed at the trust boundary: anything raised under the probe (refused port,
        # timeout, missing aiohttp) carries no identity evidence, so it is never "connected".
        _log.debug("WhatsApp bridge probe on 127.0.0.1:%s failed", port, exc_info=True)
        return False, "bridge_unreachable"
    if not ok:
        return False, "bridge_unauthenticated"
    if not isinstance(health, dict):
        return False, "bridge_no_health"
    reported = health.get("session")
    if reported and str(reported) != str(session_path):
        return False, "bridge_foreign_session"
    if health.get("status") != "connected":
        return False, "bridge_disconnected"
    return True, ""


@router.get("/api/messaging/whatsapp/identity")
async def get_whatsapp_identity(profile: Optional[str] = None):
    """Return the live self-chat account identity, or a fail-closed result.

    Identity is returned only when the bridge serving the ADAPTER-resolved session dir answers
    an authenticated ``/health`` with ``status == "connected"`` for that same session dir.
    Adapter state alone is insufficient: ``_wait_for_bridge`` proceeds after a 30s timeout and
    the adapter is marked connected anyway, so the final verdict is always the bridge's own.
    ``reason`` names the failed rung when ``connected`` is false (None when it is true).
    """
    def _run() -> dict[str, Any]:
        with _profile_scope(profile) as scoped_dir:
            session_path = _whatsapp_served_session_dir()
            payload = _platform_payloads(scoped_dir, [_require_platform("whatsapp")])[0]
            mode = str(payload.get("whatsapp_setup", {}).get("mode") or "").strip()
            account_id, account_name, account_phone = _whatsapp_linked_account_from_session(session_path)
            port, token, endpoint_error = 0, "", False
            try:
                port, token = _whatsapp_bridge_endpoint(session_path)
            except Exception:  # health: allow BLE001 -- fail-closed boundary: an unresolvable endpoint closes the route, logged with traceback
                # Fail closed: without a provable (port, token) pair there is no safe probe target.
                _log.debug("WhatsApp bridge endpoint for %s unresolved", session_path, exc_info=True)
                endpoint_error = True
            return {
                "session_path": session_path,
                "payload": payload,
                "mode": mode,
                "account_id": account_id,
                "account_name": account_name,
                "account_phone": account_phone,
                "port": port,
                "token": token,
                "endpoint_error": endpoint_error,
            }

    probe = await asyncio.to_thread(_run)
    session_path: Path = probe["session_path"]
    payload: dict[str, Any] = probe["payload"]
    adapter_ready = (
        payload.get("gateway_running") is True
        and payload.get("state") == "connected"
        and probe["mode"] == "self-chat"
        and bool(probe["account_phone"])
    )
    if probe["endpoint_error"]:
        live, reason = False, "bridge_endpoint_unresolved"
    elif not adapter_ready:
        # Cheap rung first: a not-ready adapter is never probed, so a stopped gateway cannot
        # turn a foreign listener on the port into identity evidence.
        live, reason = False, "adapter_not_connected"
    else:
        live, reason = await _live_whatsapp_bridge(probe["port"], probe["token"], session_path)
    connected = live  # already implies adapter_ready: the bridge verdict only runs on a ready adapter
    if connected:
        account_id, account_name, account_phone = probe["account_id"], probe["account_name"], probe["account_phone"]
    else:
        account_id = account_name = account_phone = None
    return {
        "connected": connected,
        "account_id": account_id,
        "account_name": account_name,
        "account_phone": account_phone,
        "reason": None if connected else reason,
    }


@router.get("/api/messaging/platforms/signature")
async def get_messaging_platforms_signature(profile: Optional[str] = None):
    """The digest ``GET /api/messaging/platforms`` returns as ``signature``, without building the list:
    the Channels page polls it while visible and reloads when it moves (a platform plugin the background
    default install or another terminal added, the gateway coming up), the dashboard's twin of Desktop's
    ``platforms.changed``. Stat-cheap, so it skips ``_profile_scope``'s process-wide lock."""
    def _run():
        with _config_profile_scope(profile):
            return {"signature": platform_list_signature(get_hermes_home())}

    return await asyncio.to_thread(_run)


@router.post("/api/messaging/catalog/{name}/install")
async def install_messaging_catalog_platform(name: str, body: MessagingCatalogInstall, profile: Optional[str] = None):
    """Install and enable one catalog platform into the target profile, through the catalog install
    every surface uses (pinned commit, kill list, scan). A refusal is ``ok: false`` with the reason and
    the one command that installs it; the card's platforms are the ids it registered. The install
    clones and resolves dependencies, so it runs outside ``_profile_scope``'s process-wide lock (the
    installer serializes its own config writes), like the Plugins page's installs."""
    def _run():
        with _config_profile_scope(body.profile or profile):
            return install_catalog_platform(name)

    return await asyncio.to_thread(_run)


def _multiplex_port_binding_conflict(platform_id: str, requested_profile: Optional[str]) -> Optional[str]:
    """Reason enabling ``platform_id`` on the target profile is pointless under a multiplexed
    gateway, or ``None`` when allowed.

    With ``gateway.multiplex_profiles`` on, the default profile's listener already mirrors
    ``api_server`` and ``webhook`` at ``/p/<profile>/`` for every profile, so a SECONDARY must not
    enable a second one. Every other inbound-port platform (Twilio, LINE, Teams, ...) IS allowed on a
    secondary: the gateway serves it on the shared listener at ``/p/<profile>/<path>``.
    """
    from gateway.config import SHARED_LISTENER_MIRROR_PLATFORMS

    if platform_id not in SHARED_LISTENER_MIRROR_PLATFORMS:
        return None

    requested = (requested_profile or "").strip()
    if not requested or requested.lower() == "current":
        from hermes_cli.profiles import get_active_profile_name

        # The dashboard's own profile. "custom" (unrecognized HERMES_HOME) is outside
        # the profiles tree, so a multiplexed gateway never serves it.
        target = get_active_profile_name()
    else:
        _resolve_profile_dir(requested)  # same 400/404 as _profile_scope
        target = requested
    if target in ("default", "custom"):
        return None

    # The flag that matters is the one the shared gateway settled at startup: its served record when
    # it runs, else the DEFAULT profile's explicit config (plus the process-wide
    # GATEWAY_MULTIPLEX_PROFILES override). An unset flag is decided by the gateway, not guessed here.
    from hermes_cli.gateway_multiplex_mode import default_gateway_multiplexes
    if not default_gateway_multiplexes():
        return None

    return (
        f"Cannot enable '{platform_id}' on profile '{target}': gateway.multiplex_profiles is on and the "
        f"default profile's listener already serves it for every profile at /p/{target}/. Configure it "
        "on the default profile instead (disabling or clearing it here is still allowed)."
    )


@router.put("/api/messaging/platforms/{platform_id}")
async def update_messaging_platform(platform_id: str, body: MessagingPlatformUpdate, profile: Optional[str] = None):
    target_profile = body.profile or profile

    def _resolve():
        # Plugin platforms (and their value rules) are registered per profile: resolve them in the
        # target's scope, the catalog GET /api/messaging/platforms?profile= lists.
        with _profile_scope(target_profile):
            return _require_platform(platform_id), _env_value_rules(platform_id)

    entry, env_value_rules = await asyncio.to_thread(_resolve)
    if body.enabled:
        conflict = await asyncio.to_thread(_multiplex_port_binding_conflict, platform_id, target_profile)
        if conflict:
            # Reject BEFORE any .env/config.yaml write so the profile stays
            # loadable by the multiplexed gateway.
            _log.info(
                "Rejected messaging platform update: platform=%s profile=%s "
                "(multiplex port-binding conflict)", platform_id, target_profile or "current",
            )
            raise HTTPException(status_code=409, detail=conflict)

    allowed_env = set(entry["env_vars"])

    def _check_allowed(key: str) -> None:
        if key not in allowed_env:
            raise HTTPException(status_code=400, detail=f"{key} is not configurable for {entry['name']}")

    def _apply():
        with _profile_scope(target_profile):
            config_write_allowed_or_409(f"save messaging platform {platform_id}")
            updates: dict[str, str] = {}

            # Validate the whole request before clearing or replacing anything.
            for key in body.clear_env:
                _check_allowed(key)
            for key, value in body.env.items():
                _check_allowed(key)
                trimmed = value.strip()
                if not trimmed:
                    continue
                if is_redacted_credential_preview(trimmed):
                    raise HTTPException(status_code=400, detail=REDACTED_CREDENTIAL_WRITE_DETAIL)
                _validate_messaging_env_value(env_value_rules, key, trimmed)
                updates[key] = trimmed

            # Every target `.env` key is checked before the first write, so a
            # locked key refuses the whole update instead of a partial save.
            for key in body.clear_env:
                env_write_allowed_or_409(key, "remove")
            for key in updates:
                env_write_allowed_or_409(key, "set")

            with SAVE_GATE.save():
                for key in body.clear_env:
                    remove_env_value(key)
                for key, value in updates.items():
                    save_env_value(key, value)

                if body.enabled is not None:
                    _write_platform_enabled(platform_id, body.enabled)

    with http_failure(f"PUT /api/messaging/platforms/{platform_id} failed", 500, detail="Internal server error"):
        await asyncio.to_thread(_apply)

        # Audit trail for channel config mutations: names only, never values.
        _log.info(
            "Messaging platform updated: platform=%s profile=%s enabled=%s "
            "env_keys=%s cleared_keys=%s",
            platform_id, target_profile or "current", body.enabled, sorted(body.env), sorted(body.clear_env),
        )
        # The running gateway serving this profile starts/restarts/stops the platform's adapter now
        # and says whether it could; only a "no" (or no answer) leaves a restart to the user.
        live = await asyncio.to_thread(_apply_platform_live, target_profile, platform_id)
        return {"ok": True, "platform": platform_id, "hot_served": live["applied"], "live": live}


# Platform states after which a restart would change nothing: it runs (or is reconnecting) live, or
# the saved config does not enable it.
_LIVE_SETTLED_STATES = frozenset({"connected", "retrying", "disabled", "not_configured", "shared", None})


def _apply_platform_live(profile: Optional[str], platform_id: str) -> dict:
    """Ask the gateway serving ``profile`` (its own, or the multiplexer serving it) to reconcile that
    profile's platforms now. ``{"applied", "state"?, "detail"?}``: ``applied`` False means only a restart
    applies the save (no gateway answered, one predating the verb, or the adapter could not be built)."""
    from hermes_cli.gateway import _current_profile_name
    from hermes_cli.gateway_platform_live import reconcile_running_gateway_platforms
    from hermes_constants import get_hermes_home
    name = (profile or "").strip() or _current_profile_name() or "default"
    with _profile_scope(profile):
        home = Path(get_hermes_home())
    answer = reconcile_running_gateway_platforms(name, home)
    if answer is None:
        # A multiplexer predating the verb still rebuilds a named profile from its rescan.
        return {"applied": _notify_multiplexer_hot_serve(profile)}
    if answer.get("pending"):
        return {"applied": True, "state": "connecting"}
    state = (answer.get("platforms") or {}).get(platform_id)
    if state not in _LIVE_SETTLED_STATES and (missing := _missing_credentials(profile, platform_id)):
        # Enabled before its credentials were saved: a restart would not start it either.
        return {"applied": True, "state": "not_configured", "detail": f"needs {', '.join(missing)}"}
    live = {"applied": bool(answer.get("applied")) and state in _LIVE_SETTLED_STATES, "state": state}
    if answer.get("error"):
        live["detail"] = str(answer["error"])
    elif state == "unavailable":
        live["detail"] = ((answer.get("reasons") or {}).get(platform_id)
                          or "the running gateway could not build this platform's adapter")
    return live


def _missing_credentials(profile: Optional[str], platform_id: str) -> list[str]:
    """What ``profile`` still lacks for the gateway to call the platform configured (its own
    ``get_connected_platforms`` verdict over the env-overlaid config): the registration's unset
    ``required_env`` names, or ``["credentials"]`` when it names none. Empty when it is configured."""
    from gateway.config import load_gateway_config
    from gateway.platform_registry import platform_registry
    with _profile_scope(profile):
        config = load_gateway_config()
        platform = next((p for p in config.platforms if p.value == platform_id), None)
        if platform is None or platform in config.get_connected_platforms():
            return []
        entry = platform_registry.get(platform_id)
        env = load_env()
        names = list(entry.required_env) if entry is not None else []
        return [n for n in names if not str(env.get(n) or "").strip()] or ["credentials"]


def _notify_multiplexer_hot_serve(profile: Optional[str]) -> bool:
    """True when a live multiplexer serves the written profile and was told to rebuild its adapters.
    Unscoped (no ``?profile=``) means THIS process's profile: Desktop routes a pooled
    ``hermes --profile X serve`` without the query (#109088), so X must resolve here too."""
    from hermes_cli.gateway import _current_profile_name, named_profile_served_by_running_multiplexer
    from hermes_cli.gateway_multiplex_served import notify_multiplexer_profiles_changed
    name = (profile or "").strip() or _current_profile_name()
    if not name or name == "default" or not named_profile_served_by_running_multiplexer(name):
        return False
    return notify_multiplexer_profiles_changed(name) is not None


def _gate_env(name: str) -> str:
    """Per-profile allow/deny gate env read, always stripped (gateway seam)."""
    from gateway.platforms._shared import platform_gate_env

    return platform_gate_env(name)


def _platform_authz_env_names(platform_id: str) -> tuple[str, str]:
    """``(allowed_users_env, allow_all_env)`` for a platform, honoring plugin registry
    entries. Empty strings mean "this platform has no per-user authorization surface"
    (webhook-style trusted inbound or unknown), so no posture is computed for it."""
    allowed = allow_all = ""
    with contextlib.suppress(Exception):
        from gateway.platform_registry import platform_registry

        from gateway.platform_env import authz_field

        entry = platform_registry.get(platform_id)
        if entry is not None and getattr(entry, "trusted_inbound", False) is True:
            return "", ""
        allowed = authz_field(platform_id, "allowed_users_env", entry) or ""
        allow_all = authz_field(platform_id, "allow_all_env", entry) or ""
    return allowed, allow_all


def _platform_dm_policy(platform_id: str) -> str:
    """Effective ``dm_policy`` for the ACTIVE profile's ``platforms.<id>`` config
    (``open``/``allowlist``/``disabled``/``pairing``). The default here is NOT the adapter
    default: adapters without a config key never consult ``dm_policy`` in
    ``_principal_authorized``, so a policy-shaped key only matters where one exists."""
    with contextlib.suppress(Exception):
        plat_cfg = (load_config().get("platforms") or {}).get(platform_id)
        if isinstance(plat_cfg, dict):
            policy = str(plat_cfg.get("extra", {}).get("dm_policy") or "").strip().lower()
            if policy:
                return policy
    return ""


def _count_csv(value: str) -> int:
    return len([part for part in (value or "").split(",") if part.strip()])


def _messaging_platform_posture(
    platform_id: str, entry: dict[str, Any], scoped: bool, authz_env: tuple[str, str]
) -> dict[str, Any] | None:
    """Auth-posture verdict for a CONNECTED platform (must be called inside the profile
    scope, after the connectivity chain has already reported ``connected``).

    Mirrors the decision ladder of ``AuthorizationMixin._principal_authorized``
    (gateway/authz_mixin.py) for the "can any user reach the bot" question, evaluated
    against the ACTIVE profile's env/config only — never the dashboard process's
    ``os.environ`` (which carries the ROOT profile's credentials, #66030):

    - allow-all flags: ``{PLATFORM}_ALLOW_ALL_USERS`` then ``GATEWAY_ALLOW_ALL_USERS``
    - allowlists: the platform's ``{PLATFORM}_ALLOWED_USERS``, ``GATEWAY_ALLOWED_USERS``,
      plus the Telegram group vars (a group-only grant still authorizes real users)
    - pairing grants: approved users in the profile's pairing store (the gateway honors
      the store as a UNION with the allowlists)
    - adapter/config-enforced policy (``dm_policy: allowlist`` with an ``allow_from``):
      the own-policy adapters (WeCom, WhatsApp, plugins such as Weixin and QQ Bot) gate at intake

    Everything failing → deny-all: the connection is up but no sender can get through,
    which the Channels "Test" button must not render as a plain green "connected".
    Returns ``None`` when the platform has no per-user authorization surface at all.
    *authz_env* is :func:`_platform_authz_env_names`, resolved OUTSIDE the profile scope (see
    :func:`_env_value_rules`: the scope's registry overlay may not hold the entry).
    """
    allowed_env, allow_all_env = authz_env
    if not allowed_env:
        return None

    # Same scoped-vs-process split _platform_enablement uses: under a named profile the
    # process env belongs to the ROOT install and must not authorize anyone here, and a
    # profile's .env must not borrow the root's allowlists (false green) either.
    def gate_env(name: str) -> str:
        if scoped:
            return load_env().get(name, "")
        return _gate_env(name)

    if allow_all_env and gate_env(allow_all_env).lower() in ("true", "1", "yes"):
        return {"posture": "open", "message": f"{entry['name']} is open: {allow_all_env} is set."}
    if gate_env("GATEWAY_ALLOW_ALL_USERS").lower() in ("true", "1", "yes"):
        return {"posture": "open", "message": "Gateway is open: GATEWAY_ALLOW_ALL_USERS is set."}

    allowlists = {
        allowed_env: gate_env(allowed_env),
        "GATEWAY_ALLOWED_USERS": gate_env("GATEWAY_ALLOWED_USERS"),
        "TELEGRAM_GROUP_ALLOWED_USERS": gate_env("TELEGRAM_GROUP_ALLOWED_USERS") if platform_id == "telegram" else "",
        "TELEGRAM_GROUP_ALLOWED_CHATS": gate_env("TELEGRAM_GROUP_ALLOWED_CHATS") if platform_id == "telegram" else "",
    }
    for env_name, value in allowlists.items():
        if value.strip():
            n = _count_csv(value)
            return {
                "posture": "allowlist",
                "message": f"Connected. {n} user{'s' if n != 1 else ''} allowlisted via {env_name}.",
            }

    if _platform_dm_policy(platform_id) == "allowlist":
        return {"posture": "allowlist", "message": "Connected. Access restricted by the configured allow_from policy."}

    # Pairing grants: the profile's approved users (the gateway honors the store as a
    # union with any allowlist, gateway/authz_mixin.py `_pairing_store_for`).
    approved = pending = 0
    with contextlib.suppress(Exception):
        from gateway.pairing import PairingStore

        store = PairingStore()
        approved = len(store.list_approved(platform_id))
        pending = len(store.list_pending(platform_id))
    if approved:
        return {
            "posture": "pairing",
            "message": f"Connected. {approved} user{'s' if approved != 1 else ''} paired.",
        }

    base = (
        f"{entry['name']} is connected, but no users are authorized yet — "
        f"set {allowed_env}, approve a pairing request, or enable pairing for new users."
    )
    if pending:
        base += f" {pending} pairing request{'s' if pending != 1 else ''} pending approval."
    return {"posture": "deny_all", "message": base}


@router.post("/api/messaging/platforms/{platform_id}/test")
async def test_messaging_platform(platform_id: str, profile: Optional[str] = None):
    def _run():
        with _profile_scope(profile) as scoped_dir:
            entry = _require_platform(platform_id)
            authz_env = _platform_authz_env_names(platform_id)
            payload = _platform_payloads(scoped_dir, [entry])[0]
            posture = None
            if payload["state"] == "connected":
                # Still inside the profile scope: load_env()/load_config()/PairingStore
                # must resolve the ACTIVE profile's env/config/pairing store, not the
                # dashboard process's root home.
                posture = _messaging_platform_posture(platform_id, entry, scoped_dir is not None, authz_env)
            return entry, payload, posture

    entry, payload, posture = await asyncio.to_thread(_run)

    def result(ok: bool, message: str) -> dict[str, Any]:
        return {"ok": ok, "state": payload["state"], "message": message}

    if not payload["enabled"]:
        return result(False, f"{entry['name']} is disabled. Enable it, then restart the gateway.")
    if not payload["configured"]:
        missing = [field["key"] for field in payload["env_vars"] if field["required"] and not field["is_set"]]
        return result(False, f"Missing required setup: {', '.join(missing)}" if missing else "Platform setup is incomplete.")
    if not payload["gateway_running"]:
        return result(False, "Gateway is not running. Restart the gateway to connect this platform.")
    if payload["state"] == "connected":
        # Non-breaking extension (#66030): keep ok=True (the connection is genuinely up)
        # but surface the platform's auth posture so the UI can render yellow on
        # connected-but-unreachable, and say exactly what to configure.
        if posture is None:
            return result(True, f"{entry['name']} is connected.")
        return {
            "ok": True,
            "state": payload["state"],
            "message": posture["message"],
            "auth_posture": posture["posture"],
        }
    if payload.get("error_message"):
        return result(False, payload["error_message"])
    return result(False, "Setup looks complete, but the gateway has not reported a connection yet. Restart the gateway.")
