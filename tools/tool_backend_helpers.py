"""Shared helpers for tool backend selection."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

from agent.secret_scope import UnscopedSecretError, current_secret_scope, get_secret, is_multiplex_active
from hermes_cli.config_backend import supports_file_tooling
from utils import is_truthy_value

logger = logging.getLogger(__name__)
_DEFAULT_BROWSER_PROVIDER = "local"
_DEFAULT_MODAL_MODE = "auto"
_VALID_MODAL_MODES = {"auto", "direct", "managed"}


def managed_nous_tools_enabled(*, force_fresh: bool = False) -> bool:
    """Coarse gate: entitled to the Nous Tool Gateway (paid Portal access OR a live free
    pool). Fails closed on unknown/error — never blocks startup. Callers narrow per category
    via ``tool_gateway_entitled_for``; ``force_fresh`` is for flows needing a just-bought grant."""
    try:
        from hermes_cli.nous_account import get_nous_portal_account_info
        # Branched call, not ``force_fresh=force_fresh``: tests stub the reader with zero-arg lambdas.
        account_info = (get_nous_portal_account_info(force_fresh=True) if force_fresh
                        else get_nous_portal_account_info())
        return bool(account_info.logged_in) and account_info.tool_gateway_entitled
    except Exception:
        return False


def nous_tool_gateway_unavailable_message(capability: str = "the Nous Tool Gateway", *,
                                          force_fresh: bool = False) -> str:
    """Return account-aware guidance for an unavailable Nous Tool Gateway path."""
    try:
        from hermes_cli.nous_account import (
            format_nous_portal_entitlement_message, get_nous_portal_account_info)
        message = format_nous_portal_entitlement_message(
            get_nous_portal_account_info(force_fresh=force_fresh), capability=capability,
            in_chat=True)
        if message:
            return message
    except Exception:
        pass
    return (f"{capability} is unavailable. Run `hermes model` to refresh your "
            "Nous Portal login and billing status.")


def normalize_browser_cloud_provider(value: object | None) -> str:
    """Return a normalized browser provider key."""
    provider = str(value or _DEFAULT_BROWSER_PROVIDER).strip().lower()
    return provider or _DEFAULT_BROWSER_PROVIDER


def coerce_modal_mode(value: object | None) -> str:
    """Return the requested modal mode when valid, else the default."""
    mode = str(value or _DEFAULT_MODAL_MODE).strip().lower()
    return mode if mode in _VALID_MODAL_MODES else _DEFAULT_MODAL_MODE


def has_direct_modal_credentials() -> bool:
    """Return True when direct Modal credentials/config are available. The token pair is a
    profile credential: read it through the secret scope so the default profile's Modal
    account never selects the direct backend for a multiplexed secondary. The host-wide
    ``~/.modal.toml`` login counts only for the process's own profile: ``ModalEnvironment``
    refuses it for a routed profile, so selection and status must not offer it there."""
    from agent.secret_scope import UnscopedSecretError, get_secret, serves_routed_profile

    names = ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")
    if serves_routed_profile():
        try:
            return all((get_secret(name) or "").strip() for name in names)
        except UnscopedSecretError:
            return False
    if all(_scoped_credential(name) for name in names):
        return True
    try:
        return (Path.home() / ".modal.toml").exists()
    except OSError:  # includes PermissionError on Path.home()
        return False


def resolve_modal_backend_state(modal_mode: object | None, *, has_direct: bool,
                                managed_ready: bool,
                                managed_enabled: bool | None = None) -> dict[str, Any]:
    """Resolve direct vs managed Modal backend: ``direct``/``managed`` are exclusive; ``auto``
    prefers managed when available, else direct."""
    requested_mode = coerce_modal_mode(modal_mode)
    if managed_enabled is None:
        managed_enabled = managed_nous_tools_enabled()
    managed_ok = managed_enabled and managed_ready
    exclusive = {"managed": "managed" if managed_ok else None,
                 "direct": "direct" if has_direct else None}
    selected_backend = exclusive.get(
        requested_mode, "managed" if managed_ok else "direct" if has_direct else None)
    return {"requested_mode": requested_mode, "mode": requested_mode, "has_direct": has_direct,
            "managed_ready": managed_ready,
            "managed_mode_blocked": requested_mode == "managed" and not managed_enabled,
            "selected_backend": selected_backend}


def _scoped_credential(name: str) -> str:
    """Read a credential env var under the active profile secret scope. An unscoped multiplexed
    read misses (``""``) rather than borrowing ``os.environ``, the launch profile's env."""
    try:
        return (get_secret(name, "") or "").strip()
    except UnscopedSecretError:
        return ""


def _dotenv_value(env_var: str) -> str:
    """``.env`` value via ``hermes_cli.config.get_env_value`` (``""`` when unavailable)."""
    try:
        from hermes_cli.config import get_env_value
        return str(get_env_value(env_var) or "").strip()
    except Exception:  # pragma: no cover — config is in-repo
        return ""


def _env_source_suppressed(provider_id: str, env_var: str) -> bool:
    """``hermes auth remove <provider>`` records ``env:<VAR>`` in ``suppressed_sources`` and promises
    the variable is ignored until ``hermes auth add``; a value still living in a long-running
    gateway's process environment (inherited across update restarts) must honor that too."""
    if not provider_id:
        return False
    try:
        from hermes_cli.auth import is_source_suppressed
        return is_source_suppressed(provider_id, f"env:{env_var}")
    except Exception:  # pragma: no cover — auth store unreadable: keep prior behavior
        return False


def _own_pool_row_ids(auth_store: dict[str, Any], pool_key: str) -> set[str]:
    """Row ids *auth_store* itself holds for *pool_key* (no global-root fallback)."""
    pool = auth_store.get("credential_pool")
    rows = pool.get(pool_key) if isinstance(pool, dict) else None
    return {r.get("id") for r in rows if isinstance(r, dict) and r.get("id")} if isinstance(rows, list) else set()


def resolve_provider_secret(env_var: str, provider_id: str, config_value: str = "",
                            env_getter=None) -> str:
    """Resolve a voice-provider API key (single owner for STT/TTS lookup). Order: explicit
    ``config_value`` -> profile secret scope / env -> ``.env`` via ``env_getter`` (or
    ``hermes_cli.config.get_env_value``) -> credential pool for ``provider_id``. Under an
    active multiplex turn the profile scope is authoritative for env/.env, and the pool is read
    only for a bound scope and only the active profile's own auth.json rows (never the
    global-root fallback another profile owns, #156913). Never raises. The env/.env tier is skipped
    entirely while ``env:<env_var>`` is suppressed for ``provider_id`` (#116155).

    Resolution order (fixes #68003 — keys added via ``hermes auth add <provider>`` were invisible to the
    voice tools, which only consulted env/.env):
    """
    key = str(config_value or "").strip()
    if key:
        return key
    env_suppressed = _env_source_suppressed(provider_id, env_var)
    if not env_suppressed and (key := _scoped_credential(env_var)):
        return key
    multiplexed = is_multiplex_active()
    if not env_suppressed and not multiplexed:
        key = str(env_getter(env_var) or "").strip() if env_getter else _dotenv_value(env_var)
    # An unscoped multiplexed read has no owning profile: no pool may answer it.
    if key or not provider_id or (multiplexed and current_secret_scope() is None):
        return key
    try:
        # health: allow PLC0415 -- credential_pool pulls in hermes_cli.config/auth; tool registration imports this module
        from agent.credential_pool import _load_auth_store, load_pool
        # config.yaml ``providers.<name>`` entries are pooled under ``custom:<name>``. Multiplexed:
        # the chosen row must be one of the ACTIVE profile's own auth.json rows, checked after
        # selection so a row removed mid-read cannot hand over the global-root fallback.
        for pool_key in (provider_id, f"custom:{provider_id}"):
            own_ids = _own_pool_row_ids(_load_auth_store(), pool_key) if multiplexed else None
            if own_ids is not None and not own_ids:
                continue
            pool = load_pool(pool_key)
            entry = pool.peek() if pool is not None and pool.has_credentials() else None
            if own_ids is not None and getattr(entry, "id", None) not in own_ids:
                continue
            key = str(getattr(entry, "runtime_api_key", "") or getattr(entry, "access_token", "")
                      or "").strip()
            if key:
                return key
        # The Add-provider screen stores the key under ``providers.<name>.key_env``
        # (``HERMES_PROVIDER_<NAME>_<HASH>_API_KEY``), never the canonical var (#166980).
        from agent.custom_entry_pool import (  # health: allow PLC0415 -- same lazy credential_pool load as above
            builtin_pool_address,
            named_custom_entry,
        )
        from utils import same_base_url_origin  # health: allow PLC0415 -- same lazy credential_pool load as above
        entry = (named_custom_entry(provider_id) or ("", {}))[1]
        entry_url = str(entry.get("base_url") or "").strip()
        builtin_url = builtin_pool_address(provider_id) or _AUDIO_PROVIDER_ORIGINS.get(provider_id.lower(), "")
        if entry_url and (not builtin_url or not same_base_url_origin(entry_url, builtin_url)):
            return ""
        if (
            (key_env := str(entry.get("key_env") or entry.get("api_key_env") or "").strip())
            and not _env_source_suppressed(provider_id, key_env)
            and not _env_source_suppressed(f"custom:{provider_id}", key_env)
        ):
            return resolve_provider_secret(key_env, "", env_getter=env_getter)
    except Exception as exc:
        logger.debug("Could not read %s credential pool for %s: %s", provider_id, env_var, exc)
    return ""


_AUDIO_PROVIDER_ORIGINS: dict[str, str] = {
    "deepinfra": "https://api.deepinfra.com",
    "elevenlabs": "https://api.elevenlabs.io",
    "gemini": "https://generativelanguage.googleapis.com",
    "groq": "https://api.groq.com",
    "mistral": "https://api.mistral.ai",
    "openai-api": "https://api.openai.com",
    "xai": "https://api.x.ai",
}


def resolve_openai_audio_api_key() -> str:
    """Prefer VOICE_TOOLS_OPENAI_KEY, else OPENAI_API_KEY (scope-aware, pool fallback for the
    latter). Must go through the secret scope: a raw ``os.environ`` read could bill another
    profile's account under multiplex.

    ``OPENAI_API_KEY`` additionally falls back to the profile's credential pool (``hermes auth add
    openai-api``) via ``resolve_provider_secret`` — same #68003 fix as the other voice providers.
    The dedicated voice-tools override remains env/scope-only.
    """
    return resolve_openai_audio_api_key_source()[0]


def resolve_openai_audio_api_key_source() -> tuple[str, str]:
    """``resolve_openai_audio_api_key`` plus the env var the key came from (``""`` when none), so a
    refusal can name the key the user has to replace."""
    for env_var, provider_id in (("VOICE_TOOLS_OPENAI_KEY", ""), ("OPENAI_API_KEY", "openai-api")):
        if key := resolve_provider_secret(env_var, provider_id):
            return key, env_var
    return "", ""


# Provider value the managed "Nous Subscription" picker rows write for every category;
# any other name = that vendor direct; no key = legacy autodetect.
NOUS_MANAGED_PROVIDER = "nous"
# Per-capability keys that also count as "this category has been configured".
_EXTRA_SELECTION_KEYS = {"web": ("search_backend", "extract_backend")}
_DEFAULT_NAME_KEYS = ("provider", "backend", "cloud_provider")
# Key(s) carrying each category's provider selection: one entry per `hermes tools` / Tool Gateway
# category read_selection() serves. A leftover ``browser.backend`` (the pre-v52 driver choice) is
# not the cloud provider — excluded.
_SELECTION_NAME_KEYS = {
    "browser": ("cloud_provider",), "web": ("backend",),
    **dict.fromkeys(("image_gen", "video_gen", "tts", "stt"), _DEFAULT_NAME_KEYS),
}


def selection_config_keys() -> frozenset[str]:
    """Dotted config keys read_selection()/selection_exists() honour, from their own tables.
    DEFAULT_CONFIG leaves them unseeded on purpose (a stored key is the user's explicit pick), so
    the config-key validator asks here instead of walking the defaults."""
    return frozenset(
        f"{section}.{key}"
        for section, name_keys in _SELECTION_NAME_KEYS.items()
        for key in ("use_gateway", *name_keys, *_EXTRA_SELECTION_KEYS.get(section, ())))


def selection_name_keys(section: str) -> tuple[str, ...]:
    """The key(s) holding ``section``'s provider pick, as read_selection() reads them; ``()`` for a
    section it does not serve."""
    return _SELECTION_NAME_KEYS.get(section, ())


def drop_overriding_gateway_flag(section_config: object) -> bool:
    """Clear the legacy ``use_gateway`` of a section a provider was just picked in: read_selection() and
    ``tts_tool._get_provider`` read a true flag as the managed Nous pick whatever the name key says, so
    a pick saved next to it never ran (#171208). True when a true flag was cleared.

    A plain config file loses the key. Remote Config merges upper levels under the profile, so a removed
    key would show an inherited true one again: there the profile stores an explicit false, which a later
    pick keeps."""
    if not isinstance(section_config, dict) or "use_gateway" not in section_config:
        return False
    overriding = is_truthy_value(section_config["use_gateway"])
    if supports_file_tooling():
        del section_config["use_gateway"]
    else:
        section_config["use_gateway"] = False
    return overriding


def show_running_selection(config: dict[str, Any]) -> dict[str, Any]:
    """*config* as a settings form shows it: a section whose true ``use_gateway`` decides reads as the
    managed ``nous`` pick that runs, without the flag, so any other engine chosen there is a change."""
    shown = dict(config)
    for section, name_keys in _SELECTION_NAME_KEYS.items():
        block = config.get(section)
        if isinstance(block, dict) and is_truthy_value(block.get("use_gateway")):
            shown[section] = {**{k: v for k, v in block.items() if k != "use_gateway"},
                              name_keys[0]: NOUS_MANAGED_PROVIDER}
    return shown


def drop_gateway_flag_for_set(config: dict, parts: list[str]) -> list[str]:
    """``hermes config set <section>.<name key> <vendor>`` is a provider pick: drop the section's true
    ``use_gateway`` (drop_overriding_gateway_flag), with the note the CLI prints for it."""
    section = config.get(parts[0]) if len(parts) == 2 else None
    if (isinstance(section, dict) and parts[1] in selection_name_keys(parts[0])
            and str(section.get(parts[1]) or "").strip() and drop_overriding_gateway_flag(section)):
        return [f"  (removed the legacy {parts[0]}.use_gateway, which overrides {parts[0]}.{parts[1]})"]
    return []


def _raw_section(section: str) -> dict[str, Any] | None:
    """The RAW (unmerged) config.yaml mapping for ``section``, or None."""
    try:
        from hermes_cli.config import read_raw_config_readonly
        cfg = read_raw_config_readonly() or {}
        raw = cfg.get(section) if isinstance(cfg, dict) else None
        return raw if isinstance(raw, dict) else None
    except Exception:
        return None


def read_selection(section: str) -> str | None:
    """THE single runtime read of the persisted `hermes tools` selection: ``"nous"`` (managed
    gateway row), a vendor name (direct, own credentials), or ``None`` (never configured ->
    legacy autodetect allowed). Reads the RAW config.yaml so key presence means "actually
    written", not "schema default"; a raw ``local`` is therefore a real user selection.
    Legacy shim: ``use_gateway: true`` was only ever written by the managed row, so it maps
    to ``"nous"`` regardless of the name key. Never raises."""
    raw = _raw_section(section)
    if raw is None:
        return None
    if is_truthy_value(raw.get("use_gateway")):
        return NOUS_MANAGED_PROVIDER
    for key in _SELECTION_NAME_KEYS.get(section, _DEFAULT_NAME_KEYS):
        text = str(raw.get(key)).strip().lower() if raw.get(key) is not None else ""
        if text:
            return text
    # use_gateway: false with no name key is not a usable selection shape;
    # per-capability web keys still count as configured via selection_exists().
    return None


def read_web_capability_selection(capability: Optional[str] = None) -> str | None:
    """Stored selection that decides ONE web capability (``"search"`` / ``"extract"``):
    ``web.<capability>_backend`` when set (``"nous"`` = managed gateway, a vendor name =
    that vendor direct), else the shared :func:`read_selection`. Lets search and extract
    each choose between the user's own key and the Nous Tool Gateway."""
    if capability:
        raw = _raw_section("web") or {}
        pin = str(raw.get(f"{capability}_backend") or "").strip().lower()
        if pin:
            return pin
    return read_selection("web")


def selection_exists(section: str) -> bool:
    """True when ANY selection signal was ever written for the section (wider than
    read_selection: per-capability web keys count too)."""
    if read_selection(section) is not None:
        return True
    extra = _EXTRA_SELECTION_KEYS.get(section, ())
    raw = _raw_section(section) if extra else None
    return raw is not None and any(str(raw.get(key) or "").strip() for key in extra)


def selection_error(section: str, selection_name: str, failure: str) -> str:
    """The uniform honest-error contract for a selected-but-broken provider."""
    return (f"{section} is configured to use {selection_name} (set via hermes "
            f"tools), but {failure}. Run 'hermes tools' to change it.")


def fal_key() -> str:
    """The active profile's FAL_KEY (scope/env, else ``.env`` for CLI paths that run before dotenv
    loads), stripped; ``""`` when unset. The key a direct FAL client is built with."""
    return _scoped_credential("FAL_KEY") or _dotenv_value("FAL_KEY")


def fal_key_is_configured() -> bool:
    """True when :func:`fal_key` is non-empty, so tool-side and CLI setup-time checks agree."""
    return bool(fal_key())
