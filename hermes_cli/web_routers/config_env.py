"""Config, env var and provider custom-endpoint dashboard routes.

Extracted from ``hermes_cli.web_server``; helpers/state that tests monkeypatch on
``web_server`` stay there and are late-bound (cycle-safe).
"""

import contextlib
import logging
import os
import re
import asyncio
import threading
import time
import urllib.parse
from fastapi import APIRouter
from hermes_cli.web_routers._common import (
    REDACTED_CREDENTIAL_WRITE_DETAIL, config_scoped_to_thread, config_write_allowed_or_409,
    env_write_allowed_or_409, http_failure, is_redacted_credential_preview,
    redacted_credential_preview, scoped_to_thread,
)
from hermes_cli.web_routers.save_gate import SAVE_GATE
from agent.secret_scope import refresh_installed_secret_scope
from hermes_constants import get_hermes_home
from hermes_cli.config_backend import CONFIG_MUTATION_LOCK, ConfigBackendUnavailable, ConfigLockedError, refusing_locked_omissions
from hermes_cli.config_version_stamp import settle_form_stt, shown_config
from hermes_cli.web_deps import late
from hermes_cli.web_server_config import (
    _denormalize_config_from_web, _normalize_config_for_web, _schema_with_dynamic_provider_options,
    _validated_main_model_selection,
)
from hermes_cli.web_server_dashboard import _invalidate_plugins_hub_cache
from hermes_cli.web_server_profiles import (
    _approval_mode_of, _broadcast_gateway_session_info, _is_other_profile, _parse_model_entries,
)
from fastapi import HTTPException, Request
from hermes_cli.config import DEFAULT_CONFIG, OPTIONAL_ENV_VARS, read_raw_config, require_readable_config_before_write, custom_endpoint_key_env, coerce_provider_id, find_provider_entry, get_compatible_custom_providers, _ENV_REF_RE, _deep_merge, _normalize_root_model_keys
from hermes_cli.config_store import locked_config_keys
from hermes_cli.config_providers import (
    _CAMEL_ALIASES, ENDPOINT_ADDRESS_FIELDS, _canonical_api_mode, _custom_provider_entry_to_provider_config,
)
from hermes_cli.web_models import ConfigUpdate, EnvVarUpdate, EnvVarDelete, EnvVarReveal, CustomEndpointUpdate
from typing import Any, Dict, List, Optional, Tuple
from utils.url_safety import is_cloud_metadata_host

_log = logging.getLogger("hermes_cli.web_server")
config_router = APIRouter()
router = APIRouter()

# Late-bound so a test's monkeypatch on the owning module wins at call time.
_channel_managed_env_keys = late("_channel_managed_env_keys", "hermes_cli.web_server_messaging")
_config_profile_scope = late("_config_profile_scope", "hermes_cli.web_server_profiles")
_profile_scope = late("_profile_scope", "hermes_cli.web_server_profiles")
_require_token = late("_require_token")
load_config = late("load_config", "hermes_cli.config")
load_env = late("load_env", "hermes_cli.config")
remove_env_value = late("remove_env_value", "hermes_cli.config")
save_config = late("save_config", "hermes_cli.config")
save_env_value = late("save_env_value", "hermes_cli.config")

# Simple rate limiter for the reveal endpoint
_reveal_timestamps: list[float] = []
_REVEAL_MAX_PER_WINDOW = 5
_REVEAL_WINDOW_SECONDS = 30

# Display order for tabs — unlisted categories sort alphabetically after these.
_CATEGORY_ORDER = [
    "general", "agent", "terminal", "display", "delegation",
    "memory", "compression", "security", "browser", "voice",
    "tts", "stt", "logging", "discord", "auxiliary",
]


@contextlib.contextmanager
def _env_write_errors(log_msg: str):
    """``ValueError`` -> 400 with its message (save/remove_env_value reject
    invalid names and denylisted keys — LD_PRELOAD, PATH, PYTHONPATH, …, the
    credential lifecycle rejects keys a managed install or administrator pins,
    and the SPA needs the reason, not an opaque 500); ``HTTPException`` (the
    profile scope's 404 for an unknown ``?profile=``) passes through; anything
    else is logged and becomes 500 "Internal server error"."""
    try:
        yield
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        _log.exception(log_msg)
        raise HTTPException(status_code=500, detail="Internal server error")


_CONFIG_CACHE_LOCK = threading.Lock()
_CONFIG_CACHE_TTL_S = 5.0
_CONFIG_CACHE_MAX = 16
# (hermes_home_str, profile_key, include_defaults) -> (fingerprint, monotonic_ts, body_bytes, etag)
_CONFIG_RESPONSE_CACHE: dict[tuple[str, str, bool], tuple[Any, float, bytes, str]] = {}
_CONFIG_ISSUES_CACHE: dict[tuple[str, str], tuple[Any, float, bytes, str]] = {}
_CUSTOM_ENDPOINTS_CACHE: dict[tuple[str, str], tuple[Any, float, bytes, str]] = {}
_EGRESS_STATUS_CACHE: dict[tuple[str, str], tuple[Any, float, bytes, str]] = {}
_DEFAULTS_ENCODED_CACHE: Optional[tuple[int, bytes, str]] = None


def _invalidate_config_read_caches() -> None:
    with _CONFIG_CACHE_LOCK:
        _CONFIG_RESPONSE_CACHE.clear()
        _CONFIG_ISSUES_CACHE.clear()
        _CUSTOM_ENDPOINTS_CACHE.clear()
        _EGRESS_STATUS_CACHE.clear()


def _config_fingerprint(home_str: str, *, include_env: bool = True) -> tuple[Any, ...]:
    if include_env:
        secret_fp: Any = hash(tuple(sorted(os.environ.items())))
        env_sig = _schema_path_sig(os.path.join(home_str, ".env"))
    else:
        secret_fp = None
        env_sig = None
    return (
        home_str,
        _schema_path_sig(os.path.join(home_str, "config.yaml")),
        env_sig,
        secret_fp,
        id(load_config._resolve() if hasattr(load_config, "_resolve") else load_config),
        id(read_raw_config),
        id(_normalize_config_for_web),
    )


@config_router.get("/api/config")
async def get_config(profile: Optional[str] = None, include_defaults: bool = True, request: Request = None):
    # Config and env reads can be slow disk work. Keep them off the event loop and out of the
    # process-wide profile lock, while SAVE_GATE gives readers a coherent view during writes.
    if request is not None:
        from hermes_constants import get_hermes_home
        from hermes_cli.web_routers.sessions import _conditional_response_from_encoded, _encode_conditional_list
        cache_key = (str(get_hermes_home()), (profile or "").strip(), bool(include_defaults))
        now = time.monotonic()
        with _CONFIG_CACHE_LOCK:
            cached = _CONFIG_RESPONSE_CACHE.get(cache_key)
        if cached is not None and (now - cached[1]) < _CONFIG_CACHE_TTL_S:
            cached_fp, _ts, body, etag = cached
            if _config_fingerprint(cached_fp[0], include_env=include_defaults) == cached_fp:
                return _conditional_response_from_encoded(request, body, etag)

    def _read():
        from hermes_constants import get_hermes_home
        with SAVE_GATE.read():
            # Re-read the installed scope's dotenv while the save gate is held. This keeps
            # ${VAR} expansion coherent with config.yaml without re-pulling secret sources.
            refresh_installed_secret_scope(get_hermes_home())
            config = shown_config(load_config()) if include_defaults else read_raw_config()
        scoped_home = str(get_hermes_home())
        payload = _normalize_config_for_web(config)
        return {k: v for k, v in payload.items() if not k.startswith("_")}, scoped_home

    payload, scoped_home = await config_scoped_to_thread(profile, _read)
    if request is None:
        return payload
    fp = _config_fingerprint(scoped_home, include_env=include_defaults)
    body, etag = _encode_conditional_list(payload)
    with _CONFIG_CACHE_LOCK:
        if len(_CONFIG_RESPONSE_CACHE) >= _CONFIG_CACHE_MAX:
            _CONFIG_RESPONSE_CACHE.clear()
        _CONFIG_RESPONSE_CACHE[cache_key] = (fp, time.monotonic(), body, etag)
    return _conditional_response_from_encoded(request, body, etag)


@config_router.get("/api/config/issues")
async def get_config_issues(profile: Optional[str] = None, request: Request = None):
    """The startup config.yaml warnings (``print_config_warnings``) for clients that never see stderr.

    The gateway and classic CLI print these at launch; Desktop and the dashboard read them here so a
    section Hermes ignores (a custom provider missing its URL, a bad timezone) is not silent there.
    """
    from hermes_cli.config import validate_config_structure
    from hermes_cli.config_read_errors import unreadable_config_issue

    if request is not None:
        from hermes_constants import get_hermes_home
        from hermes_cli.web_routers.sessions import _conditional_response_from_encoded, _encode_conditional_list
        cache_key = (str(get_hermes_home()), (profile or "").strip())
        now = time.monotonic()
        with _CONFIG_CACHE_LOCK:
            cached = _CONFIG_ISSUES_CACHE.get(cache_key)
        if cached is not None and (now - cached[1]) < _CONFIG_CACHE_TTL_S:
            cached_fp, _ts, body, etag = cached
            if _config_fingerprint(cached_fp[0], include_env=False) == cached_fp:
                return _conditional_response_from_encoded(request, body, etag)

    def _read():
        from hermes_constants import get_hermes_home
        scoped_home = str(get_hermes_home())
        fp = _config_fingerprint(scoped_home, include_env=False) if request is not None else None
        unreadable = unreadable_config_issue()
        issues = [unreadable] if unreadable else validate_config_structure()
        return {"issues": [{"severity": i.severity, "message": i.message, "hint": i.hint} for i in issues]}, fp

    try:
        payload, fp = await config_scoped_to_thread(profile, _read)
    except ConfigBackendUnavailable as exc:  # a SystemExit: `except Exception` below the route misses it
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if request is None:
        return payload
    body, etag = _encode_conditional_list(payload)
    with _CONFIG_CACHE_LOCK:
        if len(_CONFIG_ISSUES_CACHE) >= _CONFIG_CACHE_MAX:
            _CONFIG_ISSUES_CACHE.clear()
        _CONFIG_ISSUES_CACHE[cache_key] = (fp, time.monotonic(), body, etag)
    return _conditional_response_from_encoded(request, body, etag)


@config_router.get("/api/config/defaults")
async def get_defaults(request: Request = None):
    global _DEFAULTS_ENCODED_CACHE
    if request is None:
        return DEFAULT_CONFIG
    from hermes_cli.web_routers.sessions import _conditional_response_from_encoded, _encode_conditional_list
    cached = _DEFAULTS_ENCODED_CACHE
    cur_id = id(DEFAULT_CONFIG)
    if cached is None or cached[0] != cur_id:
        body, etag = _encode_conditional_list(DEFAULT_CONFIG)
        cached = (cur_id, body, etag)
        _DEFAULTS_ENCODED_CACHE = cached
    return _conditional_response_from_encoded(request, cached[1], cached[2])


_DEFAULT_SCHEMA_BUILDER = _schema_with_dynamic_provider_options
_SCHEMA_CACHE_TTL_S = 5.0
_SCHEMA_CACHE_MAX = 16
_SCHEMA_CACHE_LOCK = threading.Lock()
# (hermes_home_str, profile_str) -> (fingerprint, monotonic_ts, body_bytes, etag)
_SCHEMA_RESPONSE_CACHE: dict[tuple[str, str], tuple[Any, float, bytes, str]] = {}


def _schema_path_sig(path: str) -> Optional[tuple[int, int]]:
    try:
        st = os.stat(path)
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _schema_fingerprint(home_str: str) -> tuple[Any, ...]:
    from hermes_cli import managed_scope

    managed_dir = managed_scope.get_managed_dir()
    managed_path = str(managed_dir / "config.yaml") if managed_dir is not None else None
    return (
        home_str,
        _schema_path_sig(os.path.join(home_str, "config.yaml")),
        _schema_path_sig(os.path.join(home_str, "plugins")),
        _schema_path_sig(os.path.join(home_str, "memories")),
        managed_path,
        _schema_path_sig(managed_path) if managed_path is not None else None,
    )


def _build_and_encode_schema() -> tuple[bytes, str, str, tuple[Any, ...]]:
    from hermes_cli.web_routers.sessions import _encode_conditional_list
    home_str = str(get_hermes_home())
    fp = _schema_fingerprint(home_str)
    fields = _schema_with_dynamic_provider_options()
    payload = {"fields": fields, "category_order": _CATEGORY_ORDER,
               "locked_keys": locked_config_keys(get_hermes_home(), fields)}
    body, etag = _encode_conditional_list(payload)
    return body, etag, home_str, fp


@config_router.get("/api/config/schema")
async def get_schema(profile: Optional[str] = None, request: Request = None):
    # Discovery-driven provider options (voice command providers + memory
    # provider plugins) are merged per-request so providers added after server
    # start still show up, scoped to the requested profile's config. That merge
    # walks the schema and scans plugin dirs on disk, so it runs on a worker
    # thread: on the event loop it froze every other request — including
    # /api/ws — for as long as the scan took. asyncio.to_thread copies the
    # contextvar context, so the profile override stays scoped to the worker.
    if request is None or _schema_with_dynamic_provider_options is not _DEFAULT_SCHEMA_BUILDER:
        def _read():
            fields = _schema_with_dynamic_provider_options()
            return fields, locked_config_keys(get_hermes_home(), fields)

        fields, locked = await config_scoped_to_thread(profile, _read)
        payload = {"fields": fields, "category_order": _CATEGORY_ORDER, "locked_keys": locked}
        if request is None:
            return payload
        from hermes_cli.web_routers.sessions import _conditional_list_response
        return _conditional_list_response(request, payload)

    from hermes_cli.web_routers.sessions import _conditional_response_from_encoded
    cache_key = (str(get_hermes_home()), (profile or "").strip())
    now = time.monotonic()
    with _SCHEMA_CACHE_LOCK:
        cached = _SCHEMA_RESPONSE_CACHE.get(cache_key)
    if cached is not None and (now - cached[1]) < _SCHEMA_CACHE_TTL_S:
        cached_fp, _ts, body, etag = cached
        if _schema_fingerprint(cached_fp[0]) == cached_fp:
            return _conditional_response_from_encoded(request, body, etag)

    body, etag, _scoped_home, fp = await config_scoped_to_thread(profile, _build_and_encode_schema)
    with _SCHEMA_CACHE_LOCK:
        if len(_SCHEMA_RESPONSE_CACHE) >= _SCHEMA_CACHE_MAX:
            _SCHEMA_RESPONSE_CACHE.clear()
        _SCHEMA_RESPONSE_CACHE[cache_key] = (fp, time.monotonic(), body, etag)
    return _conditional_response_from_encoded(request, body, etag)


@config_router.get("/api/egress/status")
async def get_egress_status(profile: Optional[str] = None, request: Request = None):
    """Dashboard/Desktop-readable egress proxy status and remediation text."""
    from hermes_cli.proxy_cli import format_status_text
    if request is not None:
        from hermes_constants import get_hermes_home
        from hermes_cli.web_routers.sessions import _conditional_response_from_encoded, _encode_conditional_list
        cache_key = (str(get_hermes_home()), (profile or "").strip())
        now = time.monotonic()
        with _CONFIG_CACHE_LOCK:
            cached = _EGRESS_STATUS_CACHE.get(cache_key)
        if cached is not None and (now - cached[1]) < _CONFIG_CACHE_TTL_S:
            cached_fp, _ts, body, etag = cached
            if _config_fingerprint(cached_fp[0], include_env=True) == cached_fp:
                return _conditional_response_from_encoded(request, body, etag)

    def _read():
        from hermes_constants import get_hermes_home
        scoped_home = str(get_hermes_home())
        return {"text": format_status_text()}, scoped_home

    # Reads the profile's ``proxy:`` config block from disk; on the event loop
    # that read stalled every other dashboard request for its duration.
    payload, scoped_home = await config_scoped_to_thread(profile, _read)
    if request is None:
        return payload
    fp = _config_fingerprint(scoped_home, include_env=True)
    body, etag = _encode_conditional_list(payload)
    with _CONFIG_CACHE_LOCK:
        if len(_EGRESS_STATUS_CACHE) >= _CONFIG_CACHE_MAX:
            _EGRESS_STATUS_CACHE.clear()
        _EGRESS_STATUS_CACHE[cache_key] = (fp, time.monotonic(), body, etag)
    return _conditional_response_from_encoded(request, body, etag)


def _drop_carried_route_state(existing: dict, merged: dict) -> None:
    """The form never sends key_env/api_mode and re-sends base_url unchanged, so the merge keeps
    the old route's under a new ``model``/``auxiliary.<task>``/``delegation`` provider (#141832)."""
    from hermes_cli.config_route_guard import drop_carried_route_state
    drop_carried_route_state(existing.get("model"), merged.get("model"), merged)
    deleg = merged.get("delegation")
    # A keyless delegation.base_url on the parent's origin runs on the PARENT's key
    # (_resolve_delegation_credentials), so a drop there sends the main model's key to the new URL; only
    # a named provider resolves its own key.
    if not (isinstance(deleg, dict) and deleg.get("base_url")
            and str(deleg.get("provider") or "").strip().lower() in ("", "custom", "auto")):
        drop_carried_route_state(existing.get("delegation"), deleg, merged)
    old_aux, new_aux = existing.get("auxiliary"), merged.get("auxiliary")
    if isinstance(old_aux, dict) and isinstance(new_aux, dict):
        for task, block in new_aux.items():
            drop_carried_route_state(old_aux.get(task), block, merged)


def _drop_gateway_flag_under_new_pick(existing: dict, incoming: dict, merged: dict) -> None:
    """A stored ``<section>.use_gateway: true`` overrides the section's provider pick (#171208), so a
    pick drops it. A form that sends the flag back sends the record it read: only a provider other than
    the one stored (or shown for it: the default, an expanded ``${VAR}``) is a pick. Without the flag the
    body holds just what the user changed, and a flag sent as false is Desktop's pick of the engine
    already stored."""
    from tools.tool_backend_helpers import drop_overriding_gateway_flag, selection_name_keys
    from utils import is_truthy_value

    def _name(section, key) -> str:
        return str((section.get(key) if isinstance(section, dict) else None) or "").strip().lower()

    for section, sent in incoming.items():
        stored = existing.get(section)
        if not (isinstance(sent, dict) and isinstance(stored, dict) and is_truthy_value(stored.get("use_gateway"))):
            continue
        named = [key for key in selection_name_keys(section) if _name(sent, key)]
        if is_truthy_value(sent.get("use_gateway")):
            shown = load_config().get(section)
            picked = any(_name(sent, key) not in (_name(stored, key), _name(shown, key)) for key in named)
        else:
            picked = bool(named) or "use_gateway" in sent
        if picked:
            drop_overriding_gateway_flag(merged[section])


def _without_paths(config: dict, paths: list[list[str]]) -> dict:
    """*config* without each key path (``ConfigUpdate`` admits only ``UNSETTABLE_CONFIG_BLOCKS``
    entries), copying the dicts on the way so *config* keeps its own. Applied BEFORE the merge, so
    an entry the same save removes and re-creates is replaced, not merged over the old one. A
    YAML key matches its segment by its string form: an unquoted ``42:`` loads as an int, and the
    client (JSON) names it ``"42"``. A missing path is already unset. The caller saves through
    ``save_config`` → ``atomic_config_replace``, the full-state writer a deliberate removal takes."""
    result = dict(config)
    for path in paths:
        node = result
        for key in path[:-1]:
            child = node.get(key)
            if not isinstance(child, dict):
                break
            node[key] = node = dict(child)
        else:
            for raw in [raw for raw in node if str(raw) == path[-1]]:
                del node[raw]
    return result


@contextlib.contextmanager
def _require_removals(paths: list[list[str]]):
    """An explicit Delete must not be skipped like an ordinary locked edit in a bulk save."""
    # Keep literal dots and backslashes in names within one backend path segment.
    prefixes = [".".join(part.replace("\\", "\\\\").replace(".", "\\.") for part in path) for path in paths]
    try:
        with refusing_locked_omissions(*prefixes):
            yield
    except ConfigLockedError as exc:
        # As for managed saves, Desktop treats 403 as an auth rejection.
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.put("/api/config")
async def update_config(
    body: ConfigUpdate, profile: Optional[str] = None, preserve_language: bool = False
):
    def _run():
        approvals_mode_changed = False
        with _profile_scope(body.profile or profile):
            # save_config skips a managed config-file with only a stderr note; answering ok
            # would report a save (or a Delete) that never happened.
            config_write_allowed_or_409("save configuration")
            # The dashboard form is schema-driven; root keys absent from the
            # schema (``custom_providers``, ``agent.personalities``, ...) are not
            # in the PUT body, so deep-merge incoming over disk rather than
            # full-replace — the frontend can only overwrite what it sends.
            with CONFIG_MUTATION_LOCK:
                # Strict read: the merge below builds a new dict, so a swallowed read error here
                # would save the PUT body alone over the whole file.
                existing = require_readable_config_before_write()
                incoming = _denormalize_config_from_web(body.config)
                # One layout on both sides: the form's model block has ``api_base``/root ``base_url`` moved already.
                merged = _normalize_root_model_keys(_deep_merge(_without_paths(existing, body.unset), incoming))
                _drop_carried_route_state(_normalize_root_model_keys(existing), merged)
                _drop_gateway_flag_under_new_pick(existing, incoming, merged)
                if not preserve_language:  # a language save echoes the raw record it read
                    settle_form_stt(merged, incoming, existing)
                # Compare normalized approvals.mode across the in-memory
                # documents, not config blocks and not cache re-reads: the page
                # PUTs the defaulted GET record while disk holds sparse YAML (a
                # block compare is always-unequal), and a post-save reload can
                # serve the pre-save cache on an (mtime_ns, size) collision.
                # Only approvals.mode feeds session.info, so it is the trigger.
                approvals_mode_changed = _approval_mode_of(merged) != _approval_mode_of(existing)
                # Explicit English must survive default stripping: an absent
                # language lets the desktop follow the OS on its next launch.
                # Ordinary settings saves include merged defaults, not a choice.
                with _require_removals(body.unset) if body.unset else contextlib.nullcontext():
                    save_config(
                        merged, preserve_keys={("display", "language")} if preserve_language else None
                    )
        _invalidate_plugins_hub_cache()
        # REST saves bypass the config.set RPC (which re-emits itself), so
        # refresh live sessions' cached approval/YOLO indicators after a mode
        # change. Own-profile saves only: a profile-scoped save targets a
        # different HERMES_HOME than this process's gateway sessions.
        _invalidate_config_read_caches()
        if approvals_mode_changed and not _is_other_profile(body.profile or profile):
            _broadcast_gateway_session_info()
        return {"ok": True}

    with http_failure("PUT /api/config failed", 500, detail="Internal server error"):
        return await asyncio.to_thread(_run)


def _provider_card(d, description: str, url, *, is_password: bool, advanced: bool) -> dict:
    return {
        "provider": d.slug, "provider_label": d.label, "description": description, "url": url,
        "is_password": is_password, "advanced": advanced, "category": "provider",
    }


_AUTH_TYPE_ENV_VARS = {
    "aws_sdk": (
        ("AWS_REGION", lambda d, var: f"{d.label} ({var})"),
        ("AWS_PROFILE", lambda d, var: f"{d.label} ({var})"),
    ),
    "vertex": (("VERTEX_CREDENTIALS_PATH", lambda d, var: f"{d.label} — service account JSON path (or use ADC)"),),
}


def _catalog_provider_env_metadata() -> dict:
    """Map provider env vars -> desktop card metadata, derived from the catalog.

    Returns ``{env_var: {provider, provider_label, description, url, is_password,
    advanced}}`` for every API-key provider in the unified ``provider_catalog()``
    (the ``hermes model`` universe). When multiple providers intentionally share
    one env var, ``provider_profiles`` preserves every provider identity while
    the legacy singular fields keep describing the first provider. Hand
    ``OPTIONAL_ENV_VARS`` prose is layered on top in the endpoint; this only
    supplies membership + grouping + fallbacks.
    """
    try:
        from hermes_cli.provider_catalog import provider_catalog
    except Exception:
        return {}

    # Env vars declared with a NON-provider category (e.g. the shared
    # GITHUB_TOKEN, a Skills-Hub "tool" credential) must not be promoted into a
    # provider card even when a provider lists them as auth aliases.
    _non_provider_keys = {
        k for k, v in OPTIONAL_ENV_VARS.items()
        if (v or {}).get("category") and (v or {}).get("category") != "provider"
    }

    meta: dict = {}

    def _profile(entry: dict) -> dict:
        """Return the provider-specific part of a shared credential row."""
        return {
            "provider": entry["provider"],
            "provider_label": entry["provider_label"],
            "description": entry["description"],
            "url": entry["url"],
            "primary": bool(entry.get("provider_primary")),
        }

    def _add_provider_env(env_var: str, entry: dict) -> None:
        """Add one provider without discarding peers that share ``env_var``."""
        existing = meta.get(env_var)
        if existing is None:
            meta[env_var] = entry
            return
        if existing.get("provider") == entry.get("provider"):
            return
        profiles = existing.setdefault("provider_profiles", [_profile(existing)])
        if not any(profile.get("provider") == entry.get("provider") for profile in profiles):
            profiles.append(_profile(entry))

    for d in provider_catalog():
        if d.tab != "keys":
            continue
        # API-key vars: the first is the primary (password) field; aliases are
        # kept as additional password fields so users can clear them too.
        for index, env_var in enumerate(d.api_key_env_vars):
            if env_var in _non_provider_keys:
                continue  # don't hijack a shared tool/messaging credential
            entry = _provider_card(
                d, d.description, d.signup_url or None, is_password=True, advanced=False,
            )
            entry["provider_primary"] = index == 0
            _add_provider_env(
                env_var,
                entry,
            )
        # Base-URL override is an advanced, non-secret field for the same card.
        if d.base_url_env_var:
            meta.setdefault(
                d.base_url_env_var,
                _provider_card(d, f"{d.label} base URL override", None, is_password=False, advanced=True),
            )

        # Providers without api_key_env_vars would otherwise be invisible on
        # the Keys tab: AWS-SDK providers (Bedrock) authenticate via the AWS
        # credential chain, Vertex via OAuth2 (service-account JSON path or
        # ADC — a path, not a secret). Tag their env vars to the card.
        for var, describe in _AUTH_TYPE_ENV_VARS.get(d.auth_type, ()):
            existing = meta.get(var, {})
            meta[var] = _provider_card(
                d, existing.get("description") or describe(d, var), existing.get("url"),
                is_password=False, advanced=existing.get("advanced", True),
            )
    return meta


_ENV_RESPONSE_CACHE_LOCK = threading.Lock()
# key -> (expires_monotonic, env_fingerprint, etag, pre_encoded_bytes, raw_dict)
_ENV_RESPONSE_CACHE: dict[str, tuple[float, tuple, str, bytes, dict]] = {}
_ENV_RESPONSE_CACHE_TTL = 5.0
_ENV_RESPONSE_CACHE_MAX = 16


def _invalidate_env_cache(profile: Optional[str] = None) -> None:
    with _ENV_RESPONSE_CACHE_LOCK:
        if profile is None:
            _ENV_RESPONSE_CACHE.clear()
        else:
            _ENV_RESPONSE_CACHE.pop(profile, None)
            _ENV_RESPONSE_CACHE.pop("", None)


def _env_stat_fingerprint(profile: Optional[str]) -> Optional[tuple]:
    try:
        from hermes_constants import get_hermes_home
        from hermes_cli.web_server_profiles import _resolve_profile_dir
        home = _resolve_profile_dir(profile) if profile else get_hermes_home()
        env_p = home / ".env"
        cfg_p = home / "config.yaml"
        def _st(p):
            try:
                s = os.stat(p)
                return (s.st_mtime_ns, s.st_size)
            except OSError:
                return None
        return (str(home), _st(env_p), _st(cfg_p))
    except (OSError, RuntimeError, ValueError, TypeError):
        return None


@router.get("/api/env")
async def get_env_vars(profile: Optional[str] = None, request: Request = None):
    # load_env()/catalog discovery read from disk — keep the whole build off the event loop.
    import hashlib
    import json as _json
    from fastapi.responses import Response

    can_cache = _get_env_vars_sync is _DEFAULT_GET_ENV_VARS_SYNC and load_env is _DEFAULT_LOAD_ENV
    cache_key = profile or ""
    fp: Optional[tuple] = None
    if can_cache:
        fp = _env_stat_fingerprint(profile)
        if fp is not None:
            now = time.monotonic()
            with _ENV_RESPONSE_CACHE_LOCK:
                hit = _ENV_RESPONSE_CACHE.get(cache_key)
                if hit is not None and hit[0] > now and hit[1] == fp:
                    _, _, etag, body, raw_dict = hit
                    if request is None:
                        return raw_dict
                    if request.headers.get("if-none-match") == etag:
                        return Response(status_code=304, headers={"ETag": etag, "Cache-Control": "no-cache"})
                    return Response(content=body, media_type="application/json", headers={"ETag": etag, "Cache-Control": "no-cache"})

    raw_dict = await asyncio.to_thread(_get_env_vars_sync, profile)
    if request is None:
        return raw_dict
    body = _json.dumps(raw_dict, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    etag = f'"{hashlib.blake2b(body, digest_size=12).hexdigest()}"'
    if can_cache and fp is not None:
        with _ENV_RESPONSE_CACHE_LOCK:
            if len(_ENV_RESPONSE_CACHE) >= _ENV_RESPONSE_CACHE_MAX:
                _ENV_RESPONSE_CACHE.clear()
            _ENV_RESPONSE_CACHE[cache_key] = (time.monotonic() + _ENV_RESPONSE_CACHE_TTL, fp, etag, body, raw_dict)
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers={"ETag": etag, "Cache-Control": "no-cache"})
    return Response(content=body, media_type="application/json", headers={"ETag": etag, "Cache-Control": "no-cache"})


def _get_env_vars_sync(profile: Optional[str] = None):
    with _config_profile_scope(profile), SAVE_GATE.read():
        env_on_disk = load_env()
    channel_keys = _channel_managed_env_keys()
    catalog_meta = _catalog_provider_env_metadata()

    def _row(var_name: str, info: dict, *, custom: bool = False) -> dict:
        value = env_on_disk.get(var_name)
        cat_meta = catalog_meta.get(var_name) or {}
        # Hand OPTIONAL_ENV_VARS prose wins where present; the catalog fills any
        # gaps (description/url) and always supplies provider grouping hints.
        return {
            "is_set": bool(value),
            "redacted_value": redacted_credential_preview(value),
            "description": info.get("description") or cat_meta.get("description", ""),
            "url": info.get("url") if info.get("url") is not None else cat_meta.get("url"),
            "category": info.get("category") or cat_meta.get("category", ""),
            "is_password": info.get("password", cat_meta.get("is_password", False)),
            "tools": info.get("tools", []),
            "advanced": info.get("advanced", cat_meta.get("advanced", False)),
            # Messaging-platform credential owned by a Channels page card; the
            # Keys/Env page hides it rather than duplicate the richer UI.
            "channel_managed": var_name in channel_keys,
            # Provider grouping from the unified catalog, so the desktop groups
            # by the SAME provider identity the CLI `hermes model` picker uses.
            "provider": cat_meta.get("provider", ""),
            "provider_label": cat_meta.get("provider_label", ""),
            # One credential can intentionally serve multiple built-in routes.
            # Preserve those identities so Desktop can render distinct cards
            # that edit the same underlying env var.
            "provider_profiles": cat_meta.get("provider_profiles", []),
            # The provider's own index-0 credential flag. Desktop picks a card's
            # main "Paste key" field from this FIRST, so a shared alias that a
            # peer profile contributes (DASHSCOPE_API_KEY for the CN Coding /
            # Token Plan cards) can never re-point the card's primary field.
            "provider_primary": bool(cat_meta.get("provider_primary", False)),
            # True for a .env key in no catalog at all — an arbitrary/custom var
            # the user added directly, listed so the Keys page can manage it.
            "custom": custom,
        }

    result = {}
    for var_name, info in OPTIONAL_ENV_VARS.items():
        result[var_name] = _row(var_name, info)
    # Catalog provider env vars with no hand entry in OPTIONAL_ENV_VARS.
    for var_name in catalog_meta:
        if var_name not in result:
            result[var_name] = _row(var_name, {})
    # Custom keys from .env: always "set" (on disk), treated as secrets by
    # default (is_password=True -> redacted, reveal-gated) since an
    # unrecognised key could hold anything. Channel-managed credentials belong
    # to the Channels page. A key added via "add a custom key" round-trips here.
    for var_name in env_on_disk:
        if var_name in result or var_name in channel_keys:
            continue
        row = _row(var_name, {}, custom=True)
        row["category"] = "custom"
        row["is_password"] = True
        result[var_name] = row
    return result


@router.put("/api/env")
async def set_env_var(body: EnvVarUpdate, profile: Optional[str] = None):
    _invalidate_env_cache(profile)
    # Unified credential lifecycle: writes .env AND reconciles any config.yaml
    # mirror still holding the previous value of this var (model.api_key /
    # auxiliary.*.api_key / custom_providers[*]), so a rotation can't leave a
    # stale higher-precedence copy that keeps authenticating with the old key.
    # Display-only previews (sentinel or legacy mask) must never gain write authority.
    if is_redacted_credential_preview(body.value):
        raise HTTPException(status_code=400, detail=REDACTED_CREDENTIAL_WRITE_DETAIL)
    with _env_write_errors("PUT /api/env failed"):
        return await scoped_to_thread(body.profile or profile, lambda: _save_env_credential(body.key, body.value, body.provider_setup))


def _save_env_credential(key: str, value: str, provider_setup: bool = False) -> Any:
    """Save under the request's profile scope; a new provider API key also counts as a provider setup."""
    from hermes_cli.config import load_env
    from hermes_cli.credential_lifecycle import save_provider_env_credential
    from hermes_cli.observability.shared_metrics_setup import record_api_key_saved, web_setup_surface

    previous = load_env().get(key)
    with SAVE_GATE.save():  # .env, then the config.yaml copies of the old value
        result = save_provider_env_credential(key, value)
    record_api_key_saved(key, value, previous, web_setup_surface(), connecting=provider_setup)
    return result


# Live credential probes keyed by env var: (url, auth) where auth is "bearer"
# (Authorization header) or the name of the header the provider's own requests
# carry the key in. A cheap read-only call that 401s on a bad token — enough to
# catch a mistyped key before it's persisted.
# Providers absent here (or local endpoints) are not network-validated; the
# client treats those as "unknown".
_CREDENTIAL_PROBES: dict[str, tuple[str, str]] = {
    "OPENROUTER_API_KEY": ("https://openrouter.ai/api/v1/key", "bearer"),
    "OPENAI_API_KEY": ("https://api.openai.com/v1/models", "bearer"),
    "XAI_API_KEY": ("https://api.x.ai/v1/models", "bearer"),
    "GEMINI_API_KEY": ("https://generativelanguage.googleapis.com/v1beta/models", "x-goog-api-key"),
}


def _custom_endpoint_id(raw: str, fallback: str = "custom") -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", coerce_provider_id(raw)).strip("-_").lower()
    return slug or fallback


def _resolve_custom_endpoint_entry(providers: Any, endpoint_id: str) -> tuple[Any, Optional[dict[str, Any]]]:
    """Resolve a custom endpoint id using the stored key first, then its legacy slug.

    The list route hands Desktop the literal ``providers.<key>`` (a v11→v12
    migration keeps dots/colons from the display name: ``local-127.0.0.1:8283``;
    hand-written keys keep their case), so that spelling must round-trip
    unchanged. Slugging is only the compatibility path for callers that still
    send an unslugged display name.
    """
    stored_key, entry = find_provider_entry(providers, endpoint_id)
    if entry is not None:
        return stored_key, entry
    normalized_key = _custom_endpoint_id(endpoint_id)
    if normalized_key == endpoint_id:
        return None, None
    return find_provider_entry(providers, normalized_key)


def _models_from_custom_endpoint_entry(entry: dict[str, Any]) -> list[str]:
    models: list[str] = []
    raw_models = entry.get("models")
    if isinstance(raw_models, (dict, list)):
        models.extend(str(model).strip() for model in raw_models)

    default_model = str(entry.get("model") or entry.get("default_model") or "").strip()
    if default_model:
        models.insert(0, default_model)

    seen: set[str] = set()
    return [model for model in models if model and not (model in seen or seen.add(model))]


def _api_key_display(entry: dict[str, Any]) -> tuple[bool, Optional[str]]:
    """Return ``(has_api_key, preview)`` for a provider or model config block.

    Keys live in ``.env`` behind ``key_env``; only older entries still carry a
    plaintext ``api_key``. Checking both keeps the panel honest either way.

    See #69449.
    """
    plaintext = str(entry.get("api_key") or "").strip()
    if plaintext:
        return True, redacted_credential_preview(plaintext)
    key_env = str(entry.get("key_env") or "").strip()
    if key_env:
        return True, f"${{{key_env}}}"
    return False, None


def _raw_provider_api_key(endpoint_id: str) -> Any:
    """The on-disk (un-expanded) ``api_key`` of a providers entry, or ``None``."""
    _stored, entry = find_provider_entry(read_raw_config().get("providers"), endpoint_id)
    return entry.get("api_key") if isinstance(entry, dict) else None


def _config_api_key_is_env_ref(endpoint_id: str) -> bool:
    """True when this endpoint's on-disk ``api_key`` is a ``${VAR}`` template.

    ``load_config()`` expands env refs, so a hand-written ``api_key: ${MY_KEY}``
    is indistinguishable from a literal secret by the time it reaches us. Such
    an entry already keeps its secret out of config.yaml, so migrating it would
    only copy that secret into a second env var the user didn't ask for.
    """
    raw_key = _raw_provider_api_key(endpoint_id)
    return bool(isinstance(raw_key, str) and re.search(r"\$\{[^}]+\}", raw_key))


_DESKTOP_API_MODES = {"chat_completions", "codex_responses", "anthropic_messages"}


def _endpoint_api_mode(entry: dict[str, Any]) -> str:
    """The transport a providers entry pins (``api_mode``, or the v12 migration's ``transport``
    spelling), canonicalized; ``""`` = runtime auto-detect. Mirrors the read order of
    ``runtime_provider_custom._get_named_custom_provider``."""
    raw = str(entry.get("api_mode") or entry.get("transport") or "")
    mode = _canonical_api_mode(raw).lower()
    return mode if mode in _DESKTOP_API_MODES else ""


def _endpoint_row(
    endpoint_id: str, name: str, base_url: str, model: str, models: list[str], context_length,
    discover_models: bool, key_entry: dict[str, Any], is_current: bool, source: str,
) -> dict[str, Any]:
    has_api_key, api_key_preview = _api_key_display(key_entry)
    return {
        "id": endpoint_id, "name": name, "base_url": base_url, "model": model, "models": models,
        "api_mode": _endpoint_api_mode(key_entry),
        "context_length": context_length, "discover_models": discover_models,
        "has_api_key": has_api_key, "api_key_preview": api_key_preview,
        "is_current": is_current, "source": source,
    }


def _endpoint_runtime(provider: str, model: str, base_url: str) -> Any:
    """The runtime an endpoint row stands for, in the shape the context resolver reads."""
    from types import SimpleNamespace
    return SimpleNamespace(model=model, provider=provider, base_url=base_url)


def _endpoint_context_length(cfg: dict[str, Any], provider: str, model: str, base_url: str) -> Optional[int]:
    """The context ceiling the editor must show: the one the runtime resolves for this endpoint's
    model and route (``model.context_length`` when it describes this route, else the endpoint's
    per-model, then entry-level, override). Showing another level made the panel display a value
    the agent does not use, and hiding a pin made the next Save erase a limit the user never saw."""
    from agent.compaction.context_accounting import configured_context_length_for_runtime
    if not model or not base_url:
        return None
    return configured_context_length_for_runtime(_endpoint_runtime(provider, model, base_url), cfg)


def _model_names_provider(model_cfg: dict[str, Any], provider_key: str, entry: Optional[dict[str, Any]]) -> bool:
    """True when ``model.provider`` points at this ``providers`` entry.

    ``switch_model`` spells the active provider either as the stored key or as
    ``custom:<lowercased name>``; the list's ``is_current`` and delete's mirror
    detach must accept both, or a mixed-case key activates but never shows as
    active.
    """
    names = {coerce_provider_id(provider_key).lower()}
    if isinstance(entry, dict) and coerce_provider_id(entry.get("name")):
        names.add(coerce_provider_id(entry.get("name")).lower())
    current = str(model_cfg.get("provider") or "").strip().lower()
    return current.removeprefix("custom:") in names


def _custom_endpoint_response(cfg: dict[str, Any]) -> dict[str, Any]:
    model_cfg = cfg.get("model", {}) if isinstance(cfg.get("model"), dict) else {}
    current_provider = str(model_cfg.get("provider", "") or "")
    current_model = str(model_cfg.get("default", model_cfg.get("name", "")) or "")
    current_base_url = str(model_cfg.get("base_url", "") or "")

    endpoints: list[dict[str, Any]] = []
    providers = cfg.get("providers")
    if isinstance(providers, dict):
        for provider_id, raw_entry in providers.items():
            if not isinstance(raw_entry, dict):
                continue
            base_url = str(raw_entry.get("base_url") or raw_entry.get("url") or raw_entry.get("api") or "").strip()
            if not base_url:
                continue
            endpoint_id = str(provider_id)
            models = _models_from_custom_endpoint_entry(raw_entry)
            model = str(raw_entry.get("model") or raw_entry.get("default_model") or (models[0] if models else ""))
            endpoints.append(_endpoint_row(
                endpoint_id, str(raw_entry.get("name") or endpoint_id), base_url, model,
                models, _endpoint_context_length(cfg, endpoint_id, model, base_url),
                bool(raw_entry.get("discover_models", True)),
                raw_entry, _model_names_provider(model_cfg, endpoint_id, raw_entry), "providers",
            ))

    # Legacy ``custom_providers:`` list entries the migration left behind are
    # still routed at runtime (get_compatible_custom_providers), so they need a
    # row too, or the panel hides an endpoint the agent can pick. Entries from
    # ``providers:`` carry ``provider_key``; the legacy ones do not. A bare
    # ``provider: custom`` main slot is "current" for the legacy row whose
    # base_url it points at.
    is_bare_custom = current_provider.lower() == "custom" and bool(current_base_url)
    seen_ids = {e["id"] for e in endpoints}
    for entry in get_compatible_custom_providers(cfg):
        if entry.get("provider_key"):
            continue
        endpoint_id = _custom_endpoint_id(entry["name"])
        if endpoint_id in seen_ids:
            continue
        seen_ids.add(endpoint_id)
        models = _models_from_custom_endpoint_entry(entry)
        is_current = is_bare_custom and entry["base_url"].rstrip("/") == current_base_url.rstrip("/")
        model = str(entry.get("model") or (models[0] if models else ""))
        endpoints.append(_endpoint_row(
            endpoint_id, entry["name"], entry["base_url"], model, models,
            _endpoint_context_length(cfg, "custom", model, entry["base_url"]), bool(entry.get("discover_models", True)),
            entry, is_current, "custom_providers",
        ))

    if is_bare_custom and not any(e["id"] == "custom" or e["is_current"] for e in endpoints):
        endpoints.insert(0, _endpoint_row(
            "custom", "Custom", current_base_url, current_model, [current_model] if current_model else [],
            _endpoint_context_length(cfg, current_provider, current_model, current_base_url), True, model_cfg, True,
            "direct-config",
        ))

    return {
        "endpoints": endpoints,
        "current": {
            "provider": current_provider, "model": current_model, "base_url": current_base_url,
        },
    }


def _pop_legacy_custom_provider(cfg: dict[str, Any], provider_key: str) -> Optional[dict[str, Any]]:
    """Remove and return the legacy ``custom_providers:`` list entry whose name slugs to *provider_key*."""
    legacy = cfg.get("custom_providers")
    if not isinstance(legacy, list):
        return None
    for index, entry in enumerate(legacy):
        if isinstance(entry, dict) and _custom_endpoint_id(str(entry.get("name") or "")) == provider_key:
            return legacy.pop(index)
    return None


def _detach_main_model_from_provider(cfg: dict[str, Any], provider_key: str, entry: Optional[dict[str, Any]] = None) -> None:
    """Drop the main-slot mirror of a provider that no longer exists.

    ``activate_custom_endpoint`` copies the endpoint's ``base_url`` and
    ``api_key`` onto ``model``; that mirror outranks the environment at client
    construction, so deleting the endpoint without clearing it leaves the agent
    authenticating to the deleted host with the deleted key (and the key in
    config.yaml). Only touches ``model`` when it names the deleted provider —
    ``switch_model`` spells that either as the stored key or as
    ``custom:<lowercased name>``, so both spellings count.

    See #62269.
    """
    model_cfg = cfg.get("model")
    if not isinstance(model_cfg, dict) or not _model_names_provider(model_cfg, provider_key, entry):
        return
    for field in ("provider", "base_url", "api_key", "key_env"):
        model_cfg.pop(field, None)
    cfg["model"] = model_cfg


_SNAKE_ORIGIN_BOUND_FIELDS = ("api_key", "key_env", "api_key_env", "key_cmd", "extra_headers")
# The readers accept camelCase aliases (``apiKey``/``keyEnv``/``apiKeyEnv``) for the same credentials.
_ORIGIN_BOUND_FIELDS = (*_SNAKE_ORIGIN_BOUND_FIELDS,
                        *(camel for camel, snake in _CAMEL_ALIASES.items() if snake in _SNAKE_ORIGIN_BOUND_FIELDS))


def _pooled_keys_left_on(old_url: str, new_url: str, pool_keys: tuple[str, ...]) -> bool:
    """Bind the entry's manual pool rows that recorded no address to *old_url* (they were entered
    while the entry pointed there), then report whether any manual row stays bound to another
    origin than *new_url*. Those rows never serve the new address (``entry_scoped_pool``)."""
    from agent.credential_pool import _is_manual_source, load_pool
    from agent.custom_entry_pool import bind_unrecorded_rows, recorded_address
    from utils import same_base_url_origin

    left = False
    for key in dict.fromkeys(k for k in pool_keys if k):
        pool = load_pool(key)
        bind_unrecorded_rows(pool, old_url)
        left |= any(_is_manual_source(str(row.source or "")) and not same_base_url_origin(recorded_address(row, key), new_url)
                    for row in pool.entries())
    return left


def _drop_credentials_on_origin_move(entry: dict[str, Any], existing: dict[str, Any], new_url: str,
                                     submitted_key: Optional[str], pool_keys: tuple[str, ...] = ()) -> None:
    """Strip *entry*'s stored credentials when the edit changes the endpoint's origin.

    Raises 400 when credentials exist (config fields, or ``hermes auth add`` / dashboard pool
    rows for the entry) and the payload left the key untouched (``None``): reusing them would
    authenticate to a host they were never entered for. Pool rows stay bound to the old origin.
    """
    from utils import same_base_url_origin

    # Migrated, legacy and hand-written entries store the address under ``api``/``url``/``baseUrl`` too.
    old_url = next((url for url in (str(existing.get(field) or "").strip() for field in ENDPOINT_ADDRESS_FIELDS)
                    if url and not same_base_url_origin(url, new_url)), "")
    if not old_url:
        return
    stored = [field for field in _ORIGIN_BOUND_FIELDS if entry.get(field)]
    # Always run: it binds unrecorded rows to old_url, which config credentials must not short-circuit.
    pooled_left = _pooled_keys_left_on(old_url, new_url, pool_keys)
    if (stored or pooled_left) and submitted_key is None:
        raise HTTPException(
            status_code=400,
            detail=(f"The saved API key is for {old_url}, not {new_url}. "
                    "Enter the API key for the new address to save this change."),
        )
    for field in stored:
        if field != "key_env":  # _apply_endpoint_key clears or rewrites it, and its .env value
            entry.pop(field)


def _drop_stale_addresses(entry: dict[str, Any]) -> None:
    """``base_url`` is the address from now on; a stale ``api``/``url``/``baseUrl`` would outrank or shadow it."""
    for field in ENDPOINT_ADDRESS_FIELDS:
        if field != "base_url":
            entry.pop(field, None)


def _store_endpoint_key(entry: dict[str, Any], env_var: str, key: str, base_url: str, own_provider: Any) -> None:
    """Save the key to ``.env`` and point the row at it; refuse (400) a variable another endpoint
    reads, so a save never sends this endpoint's key to that host."""
    from hermes_cli.config_secret_refs import store_secret
    env_write_allowed_or_409(env_var, "set")
    try:
        store_secret(env_var, key, base_url, own_provider)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    entry["key_env"] = env_var
    entry.pop("api_key", None)


def _apply_endpoint_key(entry: dict[str, Any], body: CustomEndpointUpdate, endpoint_id: str, base_url: str,
                        stored_key: Any) -> None:
    from hermes_cli.config_secret_refs import dashboard_endpoint_key_env
    env_var = dashboard_endpoint_key_env(entry, endpoint_id)
    submitted_key = body.api_key.strip() if body.api_key is not None else None
    if submitted_key:
        # ``${KEY_ENV}`` is the GET display for key_env entries; the helper covers the
        # sentinel and legacy masks. Either one is display-only, current or stale.
        if _ENV_REF_RE.fullmatch(submitted_key) or is_redacted_credential_preview(submitted_key):
            raise HTTPException(status_code=400, detail=REDACTED_CREDENTIAL_WRITE_DETAIL)
        _store_endpoint_key(entry, env_var, submitted_key, base_url, stored_key)
    elif submitted_key is not None:
        # Blank field means "clear the key", not "leave it alone". Keep a variable another block
        # still reads: model.api_key (the main picker reuses this row's variable) or a legacy name.
        from hermes_cli.config import read_raw_config
        from hermes_cli.config_secret_refs import env_reference_owners
        raw = read_raw_config()
        own = raw["providers"].get(stored_key) if isinstance(raw.get("providers"), dict) else None
        if not any(block is not own for block in env_reference_owners(raw, env_var)):
            env_write_allowed_or_409(env_var, "remove")
            remove_env_value(env_var)
        entry.pop("key_env", None)
        entry.pop("api_key", None)
    elif str(entry.get("api_key") or "").strip() and not _config_api_key_is_env_ref(endpoint_id):
        # Migrate a plaintext key an earlier release wrote, on the next save,
        # without the user having to re-enter it.
        _store_endpoint_key(entry, env_var, entry["api_key"].strip(), base_url, stored_key)


def _apply_context_length(entry: dict[str, Any], model: str, body: CustomEndpointUpdate) -> None:
    """A PRESENT ``context_length`` that is null or <= 0 (the panel's "Auto") CLEARS the
    stored override at both levels; an omitted one is a partial update and leaves it,
    the same contract the Settings write-back documents in web_server_config.py."""
    if "context_length" not in body.model_fields_set:
        return
    levels = (entry, entry["models"][model])
    if body.context_length is not None and body.context_length > 0:
        for level in levels:
            level["context_length"] = int(body.context_length)
    else:
        for level in levels:
            level.pop("context_length", None)


def _apply_context_pin(cfg: dict[str, Any], endpoint_id: str, model: str, base_url: str,
                       body: CustomEndpointUpdate) -> None:
    """Carry an edited Context to ``model.context_length`` when that pin is what this endpoint's
    runtime reads: it outranks the endpoint's own override, so clearing only the endpoint left the
    agent on the old ceiling while the panel showed Auto, and setting one never took effect."""
    if "context_length" not in body.model_fields_set:
        return
    from agent.agent_init import config_context_length_for_runtime
    model_cfg = cfg.get("model")
    if not isinstance(model_cfg, dict):
        return
    if config_context_length_for_runtime(_endpoint_runtime(endpoint_id, model, base_url), cfg) is None:
        return
    if body.context_length is not None and body.context_length > 0:
        model_cfg["context_length"] = int(body.context_length)
    else:
        model_cfg.pop("context_length", None)


def _write_custom_endpoint(cfg: dict[str, Any], body: CustomEndpointUpdate) -> tuple[str, dict[str, Any]]:
    name = (body.name or "").strip()
    base_url = (body.base_url or "").strip().rstrip("/")
    model = (body.model or "").strip()

    if not name:
        raise HTTPException(status_code=400, detail="name required")
    if not base_url:
        raise HTTPException(status_code=400, detail="base_url required")
    try:
        parsed = urllib.parse.urlparse(base_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="base_url must include scheme and host") from exc
    if not parsed.scheme or not parsed.netloc:
        raise HTTPException(status_code=400, detail="base_url must include scheme and host")
    if not model:
        raise HTTPException(status_code=400, detail="model required")

    # Deliver the bearer token through a named provider entry. A bare ``provider: custom`` cannot carry a
    # credential for this host: OPENAI_API_KEY is deliberately gated to openai.com (#28660), so the token
    # was dropped and requests went out as "no-key-required".
    providers = cfg.get("providers")
    if not isinstance(providers, dict):
        providers = {}
    # An edit payload carries the stored key verbatim; slugging it first would
    # miss the entry and fork a slugged twin next to the original.
    stored_key, existing = _resolve_custom_endpoint_entry(providers, body.id or body.name)
    endpoint_id = coerce_provider_id(stored_key) if existing is not None else _custom_endpoint_id(body.id or body.name)
    if existing is None:
        # Settings saves the row the list rendered. A legacy custom_providers
        # entry is not in providers, so resolving only there forked a keyless
        # twin and left the list row (and its key_env) behind.
        from hermes_cli.config_providers import _custom_provider_entry_to_provider_config

        legacy = _pop_legacy_custom_provider(cfg, endpoint_id)
        converted = (
            _custom_provider_entry_to_provider_config(legacy, provider_key=endpoint_id)
            if legacy is not None else None
        )
        if isinstance(converted, dict):
            existing = converted
        elif legacy is not None:
            restored = cfg.get("custom_providers")
            if isinstance(restored, list):
                restored.append(legacy)
    if existing is None:
        existing = {}


    # Merge onto the existing entry rather than replacing it: a providers.<name>
    # block can carry hand-written keys the dashboard has no field for
    # (``key_env``/``api_key_env``, ``extra_headers`` — possibly with
    # credentials — ``request_overrides``); rebuilding from scratch silently
    # dropped them on an unrelated edit.
    entry: dict[str, Any] = dict(existing)
    _drop_stale_addresses(entry)
    entry.update({
        "name": name, "base_url": base_url, "model": model,
        "discover_models": bool(body.discover_models),
    })
    # A Responses-only or Anthropic-compatible host 404s on the runtime's
    # Chat Completions default, so the panel pins the transport the same way
    # ``hermes model`` does (``api_mode``; the runtime also reads the v12
    # ``transport`` spelling, so drop it rather than let the two disagree).
    # ``None`` = older UI payload: keep whatever is hand-written. See #93622.
    if body.api_mode is not None:
        entry.pop("transport", None)
        if body.api_mode:
            entry["api_mode"] = body.api_mode
        else:
            entry.pop("api_mode", None)
    # Same for the model map, so existing models keep their context lengths.
    # ``body.models`` is the catalogue the panel's Test button discovered;
    # without it only the hand-typed model survived Save. A payload with no
    # ``models`` (older UI) still ensures the named default is present.
    # See #69988.
    details = {d.id.strip(): d for d in (body.model_details or ()) if d.id.strip()}
    existing_models = entry.get("models")
    models_map: dict[str, Any] = dict(existing_models) if isinstance(existing_models, dict) else {}
    for candidate in (*(body.models or ()), *details, model):
        model_id = str(candidate).strip()
        if not model_id:
            continue
        current = models_map.get(model_id)
        row = dict(current) if isinstance(current, dict) else {}
        detail = details.get(model_id)
        if detail is not None:
            # Keep the alias metadata ``/v1/models`` advertised so the catalogue
            # still says what ``gpt-5.6-sol-high`` stands for after Save.
            row.update({k: v.strip() for k, v in (("canonical_model", detail.canonical_model),
                                                  ("reasoning_effort", detail.reasoning_effort)) if v and v.strip()})
        models_map[model_id] = row
    entry["models"] = models_map
    # A reasoning alias is not a model the inference route accepts literally:
    # persist the canonical model and pin its effort through the one runtime
    # chokepoint (``agent.reasoning_overrides`` → ``resolve_reasoning_config``).
    alias = details.get(model)
    canonical = (alias.canonical_model or "").strip() if alias is not None else ""
    if canonical and canonical != model:
        from hermes_constants import parse_reasoning_effort
        effort = (alias.reasoning_effort or "").strip().lower()
        if parse_reasoning_effort(effort) is not None:
            raw_agent_cfg = cfg.get("agent")
            agent_cfg: dict[str, Any] = raw_agent_cfg if isinstance(raw_agent_cfg, dict) else {}
            overrides = agent_cfg.get("reasoning_overrides")
            overrides = dict(overrides) if isinstance(overrides, dict) else {}
            overrides[canonical] = effort
            agent_cfg["reasoning_overrides"] = overrides
            cfg["agent"] = agent_cfg
        model = canonical
        entry["model"] = model
        models_map.setdefault(model, {})
    _apply_context_length(entry, model, body)

    # A stored credential (and hand-written headers, which may carry one) is
    # bound to the origin it was entered for: an edit that moves the endpoint
    # to another scheme/host/port must supply that host's key, or an explicit
    # blank for none, rather than ship the old secret to the new address.
    from agent.credential_pool import _pool_keys_for_custom_entry, _normalize_custom_pool_name
    pool_keys = _pool_keys_for_custom_entry(_normalize_custom_pool_name(str(existing.get("name") or name)),
                                            {"provider_key": endpoint_id})
    _drop_credentials_on_origin_move(entry, existing, base_url, body.api_key, tuple(pool_keys))

    # API keys never belong in config.yaml: write to .env and reference it via
    # ``key_env`` — the indirection built-in providers use and that
    # runtime_provider.py resolves at load time.
    # See #69449.
    _apply_endpoint_key(entry, body, endpoint_id, base_url, stored_key)

    if stored_key is not None and stored_key != endpoint_id:
        providers.pop(stored_key, None)
    providers[endpoint_id] = entry
    cfg["providers"] = providers

    if body.make_default:
        from hermes_cli.model_assignment import apply_main_model_assignment, drop_model_key
        result = _validated_main_model_selection(cfg, endpoint_id, model, base_url, saving_endpoint=True)
        cfg["model"] = apply_main_model_assignment(cfg.get("model", {}), result)
        if entry.get("key_env") and isinstance(cfg["model"], dict):
            cfg["model"]["key_env"] = entry["key_env"]
            drop_model_key(cfg["model"], "api_key")
    _apply_context_pin(cfg, endpoint_id, model, base_url, body)

    return endpoint_id, entry


# Sections a custom-endpoint default assignment writes together: the route and its provider entry.
_ROUTE_SECTIONS = ("model", "providers", "custom_providers")


@router.get("/api/providers/custom-endpoints")
def list_custom_endpoints(profile: Optional[str] = None, request: Request = None):
    """Return configured OpenAI-compatible custom endpoints for Desktop.

    Scoped to the requested profile's config.yaml: the desktop settings UI
    targets the active profile, so read/write must resolve that profile's home
    rather than the process-level HERMES_HOME (mirrors ``/api/config``).
    """
    with http_failure("GET /api/providers/custom-endpoints failed", 500, detail="Failed to list custom endpoints"):
        if request is not None:
            from hermes_constants import get_hermes_home
            from hermes_cli.web_routers.sessions import _conditional_response_from_encoded, _encode_conditional_list
            cache_key = (str(get_hermes_home()), (profile or "").strip())
            now = time.monotonic()
            with _CONFIG_CACHE_LOCK:
                cached = _CUSTOM_ENDPOINTS_CACHE.get(cache_key)
            if cached is not None and (now - cached[1]) < _CONFIG_CACHE_TTL_S:
                cached_fp, _ts, body, etag = cached
                if _config_fingerprint(cached_fp[0], include_env=True) == cached_fp:
                    return _conditional_response_from_encoded(request, body, etag)
        with _config_profile_scope(profile):
            from hermes_constants import get_hermes_home
            scoped_home = str(get_hermes_home())
            payload = _custom_endpoint_response(load_config())
        if request is None:
            return payload
        fp = _config_fingerprint(scoped_home, include_env=True)
        body, etag = _encode_conditional_list(payload)
        with _CONFIG_CACHE_LOCK:
            if len(_CUSTOM_ENDPOINTS_CACHE) >= _CONFIG_CACHE_MAX:
                _CUSTOM_ENDPOINTS_CACHE.clear()
            _CUSTOM_ENDPOINTS_CACHE[cache_key] = (fp, time.monotonic(), body, etag)
        return _conditional_response_from_encoded(request, body, etag)


@router.post("/api/providers/custom-endpoints")
def upsert_custom_endpoint(body: CustomEndpointUpdate, profile: Optional[str] = None):
    """Create or update a v12+ ``providers`` custom endpoint entry."""
    with http_failure("POST /api/providers/custom-endpoints failed", 500, detail="Failed to save custom endpoint"):
        # Sync-def endpoints run on worker threads: the load→mutate→save span
        # holds CONFIG_MUTATION_LOCK so a concurrent config autosave cannot
        # drop this write (or vice versa).
        with _config_profile_scope(profile), CONFIG_MUTATION_LOCK:
            config_write_allowed_or_409("save custom endpoint")
            cfg = load_config()
            providers = cfg.get("providers")
            created = _resolve_custom_endpoint_entry(
                providers if isinstance(providers, dict) else {}, body.id or body.name)[1] is None
            endpoint_id, _entry = _write_custom_endpoint(cfg, body)
            # make_default: the model route and the provider definition it names are one change,
            # so a lock on either refuses both (never a model.provider naming an omitted entry).
            with refusing_locked_omissions(*_ROUTE_SECTIONS) if body.make_default else contextlib.nullcontext():
                save_config(cfg)
            response = _custom_endpoint_response(cfg)
            from hermes_constants import get_hermes_home
            home = get_hermes_home()
        if created:  # editing an endpoint that exists sets nothing new up
            _record_custom_endpoint_setup(home)
        _invalidate_config_read_caches()
        response["ok"] = True
        response["id"] = endpoint_id
        return response


def _record_custom_endpoint_setup(home: Any) -> None:
    """Counted after the config lock is released (a cold metrics runtime must not stall writers)."""
    from hermes_cli.observability.shared_metrics_setup import record_provider_setup_done, web_setup_surface

    record_provider_setup_done(web_setup_surface(), "custom", hermes_home=home, background=True)


@router.post("/api/providers/custom-endpoints/{endpoint_id}/activate")
def activate_custom_endpoint(endpoint_id: str, profile: Optional[str] = None):
    """Set a configured custom endpoint as the default model provider."""
    from hermes_cli.model_assignment import apply_main_model_assignment, drop_model_key
    with http_failure(
        f"POST /api/providers/custom-endpoints/{endpoint_id}/activate failed", 500,
        detail="Failed to activate custom endpoint",
    ):
        with _config_profile_scope(profile), CONFIG_MUTATION_LOCK:  # RMW span
            config_write_allowed_or_409("activate custom endpoint")
            cfg = load_config()
            stored_key, entry = _resolve_custom_endpoint_entry(cfg.get("providers"), endpoint_id)
            if entry is None:
                # A legacy ``custom_providers:`` row: the main slot names providers by
                # key, so promote the entry to ``providers.<key>`` (the v12 shape the
                # migration would have written) before activating it.
                provider_key = _custom_endpoint_id(endpoint_id)
                legacy = _pop_legacy_custom_provider(cfg, provider_key)
                entry = _custom_provider_entry_to_provider_config(legacy, provider_key=provider_key) if legacy else None
                if entry is None:
                    raise HTTPException(status_code=404, detail="custom endpoint not found")
                providers = cfg.get("providers") if isinstance(cfg.get("providers"), dict) else {}
                providers[provider_key] = entry
                cfg["providers"] = providers
            else:
                provider_key = coerce_provider_id(stored_key)

            models = _models_from_custom_endpoint_entry(entry)
            model = str(entry.get("model") or entry.get("default_model") or (models[0] if models else "")).strip()
            base_url = str(entry.get("base_url") or entry.get("api") or "").strip()
            if not model or not base_url:
                raise HTTPException(status_code=400, detail="custom endpoint is incomplete")

            model_cfg = apply_main_model_assignment(
                cfg.get("model", {}), _validated_main_model_selection(cfg, provider_key, model, base_url))
            if entry.get("key_env"):
                model_cfg["key_env"] = entry["key_env"]
                drop_model_key(model_cfg, "api_key")
            elif entry.get("api_key"):
                # `cfg` is env-expanded, so a raw `${VAR}` api_key would land as
                # plaintext; copy the raw template when that's what's on disk.
                try:
                    _raw_key = str(_raw_provider_api_key(provider_key) or "").strip()
                except Exception:
                    _raw_key = ""
                if _raw_key.startswith("${") and _raw_key.endswith("}"):
                    model_cfg["api_key"] = _raw_key
                else:
                    model_cfg["api_key"] = entry["api_key"]
            cfg["model"] = model_cfg
            with refusing_locked_omissions(*_ROUTE_SECTIONS):
                save_config(cfg)
        _invalidate_config_read_caches()
        return {"ok": True, "provider": provider_key, "model": model}


@router.delete("/api/providers/custom-endpoints/{endpoint_id}")
def delete_custom_endpoint(endpoint_id: str, profile: Optional[str] = None):
    """Remove a configured custom endpoint from ``providers``."""
    with http_failure(
        f"DELETE /api/providers/custom-endpoints/{endpoint_id} failed", 500,
        detail="Failed to delete custom endpoint",
    ):
        with _config_profile_scope(profile), CONFIG_MUTATION_LOCK:  # RMW span
            config_write_allowed_or_409("delete custom endpoint")
            cfg = load_config()
            providers = cfg.get("providers")
            stored_key, entry = _resolve_custom_endpoint_entry(providers, endpoint_id)
            if entry is not None and isinstance(providers, dict):
                provider_key = coerce_provider_id(stored_key)
                providers.pop(stored_key, None)
                cfg["providers"] = providers
            else:
                # A legacy ``custom_providers:`` row is addressed by its slug.
                provider_key = _custom_endpoint_id(endpoint_id)
                if _pop_legacy_custom_provider(cfg, provider_key) is None:
                    raise HTTPException(status_code=404, detail="custom endpoint not found")
            _detach_main_model_from_provider(cfg, provider_key, entry)
            from hermes_cli.config_secret_refs import dashboard_endpoint_key_env, env_still_referenced
            env_var = (dashboard_endpoint_key_env(entry, provider_key) if entry is not None
                       else custom_endpoint_key_env(provider_key))
            if not env_still_referenced(cfg, env_var):  # another block may still read the key
                env_write_allowed_or_409(env_var, "remove")
                remove_env_value(env_var)
            save_config(cfg)
            response = _custom_endpoint_response(cfg)
        _invalidate_config_read_caches()
        response["ok"] = True
        return response


def _saved_custom_endpoint_entry(cfg: dict[str, Any], endpoint_id: str) -> tuple[Any, Optional[dict[str, Any]]]:
    """The ``(stored_key, entry)`` a Settings row id names: ``providers``, then a legacy
    ``custom_providers`` row, then the bare ``provider: custom`` main slot (the ``custom`` row)."""
    stored_key, entry = _resolve_custom_endpoint_entry(cfg.get("providers"), endpoint_id)
    if entry is not None:
        return stored_key, entry
    slug = _custom_endpoint_id(endpoint_id)
    for item in get_compatible_custom_providers(cfg):
        if not item.get("provider_key") and _custom_endpoint_id(item.get("name", "")) == slug:
            return None, item
    model_cfg = cfg.get("model")
    if (endpoint_id == "custom" and isinstance(model_cfg, dict)
            and str(model_cfg.get("provider") or "").strip().lower() == "custom"
            and any(str(model_cfg.get(f) or "").strip() for f in ENDPOINT_ADDRESS_FIELDS)):
        return None, model_cfg
    return None, None


def _resolve_saved_custom_endpoint_key(endpoint_id: str, base_url: str) -> tuple[str, str]:
    """``(key, source)`` for a Test on a saved endpoint whose key field is blank.

    The key is the one the runtime would send, picked by the runtime's own probe helpers (the pool
    owning the endpoint first), but only to the origin it was saved for: the boundary
    ``_drop_credentials_on_origin_move`` enforces on Save. ``source`` names why no key went out
    (``"moved"`` / ``"none"``) so a 401 is reported as what it is.
    """
    from hermes_cli import runtime_provider as rp
    from hermes_cli.runtime_provider_custom import _named_entry_probe_key, main_endpoint_key_for
    from utils import same_base_url_origin

    cfg = load_config()
    stored_key, entry = _saved_custom_endpoint_entry(cfg, endpoint_id)
    if not isinstance(entry, dict):
        return "", "none"
    saved_url = next((url for url in (str(entry.get(f) or "").strip() for f in ENDPOINT_ADDRESS_FIELDS) if url), "")
    if not saved_url:
        return "", "none"
    if entry is cfg.get("model"):
        key = main_endpoint_key_for(entry, saved_url)
    else:
        key = _named_entry_probe_key(rp, {**entry, "provider_key": stored_key or entry.get("provider_key")}, saved_url)
    if not key or _ENV_REF_RE.fullmatch(key):
        return "", "none"
    if not same_base_url_origin(saved_url, base_url):
        return "", "moved"
    return key, "saved"


# What a 401/403 means depends on which key (if any) the probe sent.
_KEY_REJECTED_MESSAGES = {
    "typed": "The endpoint rejected the API key.",
    "saved": "The endpoint rejected the API key saved for this endpoint.",
    "moved": ("The endpoint needs an API key. The key saved for this endpoint is for a different "
              "address, so it was not sent here: enter the key for this address."),
    "none": "The endpoint needs an API key and none was sent: enter one.",
}


@router.post("/api/providers/custom-endpoints/validate")
async def validate_custom_endpoint(body: CustomEndpointUpdate, profile: Optional[str] = None):
    """Probe a custom endpoint by calling its OpenAI-compatible /models URL.

    A blank key field on a saved endpoint (``api_key`` omitted, ``id`` set) probes with the key
    on file in *profile*; an explicit ``""`` probes keyless."""
    base_url = (body.base_url or "").strip().rstrip("/")
    if not base_url:
        return {"ok": False, "reachable": True, "message": "Enter an endpoint URL first.", "models": []}

    api_key = body.api_key.strip() if body.api_key is not None else ""
    key_source = "typed" if api_key else "none"
    endpoint_id = (body.id or "").strip()
    if body.api_key is None and endpoint_id:
        api_key, key_source = await config_scoped_to_thread(
            profile, lambda: _resolve_saved_custom_endpoint_key(endpoint_id, base_url)
        )

    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    resolved, resp = await _probe_openai_compatible_models(base_url, headers)
    if resp is None:
        return {"ok": False, "reachable": False, "message": f"Could not reach {base_url}/models.", "models": []}
    if resp.status_code in (401, 403):
        return {"ok": False, "reachable": True, "message": _KEY_REJECTED_MESSAGES[key_source], "models": []}
    if not resp.is_success:
        return {"ok": False, "reachable": True, "message": f"Endpoint returned HTTP {resp.status_code}.", "models": []}
    # ``models`` stays the bare id list older clients read; ``model_details`` keeps the
    # alias metadata (``canonical_model`` / ``reasoning_effort``) the id list flattens.
    entries = _parse_model_entries(resp)
    ids = [e["id"] for e in entries]
    if not ids:
        # A 200 that parses to zero models is the SPA-catch-all signature (#83128): a real
        # OpenAI-compatible /models answers JSON with a usable list. ``_parse_model_entries``
        # is lenient by design, so classify the empty result here instead of reporting
        # success. ok:false + reachable:true is a warning in the UI — Save stays possible
        # for endpoints that legitimately expose no model list.
        return {"ok": False, "reachable": True, "message": _no_models_probe_message(resp, resolved),
                "models": [], "model_details": [], "resolved_base_url": resolved}
    # /models answering proves nothing about the transport the runtime will POST to:
    # a Responses-only host lists models fine and 404s every /chat/completions (#93622).
    # Probe the route the saved mode (or the runtime's URL auto-detect) actually uses, on the
    # base that actually served /models (#65488) — that is the URL the runtime will persist.
    mode = _canonical_api_mode(body.api_mode or "").lower() or _auto_api_mode(resolved)
    probe_model = (body.model or "").strip() or (ids[0] if ids else "")
    try:
        async with _endpoint_probe_client(resolved, 8.0) as client:
            missing = await _probe_transport_route(client, resolved, mode, probe_model, headers)
    except Exception:
        missing = ""  # inconclusive (see _probe_transport_route): never block on a transport error

    result = {"ok": True, "reachable": True, "message": "", "models": ids, "model_details": entries,
              "transport_checked": mode, "resolved_base_url": resolved}
    if missing:
        result.update(ok=False, message=missing)
    return result

def _no_models_probe_message(resp: Any, base_url: str) -> str:
    """Why a 200 ``/models`` probe yielded no usable models (#83128).

    Distinguishes the three ways that happens — a non-JSON body (an SPA catch-all serves
    HTML for every route, so 200 proves nothing), a JSON body without a model list, and a
    genuinely empty list — mirroring the onboarding store's wording for the last case.
    """
    url = base_url + "/models"
    content_type = (resp.headers.get("content-type") or "").split(";")[0].strip()
    try:
        payload = resp.json()
    except ValueError:  # json.JSONDecodeError — a non-JSON body (HTML, plain text) is the case being named
        payload = None
    if not isinstance(payload, (dict, list)):
        kind = content_type or "a non-JSON body"
        return (f"Connected to {url}, but it returned {kind} instead of a JSON model list — "
                "the URL may be an SPA catch-all or a wrong base URL, not an OpenAI-compatible API.")
    data = payload.get("data") if isinstance(payload, dict) else payload
    if not isinstance(data, list):
        return f"Connected to {url}, but its response is not an OpenAI-compatible model list."
    return (f"Connected to {url}, but it advertised no models. "
            "Start a model on that endpoint and try again.")


def _probe_response_rank(resp: Any) -> int:
    """Rank ``/models`` probe candidates so a real catalog or auth rejection
    beats an SPA catch-all HTML page or 404 (ties keep the first candidate)."""
    if resp.is_success:
        if _parse_model_entries(resp):
            return 5
        try:
            payload = resp.json()
        except (ValueError, TypeError):
            payload = None
        if isinstance(payload, (dict, list)):
            return 4
        return 1
    if resp.status_code in (401, 403):
        return 3
    if resp.status_code == 404:
        return 0
    return 2


async def _probe_openai_compatible_models(base_url: str, headers: Optional[dict], *,
                                          connectivity: bool = False) -> tuple[str, Any]:
    """GET ``{base}/models``, then ``{base}/v1/models`` (or the ``/v1``-stripped variant) when the
    first does not return a usable model list. Returns ``(resolved_base_url, response)`` — the base
    that served the model list is what the caller must PERSIST: the runtime appends
    ``/chat/completions`` to the saved URL verbatim, so a bare host root that only "detected" via
    ``/v1/models`` would 404 every chat (#65488). ``response`` is None when no candidate could be
    reached at all. ``connectivity`` (onboarding, which then asks for a model name) takes any success
    over any error but a refused key at the URL as typed, and that URL over the alternate unless only
    the alternate lists models."""
    base = base_url.rstrip("/")
    alternate = base[:-3].rstrip("/") if base.lower().endswith("/v1") else base + "/v1"
    resolved, resp = base, None
    best_rank = -1
    async with _endpoint_probe_client(base, 8.0) as client:
        for candidate in (base, alternate):
            try:
                candidate_resp = await client.get(candidate + "/models", headers=headers)
            except Exception:
                continue
            # Keep the most informative response: a real JSON model list or 401/403 from /v1
            # must not be overwritten by a 200 HTML SPA catch-all on the alternate path.
            rank = _probe_response_rank(candidate_resp)
            if connectivity and candidate_resp.is_success:
                if candidate == base and rank >= 4:
                    return candidate, candidate_resp
                if best_rank != 3:  # a refused key at the URL as typed still wins
                    rank = max(rank, 4)
            if resp is None or rank > best_rank:
                resolved, resp, best_rank = candidate, candidate_resp, rank
            if best_rank == 5:
                break
    return resolved, resp


_TRANSPORT_ROUTES = {"chat_completions": "/chat/completions", "codex_responses": "/responses",
                     "anthropic_messages": "/messages"}
_TRANSPORT_LABELS = {"chat_completions": "Chat Completions", "codex_responses": "Responses API",
                     "anthropic_messages": "Anthropic Messages"}


def _auto_api_mode(base_url: str) -> str:
    """The transport the runtime falls back to for an endpoint without a pinned ``api_mode``
    (same resolver as ``runtime_provider_custom._custom_runtime``)."""
    from hermes_cli.runtime_provider import _detect_api_mode_for_url
    return _detect_api_mode_for_url(base_url) or "chat_completions"


async def _probe_transport_route(client, base_url: str, mode: str, model: str, headers: dict[str, str]) -> str:
    """POST a 1-token request to ``mode``'s route; return a failure message when the host does
    not serve it (404/405/501), ``""`` otherwise. Any other status — 200, 400 (bad body), 401,
    422, 429 — means the route exists, which is all the check needs to know; a network error or
    timeout (a local server still loading the model) is inconclusive and does not block."""
    route = _TRANSPORT_ROUTES.get(mode)
    if route is None:
        return ""
    if mode == "anthropic_messages":
        payload = {"model": model, "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]}
        token = headers.get("Authorization", "").removeprefix("Bearer ")
        headers = {**headers, "anthropic-version": "2023-06-01", **({"x-api-key": token} if token else {})}
    elif mode == "codex_responses":
        payload = {"model": model, "input": "hi", "max_output_tokens": 16}
    else:
        payload = {"model": model, "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]}
    try:
        resp = await client.post(base_url + route, json=payload, headers=headers)
    except Exception:
        return ""
    if resp.status_code not in (404, 405, 501):
        return ""
    return (f"{base_url}/models answered, but POST {route} returned HTTP {resp.status_code}: this host "
            f"does not serve the {_TRANSPORT_LABELS[mode]} API. Pick the API mode it does serve.")


async def _refuse_metadata_service(request) -> None:
    """httpx ``request`` hook: a user-entered endpoint never reaches a cloud metadata service. The
    address is checked on the open connection, before the request is sent, so a name that resolves
    there is refused too. Loopback, LAN and other link-local model servers stay reachable."""
    import httpx

    def refuse(host: str) -> None:
        if is_cloud_metadata_host(host):
            raise httpx.ConnectError(f"{host} is a cloud metadata service", request=request)

    async def on_event(name: str, info: dict) -> None:
        if name != "connection.connect_tcp.complete":
            return
        stream = info["return_value"]
        try:
            refuse((stream.get_extra_info("server_addr") or ("",))[0])
        except httpx.ConnectError:
            await stream.aclose()
            raise

    refuse(request.url.host)
    request.extensions["trace"] = on_event


def _endpoint_probe_client(url: str, timeout: float):
    """httpx client for a user-entered endpoint probe. Local endpoints (loopback, LAN, Tailscale)
    ignore ``HTTP(S)_PROXY``: httpx honours the env/system proxy but not its bypass list, so a
    system proxy (Clash on Windows, corporate) answered the ``127.0.0.1`` probe with its own error
    page and the GUI reported "advertised no models" while the CLI saw the model (#63472)."""
    import httpx
    from agent.model_metadata import is_local_endpoint
    return httpx.AsyncClient(timeout=httpx.Timeout(timeout), trust_env=not is_local_endpoint(url),
                             event_hooks={"request": [_refuse_metadata_service]})


@router.post("/api/providers/validate")
async def validate_provider_credential(body: EnvVarUpdate, request: Request):
    """Live-probe a provider credential before it's saved.

    Returns {ok, reachable, message}. ok=True means the provider accepted the
    key; ok=False + reachable=True means the key is bad (caller should block);
    reachable=False means the network probe couldn't run (caller may save with
    a warning rather than hard-blocking offline users).
    """
    _require_token(request)
    import httpx

    key = (body.key or "").strip()
    value = (body.value or "").strip()
    if not value:
        return {"ok": False, "reachable": True, "message": "Enter a value first."}

    # Local / custom endpoint: validate connectivity, not auth — any HTTP
    # response (even 401) proves the endpoint is up. Also surface the model ids
    # it advertises (OpenAI ``/v1/models`` shape) so the GUI can auto-pick a
    # default. The optional API key is sent so servers that require auth on
    # ``/v1/models`` still enumerate instead of returning an empty list.
    if key == "OPENAI_BASE_URL":
        api_key = (body.api_key or "").strip()
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        resolved, resp = await _probe_openai_compatible_models(value, headers, connectivity=True)
        url = resolved + "/models"
        if resp is None:
            return {"ok": False, "reachable": False, "message": f"Could not reach {url}."}
        entries = _parse_model_entries(resp)
        models = [e["id"] for e in entries]
        if not models and not resp.is_success:
            # A proxy/gateway error page parses as "no models"; name the status instead so the
            # GUI does not tell the user to "start a model" on a server that answered.
            return {"ok": False, "reachable": True, "message": f"{url} answered HTTP {resp.status_code}.", "models": []}
        return {"ok": True, "reachable": True, "message": "", "models": models, "model_details": entries,
                "resolved_base_url": resolved}

    probe = _CREDENTIAL_PROBES.get(key)
    if not probe:
        # No probe for this provider — can't validate, don't block.
        return {"ok": True, "reachable": False, "message": ""}

    url, auth = probe
    if key == "GEMINI_API_KEY":
        from agent.gemini_urls import normalize_gemini_base_url
        # Normalize guarantees the version segment; the key itself never decides the surface —
        # AQ. keys exist for both AI Studio and Vertex express mode (#115306).
        url = normalize_gemini_base_url(url.rsplit("/models", 1)[0]) + "/models"
    headers = {"Accept": "application/json"}
    if auth == "bearer":
        headers["Authorization"] = f"Bearer {value}"
    else:
        headers[auth] = value

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as client:
            resp = await client.get(url, headers=headers)
    except Exception:
        return {"ok": False, "reachable": False, "message": "Could not reach the provider to verify the key."}

    if resp.status_code in (401, 403):
        return {"ok": False, "reachable": True, "message": "That API key was rejected. Double-check it and try again."}
    if resp.status_code == 429 or resp.is_success:
        # 429 = key is valid but rate-limited; success = valid.
        return {"ok": True, "reachable": True, "message": ""}
    return {"ok": False, "reachable": True, "message": f"Provider returned HTTP {resp.status_code} for this key."}


@router.delete("/api/env")
async def remove_env_var(body: EnvVarDelete, profile: Optional[str] = None):
    _invalidate_env_cache(profile)
    # Unified credential lifecycle: clears the .env entry AND every mirror of
    # the credential — env-seeded credential_pool entries in auth.json (stale
    # ones kept providers alive in the model picker), the affected providers'
    # model-cache rows, and value-matched config.yaml api_key mirrors.
    # OAuth/device-code/manual pool entries for the same provider are preserved.
    with _env_write_errors("DELETE /api/env failed"):
        from hermes_cli.credential_lifecycle import remove_provider_env_credential

        def _remove():
            with SAVE_GATE.save():  # .env, then the config.yaml copies of the value
                # 404 below means "not in .env": a process-only credential must survive that answer.
                return remove_provider_env_credential(body.key, only_if_stored=True)

        result = await scoped_to_thread(body.profile or profile, _remove)
        if not result.get("found"):
            raise HTTPException(status_code=404, detail=f"{body.key} not found in .env")
        return result


@router.post("/api/env/reveal")
async def reveal_env_var(
    body: EnvVarReveal, request: Request, profile: Optional[str] = None
):
    """Return the real (unredacted) value of a single env var.

    Protected by the ephemeral session token (per server start, injected into
    the SPA), rate limiting (max 5 reveals per 30s window) and audit logging.
    """
    _require_token(request)

    now = time.time()
    cutoff = now - _REVEAL_WINDOW_SECONDS
    _reveal_timestamps[:] = [t for t in _reveal_timestamps if t > cutoff]
    if len(_reveal_timestamps) >= _REVEAL_MAX_PER_WINDOW:
        raise HTTPException(status_code=429, detail="Too many reveal requests. Try again shortly.")
    _reveal_timestamps.append(now)

    env_on_disk = await scoped_to_thread(body.profile or profile, load_env)
    value = env_on_disk.get(body.key)
    if value is None:
        raise HTTPException(status_code=404, detail=f"{body.key} not found in .env")

    _log.info("env/reveal: %s", body.key)
    return {"key": body.key, "value": value}


_DEFAULT_GET_ENV_VARS_SYNC = _get_env_vars_sync
_DEFAULT_LOAD_ENV = load_env
