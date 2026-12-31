"""Delegation routing routes: which ``delegation.backend`` runs subagents, and each plugin backend's
routes under ``delegation.backends.<name>``.

The settings shapes are the ones the official advanced-delegation plugin reads (``model_map``:
named model routes; ``profile_routes``: Hermes profiles subagents may run as). Writes replace one
backend's block wholesale through the same profile scope + config lock every config route uses, so
deleting a route really deletes it (``PUT /api/config`` deep-merges and cannot drop a key).
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import secrets
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, Optional

from fastapi import APIRouter, HTTPException

from hermes_cli.config_env_refs import _expand_env_vars
from hermes_cli.web_deps import late
from hermes_cli.web_models import DelegationBackendSelect, DelegationModelMapUpdate, DelegationProfileRoutesUpdate
from hermes_cli.web_routers._common import (
    _profile_scope, config_write_allowed_or_409, config_write_scope,
    is_redacted_credential_preview, redacted_credential_preview,
)

router = APIRouter()
_log = logging.getLogger(__name__)

load_config = late("load_config", "hermes_cli.config")
read_raw_config = late("read_raw_config", "hermes_cli.config")
save_config = late("save_config", "hermes_cli.config")

DEFAULT_BACKEND = "default"
MODEL_MAP = "model_map"
PROFILE_ROUTES = "profile_routes"
_OPTION_TEXT_KEYS = ("name", "description", "provider", "model", "base_url", "api_mode")
_FALLBACK_KEY_ID_FIELD = "_fallback_key_id"
_FALLBACK_KEY_ID_SECRET = secrets.token_bytes(32)
_MISSING = object()


def _bad_request(detail: str) -> HTTPException:
    return HTTPException(status_code=400, detail=detail)


def _mapping(parent: Any, key: str) -> dict:
    value = parent.get(key) if isinstance(parent, Mapping) else None
    return value if isinstance(value, dict) else {}


def _section(config: dict, key: str) -> dict:
    value = config.get(key)
    if not isinstance(value, dict):
        value = {}
        config[key] = value
    return value


def _registered_backends() -> list[dict[str, Any]]:
    """``default`` plus every plugin-registered backend of the active profile, with availability."""
    from agent.delegation_backends import list_backends
    from agent.delegation_registry import DEFAULT_BACKEND as builtin
    from hermes_cli.plugins import discover_plugins

    discover_plugins()  # idempotent; a plugin enabled after boot loads on the next scan
    # ``description`` is the provider's ``summary``: the one line a backend picker shows for it.
    return [{**asdict(b), "builtin": b.name == builtin} for b in list_backends()]


@dataclass(frozen=True)
class _StoredFallbackKey:
    raw_key: str
    preview: str
    token: str
    endpoint: tuple[str, str, bool]
    non_key_fields: dict[str, Any]
    raw_item: dict[str, Any]


def _fallback_key_token(route_name: str, index: int, raw_key: str) -> str:
    """Opaque, non-secret process-keyed row identity so edits/deletes/reorders keep each fallback's own key."""
    payload = f"{route_name}\0{index}\0{raw_key}".encode()
    return hmac.new(_FALLBACK_KEY_ID_SECRET, payload, hashlib.sha256).hexdigest()[:24]


def _raw_api_key(entry: Mapping[str, Any]) -> Optional[str]:
    value = entry.get("api_key")
    if isinstance(value, str):
        return value.strip() or None
    return str(value).strip() or None if value else None


def _is_valid_fallback_mapping(entry: Any) -> bool:
    """True when *entry* is a mapping with non-empty ``provider`` and ``model``."""
    return (
        isinstance(entry, dict)
        and bool(str(entry.get("provider") or "").strip())
        and bool(str(entry.get("model") or "").strip())
    )


def _redact_fallback_entry(entry: Any, route_name: str, index: int, raw_entry: Any = None) -> Any:
    if not isinstance(entry, dict):
        return entry
    row = dict(entry)
    row.pop(_FALLBACK_KEY_ID_FIELD, None)
    raw_key = (_raw_api_key(raw_entry) if isinstance(raw_entry, Mapping) else None) or _raw_api_key(row)
    if raw_key:
        row["api_key"] = redacted_credential_preview(raw_key)
        row[_FALLBACK_KEY_ID_FIELD] = _fallback_key_token(route_name, index, raw_key)
    elif isinstance(raw_entry, dict) and raw_entry != entry:
        # Different templates can resolve to the same endpoint. Keep their identity across model edits.
        row[_FALLBACK_KEY_ID_FIELD] = _fallback_key_token(route_name, index, repr(raw_entry))
    return row


def _redacted_options(options: Any, raw_options: Any = None) -> list[dict[str, Any]]:
    """Effective model routes, with route and fallback ``api_key`` previews derived from raw templates."""
    if not isinstance(options, list):
        return []
    raw_list = raw_options if isinstance(raw_options, list) else []
    out = []
    for idx, entry in enumerate(options):
        if not isinstance(entry, dict):
            continue
        raw_entry = raw_list[idx] if idx < len(raw_list) and isinstance(raw_list[idx], dict) else {}
        row = dict(entry)
        route_name = _text(row, "name")
        raw_key = _raw_api_key(raw_entry) or _raw_api_key(row)
        if raw_key:
            row["api_key"] = redacted_credential_preview(raw_key)
        fallbacks = row.get("fallback_providers")
        raw_fallbacks = raw_entry.get("fallback_providers")
        if isinstance(fallbacks, list):
            raw_fb_list = raw_fallbacks if isinstance(raw_fallbacks, list) else []
            row["fallback_providers"] = [
                _redact_fallback_entry(item, route_name, fb_idx, raw_fb_list[fb_idx] if fb_idx < len(raw_fb_list) else None)
                for fb_idx, item in enumerate(fallbacks)
            ]
        elif isinstance(fallbacks, dict):
            redacted = _redact_fallback_entry(
                fallbacks, route_name, 0, raw_fallbacks if isinstance(raw_fallbacks, dict) else None,
            )
            row["fallback_providers"] = [redacted] if _is_valid_fallback_mapping(fallbacks) else redacted
        out.append(row)
    return out


def _profile_names() -> list[str]:
    from hermes_cli.profiles import list_profile_names
    return list_profile_names()


def _read_raw_effective_delegation() -> dict:
    """User raw config overlaid with raw managed config (unexpanded) so key previews and template
    preservation see both layers without touching expanded secrets."""
    from hermes_cli.managed_scope import apply_managed_overlay
    return _mapping(apply_managed_overlay(read_raw_config(), expand=False), "delegation")


def _strip_managed_backend_keys(backend: str, block: dict[str, Any]) -> dict[str, Any]:
    """Drop keys pinned by the managed layer so saves never persist managed values to user config."""
    from hermes_cli.managed_scope import managed_config_keys
    managed_keys = managed_config_keys()
    if not managed_keys:
        return block
    prefix = f"delegation.backends.{backend}"
    if prefix in managed_keys or "delegation.backends" in managed_keys or "delegation" in managed_keys:
        return {}
    return {k: v for k, v in block.items() if f"{prefix}.{k}" not in managed_keys}


@router.get("/api/delegation/routing")
async def get_delegation_routing(profile: Optional[str] = None):
    """The profile's delegation backend (``configured``) and, when it cannot run here, why
    (``blocked_reason``, ``None`` when it runs: core fails closed, so subagents are refused until it is fixed), the registered
    backends, both route blocks and the profiles a profile route may name."""
    def _read():
        from agent.delegation_registry import backend_status, configured_backend
        with _profile_scope(profile):
            delegation = _mapping(load_config(), "delegation")
            raw_delegation = _read_raw_effective_delegation()
            backends = _registered_backends()
            configured = configured_backend(delegation)
            blocks = _mapping(delegation, "backends")
            raw_blocks = _mapping(raw_delegation, "backends")
            model_map = _mapping(blocks, MODEL_MAP)
            raw_model_map = _mapping(raw_blocks, MODEL_MAP)
            routes = _mapping(blocks, PROFILE_ROUTES)
            return {
                "configured": configured,
                "blocked_reason": backend_status(configured)[1] or None,
                "backends": backends,
                MODEL_MAP: {"options": _redacted_options(model_map.get("options"), raw_model_map.get("options")),
                            "default": model_map.get("default") or None},
                PROFILE_ROUTES: {"profiles": [p for p in routes.get("profiles") or [] if isinstance(p, dict)],
                                 "default": routes.get("default") or None},
                "profiles": _profile_names(),
            }

    return await asyncio.to_thread(_read)


@router.put("/api/delegation/backend")
async def select_delegation_backend(body: DelegationBackendSelect, profile: Optional[str] = None):
    """Persist ``delegation.backend`` through core's ``set_global_backend``: only ``default`` or a backend
    that can run for this profile (core fails closed on any other, refusing every subagent)."""
    name = (body.backend or "").strip().lower() or DEFAULT_BACKEND

    def _run():
        from agent.delegation_backends import set_global_backend
        from hermes_cli.plugins import discover_plugins
        with config_write_scope(body.profile or profile):
            discover_plugins()
            try:
                set_global_backend(name)
            except PermissionError as exc:  # core refuses a backend this profile cannot run
                raise HTTPException(status_code=409, detail=" ".join(str(exc).split())) from exc
            except ValueError as exc:
                raise _bad_request(str(exc)) from exc

    await asyncio.to_thread(_run)
    return {"ok": True, "backend": name}


def _text(entry: Mapping[str, Any], key: str) -> str:
    value = entry.get(key)
    return value.strip() if isinstance(value, str) else ""


def _check_default(default: Optional[str], names: list[str], what: str) -> Optional[str]:
    value = (default or "").strip()
    if value and value not in names:
        raise _bad_request(f"Default {what} {value!r} is not in the list.")
    return value or None


def _fallback_endpoint_key(entry: Mapping[str, Any]) -> tuple[str, str, bool]:
    """(provider, base_url, custom) compared the way the Desktop editor compares rows: `custom:<key>` names
    the same provider as `<key>`, and the endpoint is trimmed, without a trailing slash, in lower case."""
    provider = _expand_env_vars(_text(entry, "provider")).strip()
    if provider:
        from hermes_cli.providers import normalize_provider
        provider = normalize_provider(provider)
    custom = provider == "custom" or provider.startswith("custom:")
    provider = provider.removeprefix("custom:")
    base_url = _expand_env_vars(_text(entry, "base_url")).strip()
    return (provider, base_url.rstrip("/").lower(), custom)


def _same_fallback_endpoint(a: tuple[str, str, bool], b: tuple[str, str, bool]) -> bool:
    """Same endpoint and same provider, where a bare `custom` row also matches the named custom provider
    serving its endpoint."""
    if a[1] != b[1]:
        return False
    return a[0] == b[0] or bool(a[1] and a[2] and b[2] and "custom" in (a[0], b[0]))


def _fallback_list(fallbacks: Any) -> list[Any]:
    if isinstance(fallbacks, dict):
        return [fallbacks]
    return list(fallbacks) if isinstance(fallbacks, list) else []


def _stored_fallback_keys(
    raw_fallbacks: Any, effective_fallbacks: Any, route_name: str,
) -> list[_StoredFallbackKey]:
    raw_entries = _fallback_list(raw_fallbacks)
    eff_entries = _fallback_list(effective_fallbacks)
    entries = raw_entries or eff_entries
    out: list[_StoredFallbackKey] = []
    for idx, item in enumerate(entries):
        if not isinstance(item, dict):
            continue
        raw_item = raw_entries[idx] if idx < len(raw_entries) and isinstance(raw_entries[idx], dict) else item
        eff_item = (
            eff_entries[idx]
            if idx < len(eff_entries) and isinstance(eff_entries[idx], dict)
            else _expand_env_vars(raw_item)
        )
        raw_key = _raw_api_key(raw_item) or _raw_api_key(eff_item)
        if not raw_key:
            continue
        preview = redacted_credential_preview(raw_key)
        if not preview:
            continue
        out.append(_StoredFallbackKey(
            raw_key=raw_key,
            preview=preview,
            token=_fallback_key_token(route_name, idx, raw_key),
            endpoint=_fallback_endpoint_key(eff_item),
            non_key_fields={k: v for k, v in eff_item.items() if k not in ("api_key", _FALLBACK_KEY_ID_FIELD)},
            raw_item=raw_item,
        ))
    return out


def _fallback_matches_row(
    sk: _StoredFallbackKey, preview: str, endpoint: tuple[str, str, bool], non_key: dict[str, Any],
) -> bool:
    if not _same_fallback_endpoint(sk.endpoint, endpoint) or sk.preview != preview:
        return False
    # A row with neither provider nor endpoint can only be the same row sent back untouched.
    if not (endpoint[0] or endpoint[1]):
        return sk.non_key_fields == _expand_env_vars(non_key)
    return True


def _restore_fallback_env_refs(row: dict[str, Any], raw_item: Mapping[str, Any], eff_item: Mapping[str, Any]) -> None:
    from hermes_cli.config import _preserve_env_ref_templates

    for field, raw_val in raw_item.items():
        if field in row and field != "api_key":
            row[field] = _preserve_env_ref_templates(row[field], raw_val, eff_item.get(field))


def _restore_fallback_providers(
    label: str, submitted: list[Any], raw_fallbacks: Any, effective_fallbacks: Any = None,
    source_route_name: str = "",
) -> list[Any]:
    """Restore raw stored ``api_key`` values and unedited env-ref templates onto fallback rows within the same
    ``(provider, base_url)`` endpoint. Uses server-issued ``_fallback_key_id`` when present, strips it
    before persistence, and fails closed (400) when unmatched, forged, reused, or ambiguous."""
    stored_keys = _stored_fallback_keys(raw_fallbacks, effective_fallbacks, source_route_name)
    unkeyed_raw = {
        _fallback_key_token(source_route_name, index, repr(item)): item
        for index, item in enumerate(_fallback_list(raw_fallbacks))
        if isinstance(item, dict) and not _raw_api_key(item)
    }
    result: list[Any] = []
    pending: list[tuple[int, dict[str, Any], str, tuple[str, str, bool], dict[str, Any], bool, str]] = []

    for index, item in enumerate(submitted):
        if not isinstance(item, dict):
            result.append(item)
            continue
        row = dict(item)
        raw_token = row.pop(_FALLBACK_KEY_ID_FIELD, _MISSING)
        has_token = raw_token is not _MISSING
        token_str = raw_token if isinstance(raw_token, str) and raw_token.isascii() else ""
        submitted_key = row.get("api_key")
        if is_redacted_credential_preview(submitted_key):
            pending.append((
                index, row, str(submitted_key), _fallback_endpoint_key(row),
                {k: v for k, v in row.items() if k != "api_key"},
                has_token, token_str,
            ))
        elif isinstance(submitted_key, str) and submitted_key.strip():
            row["api_key"] = submitted_key.strip()
        else:
            row.pop("api_key", None)
            raw_fb = unkeyed_raw.pop(token_str, None)
            if (raw_fb is None and not has_token and isinstance(raw_fallbacks, dict)
                    and len(submitted) == 1 and len(unkeyed_raw) == 1):
                _, raw_fb = unkeyed_raw.popitem()
            if raw_fb is not None:
                _restore_fallback_env_refs(row, raw_fb, _expand_env_vars(raw_fb))
        result.append(row)

    if not pending:
        return result

    used: set[int] = set()
    resolved: set[int] = set()
    ambiguous: set[int] = set()

    # Pass 1: resolve rows carrying an explicit server-issued row identity token.
    for index, row, preview, endpoint, non_key, has_token, token_str in pending:
        if not has_token or not token_str:
            continue
        match = next(
            (si for si, sk in enumerate(stored_keys)
             if si not in used and hmac.compare_digest(sk.token, token_str)
             and _fallback_matches_row(sk, preview, endpoint, non_key)),
            None,
        )
        if match is not None:
            used.add(match)
            resolved.add(index)
            sk = stored_keys[match]
            row["api_key"] = sk.raw_key
            _restore_fallback_env_refs(row, sk.raw_item, sk.non_key_fields)

    # Pass 2: resolve tokenless rows only when a single distinct stored key exists for (endpoint, preview).
    for index, row, preview, endpoint, non_key, has_token, _token_str in pending:
        if has_token or index in resolved:
            continue
        all_cands = [
            si for si, sk in enumerate(stored_keys)
            if _fallback_matches_row(sk, preview, endpoint, non_key)
        ]
        distinct = {stored_keys[si].raw_key for si in all_cands}
        if len(distinct) > 1:
            ambiguous.add(index)
            continue
        match = next((si for si in all_cands if si not in used), None)
        if match is not None:
            used.add(match)
            resolved.add(index)
            sk = stored_keys[match]
            row["api_key"] = sk.raw_key
            _restore_fallback_env_refs(row, sk.raw_item, sk.non_key_fields)

    for index, _row, _preview, _endpoint, _non_key, _has_token, _token_str in pending:
        if index in resolved:
            continue
        if index in ambiguous:
            raise _bad_request(
                f"{label}: fallback {index + 1} matches multiple stored API keys ambiguously; "
                "reload the route before editing its fallbacks."
            )
        raise _bad_request(
            f"{label}: fallback {index + 1} no longer matches a saved key. Reload the route and try again."
        )
    return result


def _preserve_route_fields(
    row: dict[str, Any], entry: Mapping[str, Any], source_raw: Mapping[str, Any], source_eff: Mapping[str, Any],
    route_keys: set[str],
) -> None:
    """Keep untouched undeclared keys and restore unedited raw ``${VAR}`` templates from *source_raw*."""
    from hermes_cli.config import _preserve_env_ref_templates

    for field, value in source_raw.items():
        if field == "api_key":
            continue
        if field in row:
            if field != "fallback_providers":
                row[field] = _preserve_env_ref_templates(row[field], value, source_eff.get(field))
        elif (field not in route_keys and field in entry
              and (entry[field] == value or entry[field] == source_eff.get(field))):
            row[field] = value


def _clean_fallback_providers(
    label: str, submitted: Any, source_raw: Mapping[str, Any], source_eff: Mapping[str, Any],
) -> Any:
    """Restore keys/templates on submitted fallbacks and preserve an untouched stored single-mapping shape."""
    source_raw_fb = source_raw.get("fallback_providers")
    if isinstance(submitted, dict):
        if not submitted:
            return {} if source_raw_fb == {} else _MISSING
        items: list[Any] = [submitted]
    elif isinstance(submitted, list):
        items = submitted
    else:
        return _MISSING
    restored = _restore_fallback_providers(
        label, items, source_raw_fb, source_eff.get("fallback_providers"),
        _text(source_eff, "name") or _text(source_raw, "name"),
    )
    if isinstance(source_raw_fb, dict) and len(restored) == 1 and restored[0] == source_raw_fb:
        return restored[0]
    return restored


def _route_target(entry: dict, row: dict[str, Any], label: str) -> dict[str, str]:
    """The ``model_alias`` a route follows, if any; else *row* must name its own model and provider or endpoint."""
    from agent.subagents.route_alias import ALIAS_OWNED_KEYS

    alias = _text(entry, "model_alias")
    if alias:
        if any(entry.get(key) for key in ALIAS_OWNED_KEYS):
            raise _bad_request(f"{label} follows the model alias {alias!r}, so it takes no model, provider, "
                               "endpoint or key of its own.")
        return {"model_alias": alias}
    if not row.get("model"):
        raise _bad_request(f"{label} needs a model.")
    if not (row.get("provider") or row.get("base_url")):
        raise _bad_request(f"{label} needs a provider.")
    return {}


def _clean_model_option(index: int, entry: dict, stored: dict[str, tuple[dict, dict]],
                        declared: tuple[str, ...] = ()) -> dict[str, Any]:
    from agent.delegation_provider import ROUTE_KEYS
    from agent.fast_mode import STATIC_TIERS, parse_exact_service_tier
    from hermes_constants import VALID_REASONING_EFFORTS, parse_reasoning_effort

    row: dict[str, Any] = {key: _text(entry, key) for key in _OPTION_TEXT_KEYS if _text(entry, key)}
    label = f"Route {index + 1}"
    if not row.get("name"):
        raise _bad_request(f"{label} needs a name.")
    label = f"Route {row['name']!r}"
    if not row.get("description"):
        raise _bad_request(f"{label} needs a description: it is what the agent reads to choose it.")
    row.update(_route_target(entry, row, label))
    effort = _text(entry, "reasoning_effort")
    if effort:
        if parse_reasoning_effort(_expand_env_vars(effort).strip()) is None:
            raise _bad_request(f"{label}: unknown reasoning effort {effort!r}. "
                               f"Use none or one of: {', '.join(VALID_REASONING_EFFORTS)}.")
        row["reasoning_effort"] = effort
    tier = _text(entry, "service_tier")
    if tier:
        try:
            parsed = parse_exact_service_tier(_expand_env_vars(tier).strip())
        except ValueError:
            parsed = None
        if parsed is None or (parsed and parsed not in STATIC_TIERS):
            raise _bad_request(f"{label}: unknown service tier {tier!r}. Use normal, fast or ultrafast.")
        row["service_tier"] = tier
    # Route fields the editor never touches (request_overrides, label, profile) round-trip as stored.
    validated = {*_OPTION_TEXT_KEYS, "api_key", "model_alias", "reasoning_effort", "service_tier", "fallback_providers"}
    for field in sorted(ROUTE_KEYS - validated):
        if entry.get(field) not in (None, "", [], {}):
            row[field] = entry[field]
    # The backend's own keys (DelegationProvider.route_keys, e.g. a ``daybreak`` opt-in) are kept as sent; the
    # backend validates them. Presence decides, not the value: null is a value, absent = the editor turned it off.
    for field in declared:
        if field not in row and field not in ROUTE_KEYS and field in entry:
            row[field] = entry[field]
    # A route the renderer came from (a rename names it in original_name; once that save landed, it is stored
    # under its new name).
    effective_name = _expand_env_vars(row["name"]).strip()
    source_raw, source_eff = stored.get(_text(entry, "original_name")) or stored.get(effective_name) or ({}, {})
    _preserve_route_fields(row, entry, source_raw, source_eff, set(ROUTE_KEYS))
    cleaned_fb = _clean_fallback_providers(label, entry.get("fallback_providers"), source_raw, source_eff)
    if cleaned_fb is not _MISSING:
        row["fallback_providers"] = cleaned_fb
    key = entry.get("api_key")
    if is_redacted_credential_preview(key):
        # The renderer only ever saw a preview: keep the stored key of the route it came from.
        key = source_raw.get("api_key") if "api_key" in source_raw else source_eff.get("api_key")
    if isinstance(key, str) and key.strip():
        row["api_key"] = key.strip()
    return row


def _write_backend_block(
    profile: Optional[str], backend: str, build: Callable[[dict, dict], dict],
) -> tuple[dict, dict]:
    with config_write_scope(profile):
        config_write_allowed_or_409(f"save delegation.backends.{backend}")
        config = load_config()
        raw_blocks = _mapping(_read_raw_effective_delegation(), "backends")
        blocks = _section(_section(config, "delegation"), "backends")
        current_eff = _mapping(blocks, backend)
        current_raw = _mapping(raw_blocks, backend)
        block = build(current_eff, current_raw)
        user_block = _strip_managed_backend_keys(backend, block)
        if user_block:
            blocks[backend] = user_block
        else:
            blocks.pop(backend, None)
            if not blocks:
                _mapping(config, "delegation").pop("backends", None)
        save_config(config)
        eff_after = _mapping(_mapping(_mapping(load_config(), "delegation"), "backends"), backend)
        raw_after = _mapping(_mapping(_read_raw_effective_delegation(), "backends"), backend)
        return eff_after, raw_after


@router.put("/api/delegation/backends/model_map")
async def save_model_routes(body: DelegationModelMapUpdate, profile: Optional[str] = None):
    """Replace ``delegation.backends.model_map`` (``options`` + ``default``) after validating every route."""
    def _build(current_eff: dict, current_raw: dict) -> dict:
        from hermes_cli.config import _preserve_env_ref_templates

        raw_opts = current_raw.get("options")
        eff_opts = current_eff.get("options")
        eff_list: list[Any] = eff_opts if isinstance(eff_opts, list) else []
        raw_list: list[Any] = raw_opts if isinstance(raw_opts, list) else []
        stored: dict[str, tuple[dict, dict]] = {}
        for idx, eff_opt in enumerate(eff_list):
            if not isinstance(eff_opt, dict):
                continue
            raw_opt = raw_list[idx] if idx < len(raw_list) and isinstance(raw_list[idx], dict) else eff_opt
            stored[_text(eff_opt, "name")] = (raw_opt, eff_opt)
        declared = next((tuple(b.get("route_keys") or ()) for b in _registered_backends() if b["name"] == MODEL_MAP), ())
        options = [_clean_model_option(i, dict(o), stored, declared) for i, o in enumerate(body.options)]
        names = [_expand_env_vars(o["name"]).strip() for o in options]
        duplicate = next((n for n in names if names.count(n) > 1), None)
        if duplicate:
            raise _bad_request(f"Two routes are named {duplicate!r}; route names must be unique.")
        block: dict[str, Any] = {"options": options}
        default = _check_default(_expand_env_vars(body.default or ""), names, "route")
        if default:
            raw_default = (body.default or "").strip()
            block["default"] = _preserve_env_ref_templates(
                raw_default, current_raw.get("default"), current_eff.get("default"),
            )
        return block

    eff_block, raw_block = await asyncio.to_thread(_write_backend_block, body.profile or profile, MODEL_MAP, _build)
    return {"ok": True, MODEL_MAP: {"options": _redacted_options(eff_block.get("options"), raw_block.get("options")),
                                    "default": eff_block.get("default") or None}}


@router.put("/api/delegation/backends/profile_routes")
async def save_profile_routes(body: DelegationProfileRoutesUpdate, profile: Optional[str] = None):
    """Replace ``delegation.backends.profile_routes`` (``profiles`` + ``default``); every name must be an
    existing profile."""
    def _build(_current_eff: dict, _current_raw: dict) -> dict:
        known = set(_profile_names())
        profiles: list[dict[str, str]] = []
        names: list[str] = []
        for entry in body.profiles:
            name = _text(entry, "name")
            if not name:
                raise _bad_request("A profile route needs a profile name.")
            if name not in known:
                raise _bad_request(f"Profile {name!r} does not exist.")
            if name in names:
                raise _bad_request(f"Profile {name!r} is listed twice.")
            names.append(name)
            description = _text(entry, "description")
            profiles.append({"name": name, **({"description": description} if description else {})})
        block: dict[str, Any] = {"profiles": profiles}
        default = _check_default(body.default, names, "profile")
        if default:
            block["default"] = default
        return block

    eff_block, _raw_block = await asyncio.to_thread(_write_backend_block, body.profile or profile, PROFILE_ROUTES, _build)
    return {"ok": True, PROFILE_ROUTES: {
        "profiles": [p for p in eff_block.get("profiles") or [] if isinstance(p, dict)],
        "default": eff_block.get("default") or None,
    }}
