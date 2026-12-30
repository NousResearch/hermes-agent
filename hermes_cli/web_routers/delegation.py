"""Delegation routing routes: which ``delegation.backend`` runs subagents, and each plugin backend's
routes under ``delegation.backends.<name>``.

The settings shapes are the ones the official advanced-delegation plugin reads (``model_map``:
named model routes; ``profile_routes``: Hermes profiles subagents may run as). Writes replace one
backend's block wholesale through the same profile scope + config lock every config route uses, so
deleting a route really deletes it (``PUT /api/config`` deep-merges and cannot drop a key).
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, Optional

from fastapi import APIRouter, HTTPException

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
    endpoint: tuple[str, str, bool]
    model: str
    non_key_fields: dict[str, Any]


def _raw_api_key(entry: Mapping[str, Any]) -> Optional[str]:
    value = entry.get("api_key")
    if isinstance(value, str):
        return value.strip() or None
    return str(value).strip() or None if value else None


def _redact_fallback_entry(entry: Any) -> Any:
    if not isinstance(entry, dict):
        return entry
    row = dict(entry)
    raw_key = _raw_api_key(row)
    if raw_key:
        row["api_key"] = redacted_credential_preview(raw_key)
    return row


def _redacted_options(options: Any) -> list[dict[str, Any]]:
    """Model routes as stored, with route and fallback ``api_key`` values reduced to display-only previews."""
    if not isinstance(options, list):
        return []
    out = []
    for entry in options:
        if not isinstance(entry, dict):
            continue
        row = dict(entry)
        raw_key = _raw_api_key(row)
        if raw_key:
            row["api_key"] = redacted_credential_preview(raw_key)
        fallbacks = row.get("fallback_providers")
        if isinstance(fallbacks, list):
            row["fallback_providers"] = [_redact_fallback_entry(item) for item in fallbacks]
        elif isinstance(fallbacks, dict):
            row["fallback_providers"] = _redact_fallback_entry(fallbacks)
        out.append(row)
    return out


def _profile_names() -> list[str]:
    from hermes_cli.profiles import list_profile_names
    return list_profile_names()


@router.get("/api/delegation/routing")
async def get_delegation_routing(profile: Optional[str] = None):
    """The profile's delegation backend (``configured``) and, when it cannot run here, why
    (``blocked_reason``, ``None`` when it runs: core fails closed, so subagents are refused until it is fixed), the registered
    backends, both route blocks and the profiles a profile route may name."""
    def _read():
        from agent.delegation_registry import backend_status, configured_backend
        with _profile_scope(profile):
            delegation = _mapping(load_config(), "delegation")
            raw_delegation = _mapping(read_raw_config(), "delegation")
            backends = _registered_backends()
            configured = configured_backend(delegation)
            blocks = _mapping(delegation, "backends")
            raw_blocks = _mapping(raw_delegation, "backends")
            # Prefer raw stored model_map so ${VAR} templates stay unexpanded and previews never touch secrets.
            model_map = _mapping(raw_blocks, MODEL_MAP) or _mapping(blocks, MODEL_MAP)
            routes = _mapping(blocks, PROFILE_ROUTES)
            return {
                "configured": configured,
                "blocked_reason": backend_status(configured)[1] or None,
                "backends": backends,
                MODEL_MAP: {"options": _redacted_options(model_map.get("options")),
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
    provider = _text(entry, "provider")
    if provider:
        from hermes_cli.providers import normalize_provider
        provider = normalize_provider(provider)
    custom = provider == "custom" or provider.startswith("custom:")
    provider = provider.removeprefix("custom:")
    return (provider, _text(entry, "base_url").rstrip("/").lower(), custom)


def _same_fallback_endpoint(a: tuple[str, str, bool], b: tuple[str, str, bool]) -> bool:
    """Same endpoint and same provider, where a bare `custom` row also matches the named custom provider
    serving its endpoint."""
    if a[1] != b[1]:
        return False
    return a[0] == b[0] or bool(a[1] and a[2] and b[2] and "custom" in (a[0], b[0]))


def _stored_fallback_keys(source_fallbacks: Any) -> list[_StoredFallbackKey]:
    if isinstance(source_fallbacks, dict):
        entries = [source_fallbacks]
    elif isinstance(source_fallbacks, list):
        entries = [item for item in source_fallbacks if isinstance(item, dict)]
    else:
        return []
    out: list[_StoredFallbackKey] = []
    for item in entries:
        raw_key = _raw_api_key(item)
        if not raw_key:
            continue
        preview = redacted_credential_preview(raw_key)
        if not preview:
            continue
        out.append(_StoredFallbackKey(
            raw_key=raw_key,
            preview=preview,
            endpoint=_fallback_endpoint_key(item),
            model=_text(item, "model"),
            non_key_fields={k: v for k, v in item.items() if k != "api_key"},
        ))
    return out


def _pick_unique_stored_key(
    candidates: list[int], stored_keys: list[_StoredFallbackKey],
) -> tuple[Optional[int], bool]:
    if not candidates:
        return None, False
    distinct = {stored_keys[idx].raw_key for idx in candidates}
    if len(distinct) == 1:
        return candidates[0], False
    return None, True


def _restore_fallback_providers(
    label: str, submitted: list[Any], source_fallbacks: Any,
) -> list[Any]:
    """Restore raw stored ``api_key`` values onto redacted fallback previews within the same
    ``(provider, base_url)`` endpoint. Fails closed (400) when unmatched or ambiguous."""
    stored_keys = _stored_fallback_keys(source_fallbacks)
    result: list[Any] = []
    pending: list[tuple[int, dict[str, Any], str, tuple[str, str, bool], str, dict[str, Any]]] = []

    for index, item in enumerate(submitted):
        if not isinstance(item, dict):
            result.append(item)
            continue
        row = dict(item)
        submitted_key = row.get("api_key")
        if is_redacted_credential_preview(submitted_key):
            pending.append((
                index, row, str(submitted_key), _fallback_endpoint_key(row), _text(row, "model"),
                {k: v for k, v in row.items() if k != "api_key"},
            ))
        elif isinstance(submitted_key, str) and submitted_key.strip():
            row["api_key"] = submitted_key.strip()
        else:
            row.pop("api_key", None)
        result.append(row)

    if not pending:
        return result

    used: set[int] = set()
    resolved: set[int] = set()
    ambiguous: set[int] = set()

    def _run_pass(predicate: Callable[[_StoredFallbackKey, str, dict[str, Any]], bool], exact: bool = False) -> None:
        for index, row, preview, endpoint, model, non_key in pending:
            # A row with neither provider nor endpoint can only be the same row sent back untouched.
            if index in resolved or (not exact and not (endpoint[0] or endpoint[1])):
                continue
            cands = [
                si for si, sk in enumerate(stored_keys)
                if si not in used and _same_fallback_endpoint(sk.endpoint, endpoint) and sk.preview == preview
                and predicate(sk, model, non_key)
            ]
            match, is_ambig = _pick_unique_stored_key(cands, stored_keys)
            if match is not None:
                used.add(match)
                resolved.add(index)
                ambiguous.discard(index)
                row["api_key"] = stored_keys[match].raw_key
            elif is_ambig:
                ambiguous.add(index)

    _run_pass(lambda sk, _model, non_key: sk.non_key_fields == non_key, exact=True)
    _run_pass(lambda sk, model, _non_key: sk.model == model)
    _run_pass(lambda _sk, _model, _non_key: True)

    for index, _row, _preview, _endpoint, _model, _non_key in pending:
        if index in resolved:
            continue
        if index in ambiguous:
            raise _bad_request(
                f"{label}: fallback {index + 1} matches multiple stored API keys ambiguously; "
                "re-enter the fallback API key."
            )
        raise _bad_request(
            f"{label}: fallback {index + 1} cannot reuse a redacted API key after a provider or endpoint change; "
            "re-enter the fallback API key."
        )
    return result


def _clean_model_option(index: int, entry: dict, stored: dict[str, dict],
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
    if not row.get("model"):
        raise _bad_request(f"{label} needs a model.")
    if not (row.get("provider") or row.get("base_url")):
        raise _bad_request(f"{label} needs a provider.")
    effort = _text(entry, "reasoning_effort")
    if effort:
        if parse_reasoning_effort(effort) is None:
            raise _bad_request(f"{label}: unknown reasoning effort {effort!r}. "
                               f"Use none or one of: {', '.join(VALID_REASONING_EFFORTS)}.")
        row["reasoning_effort"] = effort
    tier = _text(entry, "service_tier")
    if tier:
        try:
            parsed = parse_exact_service_tier(tier)
        except ValueError:
            parsed = None
        if parsed is None or (parsed and parsed not in STATIC_TIERS):
            raise _bad_request(f"{label}: unknown service tier {tier!r}. Use normal, fast or ultrafast.")
        row["service_tier"] = tier
    # Route fields the editor never touches (request_overrides, label, profile) round-trip as stored.
    validated = {*_OPTION_TEXT_KEYS, "api_key", "reasoning_effort", "service_tier", "fallback_providers"}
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
    source = stored.get(_text(entry, "original_name")) or stored.get(row["name"]) or {}
    # Any other key the stored route carries (hand-written, or declared by a backend that is not loaded now)
    # survives an untouched round-trip, so a save never silently drops a setting; a key nobody stored is dropped.
    for field, value in source.items():
        if (field not in row and field not in ROUTE_KEYS and field != "api_key"
                and field in entry and entry[field] == value):
            row[field] = value
    if isinstance(entry.get("fallback_providers"), list):
        row["fallback_providers"] = _restore_fallback_providers(
            label, entry["fallback_providers"], source.get("fallback_providers"),
        )
    key = entry.get("api_key")
    if is_redacted_credential_preview(key):
        # The renderer only ever saw a preview: keep the stored key of the route it came from.
        key = source.get("api_key")
    if isinstance(key, str) and key.strip():
        row["api_key"] = key.strip()
    return row


def _write_backend_block(profile: Optional[str], backend: str, build: Callable[[dict], dict]) -> dict:
    with config_write_scope(profile):
        config_write_allowed_or_409(f"save delegation.backends.{backend}")
        config = load_config()
        raw_blocks = _mapping(_mapping(read_raw_config(), "delegation"), "backends")
        blocks = _section(_section(config, "delegation"), "backends")
        current = _mapping(raw_blocks, backend) or _mapping(blocks, backend)
        block = build(current)
        blocks[backend] = block
        save_config(config)
        return block


@router.put("/api/delegation/backends/model_map")
async def save_model_routes(body: DelegationModelMapUpdate, profile: Optional[str] = None):
    """Replace ``delegation.backends.model_map`` (``options`` + ``default``) after validating every route."""
    def _build(current: dict) -> dict:
        stored = {_text(o, "name"): o for o in current.get("options") or [] if isinstance(o, dict)}
        declared = next((tuple(b.get("route_keys") or ()) for b in _registered_backends() if b["name"] == MODEL_MAP), ())
        options = [_clean_model_option(i, dict(o), stored, declared) for i, o in enumerate(body.options)]
        names = [o["name"] for o in options]
        duplicate = next((n for n in names if names.count(n) > 1), None)
        if duplicate:
            raise _bad_request(f"Two routes are named {duplicate!r}; route names must be unique.")
        block: dict[str, Any] = {"options": options}
        default = _check_default(body.default, names, "route")
        if default:
            block["default"] = default
        return block

    block = await asyncio.to_thread(_write_backend_block, body.profile or profile, MODEL_MAP, _build)
    return {"ok": True, MODEL_MAP: {"options": _redacted_options(block["options"]),
                                    "default": block.get("default")}}


@router.put("/api/delegation/backends/profile_routes")
async def save_profile_routes(body: DelegationProfileRoutesUpdate, profile: Optional[str] = None):
    """Replace ``delegation.backends.profile_routes`` (``profiles`` + ``default``); every name must be an
    existing profile."""
    def _build(_current: dict) -> dict:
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

    block = await asyncio.to_thread(_write_backend_block, body.profile or profile, PROFILE_ROUTES, _build)
    return {"ok": True, PROFILE_ROUTES: {"profiles": block["profiles"], "default": block.get("default")}}
