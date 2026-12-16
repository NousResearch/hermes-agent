"""Per-route ``api_key`` / ``base_url`` transport override resolution for API server routes.

Lives in ``hermes_cli/`` alongside ``runtime_provider`` / ``runtime_provider_custom`` so provider
ownership, OpenCode URL equivalence, transport capability checks, and native HTTP restoration stay
in the runtime-resolution layer instead of duplicating private lookups inside ``gateway/platforms/``.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Optional

from hermes_cli import runtime_provider as rp
from hermes_cli.models import normalize_opencode_base_url, opencode_model_api_mode
from hermes_cli.providers import custom_provider_slug, get_provider
from hermes_cli.route_identity import normalize_route_base_url
from hermes_cli.runtime_provider_custom import (
    _DIRECT_API_BASE_URLS,
    _apply_custom_provider_extras,
    _custom_entry_opencode_family,
    _entry_url,
    _find_custom_entry,
    _get_named_custom_provider,
    _opencode_family_for_custom,
    _resolve_custom_entry_credentials,
    _resolve_custom_entry_http_wire,
    _resolve_direct_alias_runtime,
    get_secret_str,
)

_HTTP_CREDENTIAL_API_MODES = frozenset({"chat_completions", "codex_responses", "anthropic_messages"})
_NON_HTTP_CREDENTIAL_API_MODES = frozenset({"codex_app_server", "bedrock_converse"})
_INCLUDE_ROUTE_METADATA: ContextVar[bool] = ContextVar("_include_route_metadata", default=False)


@contextmanager
def route_metadata_scope(enabled: bool = True):
    """Attach internal ``codex_native_route`` metadata during API-selector resolution while
    keeping ``_resolve_runtime_agent_kwargs()`` and ``_resolve_runtime_agent_kwargs_for_provider()``
    returning pure ``AIAgent`` kwargs for external callers (e.g. ``boot-md`` hooks) and preserving
    their existing call signatures for test stubs."""
    if not enabled:
        yield
        return
    token = _INCLUDE_ROUTE_METADATA.set(True)
    try:
        yield
    finally:
        _INCLUDE_ROUTE_METADATA.reset(token)


def include_route_metadata_enabled() -> bool:
    return _INCLUDE_ROUTE_METADATA.get()


def _clean_str(value: Any) -> Optional[str]:
    return (value.strip() or None) if isinstance(value, str) else None


def _is_http_credential_transport(api_mode: Any) -> bool:
    """True when ``api_mode`` uses Hermes' HTTP SDK client (honours per-route ``api_key``/``base_url``),
    including plugin transports registered via ``agent.transports.register_transport``."""
    mode = str(api_mode or "").strip()
    if not mode or mode in _NON_HTTP_CREDENTIAL_API_MODES:
        return False
    if mode in _HTTP_CREDENTIAL_API_MODES:
        return True
    from agent.transports import get_transport

    transport = get_transport(mode)
    if transport is None:
        return False
    from agent.transports.bedrock import BedrockTransport

    return not isinstance(transport, BedrockTransport)


def _is_non_http_transport(api_mode: Any) -> bool:
    """True when ``api_mode`` is an explicit non-HTTP transport (e.g. ``codex_app_server``,
    ``bedrock_converse``) that ignores Hermes' per-route HTTP ``api_key``/``base_url``."""
    mode = str(api_mode or "").strip()
    return bool(mode) and not _is_http_credential_transport(mode)


def _route_ignores_http_api_key(runtime_kwargs: dict[str, Any]) -> Optional[str]:
    """Return the incompatible transport/runtime name when ``runtime_kwargs`` ignores a per-route
    HTTP ``api_key`` (``codex_app_server``, ``bedrock_converse``, or Bedrock's SigV4 Anthropic SDK)."""
    api_mode = str(runtime_kwargs.get("api_mode") or "").strip()
    if _is_non_http_transport(api_mode):
        return api_mode
    if str(runtime_kwargs.get("provider") or "").strip().lower() == "bedrock" and api_mode == "anthropic_messages":
        return "bedrock/anthropic_messages"
    return None


def _incompatible_route_transport_error(api_mode: str) -> ValueError:
    return ValueError(
        f"model_routes override with explicit api_key/base_url requires an HTTP transport; "
        f"the target route resolves to {api_mode}, which ignores per-route HTTP credentials/base_url"
    )


def _entry_identity(entry: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(entry.get("provider_key") or "").strip().lower(),
        str(entry.get("name") or "").strip().lower(),
        normalize_route_base_url(str(entry.get("base_url") or "")),
    )


def _saved_native_for_target(runtime_kwargs: dict[str, Any], target_base: str) -> Optional[tuple[str, str]]:
    """Return ``(saved_mode, saved_base)`` recorded before the codex overlay when ``target_base``
    matches either the normalized ``saved_base`` or the snapshot's ``declared_url``, else None."""
    saved = runtime_kwargs.get("codex_native_route")
    if not (isinstance(saved, (tuple, list)) and len(saved) >= 2):
        return None
    saved_mode, saved_base = str(saved[0] or ""), str(saved[1] or "")
    if not saved_mode:
        return None
    saved_declared = str(saved[2] or "").strip() if len(saved) >= 3 else ""
    target_norm = normalize_route_base_url(target_base)
    allowed = {n for n in (normalize_route_base_url(saved_base), normalize_route_base_url(saved_declared)) if n}
    if target_norm and target_norm not in allowed:
        return None
    return saved_mode, saved_base or target_base


def _saved_native_mode(runtime_kwargs: dict[str, Any]) -> Optional[str]:
    """Return the pre-overlay native HTTP mode recorded on ``codex_native_route`` (1st item), if HTTP."""
    saved = runtime_kwargs.get("codex_native_route")
    if isinstance(saved, (tuple, list)) and len(saved) >= 1:
        mode = str(saved[0] or "").strip()
        if _is_http_credential_transport(mode):
            return mode
    return None


def _saved_declared_url(runtime_kwargs: dict[str, Any]) -> str:
    """Return the pre-normalization input URL recorded on ``codex_native_route`` (3rd item), if any."""
    saved = runtime_kwargs.get("codex_native_route")
    if isinstance(saved, (tuple, list)) and len(saved) >= 3:
        return str(saved[2] or "").strip()
    return ""


def _find_entry_for_target(
    prev_requested: str, target_base: str, *, cfg: dict[str, Any], explicit_provider: bool = False,
) -> Optional[dict[str, Any]]:
    """Find the enabled named custom entry that owns ``target_base`` (pure config lookup: no
    credential or pool I/O). Priority: ``prev_requested`` exact URL -> ``prev_requested`` OpenCode
    equivalent when explicitly requested -> exact URL across ``providers:`` -> ``prev_requested``
    OpenCode equivalent -> OpenCode equivalent across ``providers:``."""
    target_norm = normalize_route_base_url(target_base)
    if not target_norm:
        return None

    def _owns(entry: dict[str, Any], name_hint: str) -> bool:
        entry_url = str(entry.get("base_url") or _entry_url(entry) or "").strip()
        if not entry_url:
            return False
        if normalize_route_base_url(entry_url) == target_norm:
            return True
        if not (entry.get("api_mode") or entry.get("transport")):
            family = _custom_entry_opencode_family(entry, entry_url, name_hint)
            if family is not None:
                return target_norm in {
                    normalize_route_base_url(normalize_opencode_base_url(family, m, entry_url))
                    for m in ("chat_completions", "anthropic_messages")
                }
        return False

    prev_entry = (
        _get_named_custom_provider(prev_requested, config=cfg, resolve_credentials=False)
        if prev_requested and prev_requested.strip().lower() != "custom"
        else None
    )
    if prev_entry:
        prev_url = str(prev_entry.get("base_url") or _entry_url(prev_entry) or "").strip()
        if prev_url and normalize_route_base_url(prev_url) == target_norm:
            return prev_entry
        if explicit_provider and _owns(prev_entry, str(prev_entry.get("provider_key") or prev_requested)):
            return prev_entry
    exact = _find_custom_entry(
        lambda raw, _hint: normalize_route_base_url(_entry_url(raw)) == target_norm, config=cfg,
    )
    if exact is not None:
        return exact
    if prev_entry and _owns(prev_entry, str(prev_entry.get("provider_key") or prev_requested)):
        return prev_entry
    return _find_custom_entry(lambda raw, hint: _owns(raw, hint), config=cfg)


def _builtin_provider_owns_url(provider_name: Optional[str], target_base: str) -> bool:
    """True when ``provider_name`` is a built-in provider whose own official (or env-configured
    ``OPENAI_BASE_URL``) endpoint matches ``target_base``, so an unrelated ``providers.sibling``
    sharing that URL cannot hijack it."""
    norm_prov = str(provider_name or "").strip().lower()
    target_norm = normalize_route_base_url(target_base)
    if not norm_prov or norm_prov in {"custom", "auto"} or not target_norm:
        return False
    direct_url = _DIRECT_API_BASE_URLS.get(norm_prov)
    if direct_url:
        if normalize_route_base_url(direct_url) == target_norm:
            return True
        env_url = get_secret_str("OPENAI_BASE_URL", "").strip()
        if env_url and normalize_route_base_url(env_url) == target_norm:
            return True
    pdef = get_provider(norm_prov, allow_network=False)
    if pdef and getattr(pdef, "base_url", None):
        return normalize_route_base_url(str(pdef.base_url)) == target_norm
    return False


def _owner_switched_for_route_base(
    prev_requested: str, prev_base: str, route_base: str, *, cfg: dict[str, Any],
    explicit_provider: bool, saved_declared: str = "",
) -> bool:
    """True when a URL-only ``route_base`` targets a different ``providers:`` entry than the
    still-live ``prev_requested`` owner (e.g. Claude normalized ``alpha=/zen/go/v1`` to
    ``/zen/go``, and an alias explicitly targets ``beta=/zen/go``). Returns False when
    ``route_base`` literally repeats the snapshot's own pre-normalization input URL."""
    if explicit_provider or not (prev_requested and prev_base and route_base):
        return False
    if prev_requested.strip().lower() == "custom":
        return False
    if saved_declared and normalize_route_base_url(saved_declared) == normalize_route_base_url(route_base):
        return False
    named_prev = _get_named_custom_provider(prev_requested, config=cfg, resolve_credentials=False)
    if named_prev is None:
        return False
    prev_entry = _find_entry_for_target(prev_requested, prev_base, cfg=cfg, explicit_provider=True)
    if prev_entry is None or _entry_identity(prev_entry) != _entry_identity(named_prev):
        return False
    target_entry = _find_entry_for_target(prev_requested, route_base, cfg=cfg, explicit_provider=False)
    return target_entry is not None and _entry_identity(target_entry) != _entry_identity(prev_entry)


@dataclass(frozen=True)
class _RouteTarget:
    """Normalized per-route override inputs shared by preflight and transport application."""

    route_key: Optional[str]
    route_base: Optional[str]
    prev_base: str
    prev_requested: str
    provider: str
    target_base: str
    saved_declared: str
    repeats_declared: bool
    url_changed: bool
    owner_switched: bool
    endpoint_changed: bool
    same_target: bool


def _parse_route_target(
    runtime_kwargs: dict[str, Any], route_cfg: dict[str, Any], *, cfg: dict[str, Any], explicit_provider: bool,
) -> _RouteTarget:
    route_key = _clean_str(route_cfg.get("api_key"))
    route_base = _clean_str(route_cfg.get("base_url"))
    prev_base = str(runtime_kwargs.get("base_url") or "")
    prev_requested = str(runtime_kwargs.get("requested_provider") or "")
    provider = str(runtime_kwargs.get("provider") or "custom")
    saved_declared = _saved_declared_url(runtime_kwargs)
    repeats_declared = bool(
        not explicit_provider and route_base and saved_declared
        and normalize_route_base_url(route_base) == normalize_route_base_url(saved_declared)
    )
    same_base = not route_base or normalize_route_base_url(route_base) == normalize_route_base_url(prev_base)
    same_target = same_base or repeats_declared
    url_changed = bool(route_base) and not same_target
    owner_switched = _owner_switched_for_route_base(
        prev_requested, prev_base, route_base or "", cfg=cfg,
        explicit_provider=explicit_provider, saved_declared=saved_declared,
    )
    return _RouteTarget(
        route_key=route_key,
        route_base=route_base,
        prev_base=prev_base,
        prev_requested=prev_requested,
        provider=provider,
        target_base=route_base or prev_base,
        saved_declared=saved_declared,
        repeats_declared=repeats_declared,
        url_changed=url_changed,
        owner_switched=owner_switched,
        endpoint_changed=url_changed or owner_switched,
        same_target=same_target,
    )


def _reject_non_http_base_override(
    eff_prov: Optional[str],
    entry: Optional[dict[str, Any]],
    target: _RouteTarget,
    *,
    explicit_provider: bool,
    cfg: dict[str, Any],
) -> None:
    """Reject a ``route_base`` override targeting a non-HTTP transport (``codex_app_server``,
    ``bedrock_converse``, etc.), ignoring unrelated ``providers.sibling`` entries when a built-in
    provider targets its own URL."""
    assert target.route_base is not None
    if entry is None and _builtin_provider_owns_url(eff_prov, target.route_base):
        return
    entry_url = str(entry.get("base_url") or "").strip() if entry else ""
    base_for_diff = entry_url if (explicit_provider and entry_url) else target.prev_base
    url_changed = normalize_route_base_url(target.route_base) != normalize_route_base_url(base_for_diff)
    if not (target.route_key or url_changed or target.owner_switched):
        return
    target_entry = _find_entry_for_target(
        eff_prov or "", target.route_base, cfg=cfg, explicit_provider=explicit_provider,
    )
    if target_entry is not None and _is_non_http_transport(target_entry.get("api_mode")):
        raise _incompatible_route_transport_error(str(target_entry["api_mode"]))


def _check_same_target_key_override(runtime_kwargs: dict[str, Any], target_base: str) -> bool:
    """Return True when a same-target ``api_key`` override is already proven HTTP-compatible
    by the saved native snapshot or active transport; raise if the active/saved transport
    ignores HTTP keys (except a live ``codex_app_server`` overlay without a snapshot)."""
    saved = _saved_native_for_target(runtime_kwargs, target_base)
    if saved is not None:
        if _is_non_http_transport(saved[0]):
            raise _incompatible_route_transport_error(saved[0])
        return True
    ignored = _route_ignores_http_api_key(runtime_kwargs)
    if ignored and ignored != "codex_app_server":
        raise _incompatible_route_transport_error(ignored)
    return _is_http_credential_transport(runtime_kwargs.get("api_mode"))


def preflight_route_transport_override(
    effective_provider: Optional[str],
    runtime_kwargs: dict[str, Any],
    route_cfg: dict[str, Any],
    *,
    explicit_provider: bool,
    model_changed: bool = False,
) -> None:
    """Pure config preflight BEFORE provider resolution so an incompatible ``api_key``/``base_url``
    override on a non-HTTP transport fails closed without burning a round-robin pool entry or
    invoking ``key_cmd``, regardless of whether the initial route was HTTP or Codex."""
    if not (_clean_str(route_cfg.get("api_key")) or _clean_str(route_cfg.get("base_url"))):
        return
    cfg = rp.load_config()
    target = _parse_route_target(runtime_kwargs, route_cfg, cfg=cfg, explicit_provider=explicit_provider)
    if not explicit_provider and not model_changed and target.same_target and not target.owner_switched:
        if not target.route_key or _check_same_target_key_override(runtime_kwargs, target.target_base):
            return
    eff_prov = _clean_str(effective_provider)
    entry = (
        _get_named_custom_provider(eff_prov, config=cfg, resolve_credentials=False)
        if eff_prov and eff_prov.lower() != "custom"
        else None
    )
    if target.route_base:
        _reject_non_http_base_override(eff_prov, entry, target, explicit_provider=explicit_provider, cfg=cfg)
        return
    if entry is not None and _is_non_http_transport(entry.get("api_mode")):
        if (
            explicit_provider
            or not target.prev_base
            or normalize_route_base_url(str(entry.get("base_url") or "")) == normalize_route_base_url(target.prev_base)
        ):
            raise _incompatible_route_transport_error(str(entry["api_mode"]))


def _resolve_native_route_http(
    provider: str, prev_requested: str, target_base: str, *,
    url_changed: bool, model: str = "", cfg: dict[str, Any],
    saved_native: Optional[tuple[str, str]] = None,
    saved_mode_fallback: Optional[str] = None,
    explicit_provider: bool = False,
) -> tuple[str, str, Optional[str]]:
    """Pure (no credential/pool/key_cmd I/O) native HTTP ``(api_mode, base_url, owner_base_url)``
    for a ``model_routes`` entry leaving ``codex_app_server``. For an unregistered URL that sets
    no wire suffix of its own, preserves the route's pre-overlay HTTP ``saved_mode_fallback``
    (e.g. ``anthropic_messages``) to match non-Codex URL/key override semantics."""
    if not url_changed and saved_native is not None:
        return saved_native[0], saved_native[1], None
    if not url_changed:
        if _builtin_provider_owns_url(provider, target_base):
            return rp._fallback_api_mode(provider, target_base, model), target_base, None
        if (
            prev_requested
            and _get_named_custom_provider(prev_requested, config=cfg, resolve_credentials=False) is None
            and _builtin_provider_owns_url(prev_requested, target_base)
        ):
            return rp._fallback_api_mode(prev_requested, target_base, model), target_base, None

    entry = _find_entry_for_target(prev_requested, target_base, cfg=cfg, explicit_provider=explicit_provider)
    if entry is not None:
        owner_base = str(entry.get("base_url") or "").strip() or None
        mode, base = _resolve_custom_entry_http_wire(entry, target_base, model=model)
        return mode, base, owner_base
    if target_base:
        family = _opencode_family_for_custom("", target_base)
        if family is not None:
            mode = opencode_model_api_mode(family, model) if model else "chat_completions"
            return mode, normalize_opencode_base_url(family, mode, target_base), None
        detected = rp._detect_api_mode_for_url(target_base)
        if detected:
            return detected, target_base, None
    if saved_mode_fallback and _is_http_credential_transport(saved_mode_fallback):
        return saved_mode_fallback, target_base, None
    return rp._fallback_api_mode(provider or "custom", target_base, model), target_base, None


def _apply_target_entry_http_extras(
    runtime_kwargs: dict[str, Any],
    target_entry: Optional[dict[str, Any]],
    *,
    owner_changed: bool,
    different_origin: bool,
    target: _RouteTarget,
    model: str,
    cfg: dict[str, Any],
    explicit_provider: bool,
    native_mode: Optional[str],
    precomputed_http: Optional[tuple[str, Optional[str]]] = None,
) -> None:
    """Transfer the newly selected owner's HTTP extras (``request_overrides``, ``capabilities``,
    runtime ``provider``/``requested_provider``, and HTTP ``api_mode``/``base_url`` when not
    already leaving Codex), or clear the previous owner's extras on an unowned foreign origin."""
    if owner_changed and target_entry is not None:
        extras: dict[str, Any] = {}
        _apply_custom_provider_extras(target_entry, model or None, extras)
        runtime_kwargs["request_overrides"] = extras.get("request_overrides")
        if "capabilities" in runtime_kwargs or extras.get("capabilities"):
            runtime_kwargs["capabilities"] = dict(extras.get("capabilities") or {})
        if native_mode is None:
            if precomputed_http is not None:
                target_mode, target_url = precomputed_http
            else:
                assert target.route_base is not None
                target_mode, target_url, _ = _resolve_native_route_http(
                    target.provider, target.prev_requested, target.route_base,
                    url_changed=True, model=model, cfg=cfg, explicit_provider=explicit_provider,
                )
                if _is_non_http_transport(target_mode):
                    raise _incompatible_route_transport_error(target_mode)
            runtime_kwargs["api_mode"] = target_mode
            if target_url:
                runtime_kwargs["base_url"] = target_url
        target_slug = custom_provider_slug(
            str(target_entry.get("name") or ""), str(target_entry.get("provider_key") or ""),
        )
        runtime_kwargs["provider"] = "custom"
        runtime_kwargs["requested_provider"] = target_slug if target_slug != "custom:" else "custom"
        runtime_kwargs.pop("codex_native_route", None)
    elif different_origin and target_entry is None:
        runtime_kwargs["request_overrides"] = None
        if "capabilities" in runtime_kwargs:
            runtime_kwargs["capabilities"] = {}
        if target.provider.strip().lower() == "custom":
            runtime_kwargs["requested_provider"] = "custom"
        runtime_kwargs.pop("codex_native_route", None)


def _rebind_route_credentials(
    runtime_kwargs: dict[str, Any],
    *,
    target: _RouteTarget,
    owner_base: Optional[str],
    model: str,
    cfg: dict[str, Any],
    explicit_provider: bool = False,
    native_mode: Optional[str] = None,
    native_base: Optional[str] = None,
) -> bool:
    """Update pool/api_key and coherent HTTP runtime fields when ``route_base`` moves to a
    different URL or owning entry: preserve the pool only when the same entry still owns
    ``route_base``; re-resolve credentials and transfer the new owner's HTTP runtime when the
    origin or owning provider entry changes so secrets and ``request_overrides`` never cross tenants.
    Returns True when ``route_base`` is bound to a configured named custom entry."""
    from utils import same_base_url_origin

    assert target.route_base is not None
    prev_entry = (
        _find_entry_for_target(target.prev_requested, target.prev_base, cfg=cfg, explicit_provider=True)
        if target.prev_base else None
    )
    target_entry = _find_entry_for_target(
        target.prev_requested, target.route_base, cfg=cfg, explicit_provider=explicit_provider,
    )
    same_owner = (
        prev_entry is not None and target_entry is not None
        and _entry_identity(prev_entry) == _entry_identity(target_entry)
    )
    owner_changed = target_entry is not None and not same_owner
    different_origin = bool(target.prev_base) and not same_base_url_origin(target.prev_base, target.route_base)
    target_http: Optional[tuple[str, Optional[str]]] = None
    if owner_changed and target_entry is not None and native_mode is None:
        resolved_mode, resolved_url, _ = _resolve_native_route_http(
            target.provider, target.prev_requested, target.route_base,
            url_changed=True, model=model, cfg=cfg, explicit_provider=explicit_provider,
        )
        if _is_non_http_transport(resolved_mode):
            raise _incompatible_route_transport_error(resolved_mode)
        target_http = (resolved_mode, resolved_url)
    if not same_owner or target.route_key:
        runtime_kwargs["credential_pool"] = None
    if not target.route_key and target.prev_base and (different_origin or owner_changed):
        runtime_kwargs.pop("explicit_route_api_key", None)
        if target_entry is not None:
            effective_mode = native_mode or (target_http[0] if target_http else None) or target_entry.get("api_mode")
            wire_base = native_base or (target_http[1] if target_http and target_http[1] else None)
            target_owner_base = str(
                wire_base or target_entry.get("base_url") or owner_base or target.route_base
            ).strip()
            runtime_kwargs["api_key"], runtime_kwargs["credential_pool"] = _resolve_custom_entry_credentials(
                target_entry, target_owner_base, api_mode=effective_mode,
            )
        else:
            resolved = _resolve_direct_alias_runtime("custom", None, owner_base or target.route_base)
            runtime_kwargs["api_key"] = resolved.get("api_key") or "no-key-required"
            runtime_kwargs["credential_pool"] = resolved.get("credential_pool")
    _apply_target_entry_http_extras(
        runtime_kwargs, target_entry,
        owner_changed=owner_changed, different_origin=different_origin,
        target=target, model=model, cfg=cfg, explicit_provider=explicit_provider,
        native_mode=native_mode, precomputed_http=target_http,
    )
    return target_entry is not None


def apply_route_transport_overrides(
    runtime_kwargs: dict[str, Any], route_cfg: dict[str, Any], *, model: str = "", explicit_provider: bool = False
) -> None:
    """Apply per-route explicit ``api_key`` / ``base_url`` overrides; an explicit credential or
    different endpoint/owner leaves ``codex_app_server`` (which ignores Hermes' URL/key), and
    moving to a foreign origin or another provider entry without a route key resolves that
    target's own credential/pool instead of shipping the previous route's secret there."""
    has_override = bool(_clean_str(route_cfg.get("api_key")) or _clean_str(route_cfg.get("base_url")))
    if not has_override:
        return
    cfg = rp.load_config()
    target = _parse_route_target(runtime_kwargs, route_cfg, cfg=cfg, explicit_provider=explicit_provider)
    saved_native = _saved_native_for_target(runtime_kwargs, target.target_base)
    saved_mode_fallback = _saved_native_mode(runtime_kwargs)
    native_mode: Optional[str] = None
    native_base: Optional[str] = None
    owner_base: Optional[str] = None
    if (target.route_key or target.endpoint_changed) and runtime_kwargs.get("api_mode") == "codex_app_server":
        # Pick winning (native_mode, native_base) purely BEFORE any credential/pool read so an
        # incompatible route never burns a round-robin pool entry or invokes key_cmd.
        native_mode, native_base, owner_base = _resolve_native_route_http(
            target.provider, target.prev_requested, target.target_base,
            url_changed=target.endpoint_changed, model=model, cfg=cfg,
            saved_native=saved_native, saved_mode_fallback=saved_mode_fallback,
            explicit_provider=explicit_provider,
        )
        if _is_non_http_transport(native_mode):
            raise _incompatible_route_transport_error(native_mode)
    elif target.endpoint_changed and target.route_base:
        target_entry = _find_entry_for_target(
            target.prev_requested, target.route_base, cfg=cfg, explicit_provider=explicit_provider,
        )
        if target_entry is not None and _is_non_http_transport(target_entry.get("api_mode")):
            raise _incompatible_route_transport_error(str(target_entry["api_mode"]))
    if target.route_key:
        runtime_kwargs["api_key"] = target.route_key
        runtime_kwargs["credential_pool"] = None
        runtime_kwargs["explicit_route_api_key"] = True
    if target.route_base:
        runtime_kwargs["base_url"] = (
            saved_native[1] if (target.repeats_declared and saved_native is not None) else target.route_base
        )
    bound_named = False
    if target.endpoint_changed and target.route_base:
        bound_named = _rebind_route_credentials(
            runtime_kwargs, target=target, owner_base=owner_base,
            model=model, cfg=cfg, explicit_provider=explicit_provider,
            native_mode=native_mode, native_base=native_base,
        )
    if native_mode is not None:
        runtime_kwargs.pop("codex_model_provider", None)
        runtime_kwargs.pop("codex_native_route", None)
        runtime_kwargs["api_mode"] = native_mode
        if native_base:
            runtime_kwargs["base_url"] = native_base
        if not bound_named and str(runtime_kwargs.get("provider") or "").strip().lower() == "custom":
            runtime_kwargs["requested_provider"] = "custom"
    if target.route_key and (ignored := _route_ignores_http_api_key(runtime_kwargs)):
        raise _incompatible_route_transport_error(ignored)
