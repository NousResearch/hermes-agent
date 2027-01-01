"""One selected fallback, resolved anew inside the messaging source's profile."""
from __future__ import annotations

import hashlib
import json
import re
from ipaddress import ip_address
from urllib.parse import urlsplit

import httpx

from agent.azure_identity_adapter import is_token_provider
from agent.fallback_policy import validated_fallback_entry
from hermes_cli.auth import has_usable_secret
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_cli.config_effective import load_user_config_effective
from hermes_cli.fallback_config import get_fallback_chain, resolve_entry_api_key
from hermes_cli.model_normalize import normalize_model_for_provider
from hermes_cli.runtime_provider import _loopback_hostname, _parse_api_mode, resolve_runtime_provider

KEY = "manual_fallback_index"
UNAVAILABLE = "Manual fallback is unavailable. Fix its configuration or use /fallback off or /new."


class ManualFallbackUnavailable(RuntimeError):
    """Safe user-facing failure; never interpolate the underlying provider exception."""


def _endpoint(url):
    if not isinstance(url, str) or "${" in url or any(c.isspace() or ord(c) < 32 for c in url):
        raise ValueError("Invalid endpoint")
    parsed = urlsplit(url)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None
            or parsed.query or parsed.fragment or "\\" in url or parsed.port == 0
            or httpx.URL(url).host.lower() != parsed.hostname.lower()):
        raise ValueError("Invalid endpoint")
    host = parsed.hostname
    if parsed.netloc.endswith(":") or len(host) > 253 or "%" in host:
        raise ValueError("Invalid authority")
    if ":" in host or re.fullmatch(r"[.0-9]+", host):
        ip_address(host)
    elif not all(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
                 for label in host.rstrip(".").split(".")):
        raise ValueError("Invalid hostname")
    return host


def _preflight(provider, entry, config):
    """Reject unsafe declarations before asking the runtime ladder for credentials."""
    from hermes_cli.runtime_provider import _VERTEX_NAMES, _maybe_apply_codex_app_server_runtime, is_foreign_provider_endpoint
    from hermes_cli.runtime_provider_custom import _get_named_custom_provider
    name = provider.lower()
    if name == "auto" or any(not isinstance(entry[k], str) for k in ("api_key", "key_env", "api_key_env") if k in entry):
        raise ValueError("Invalid route or credential")
    named = _get_named_custom_provider(provider, config=config, resolve_credentials=False) or {}
    primary = config.get("model")
    primary = primary if isinstance(primary, dict) else {}
    defaults = primary if str(primary.get("provider", "")).lower() == name else {}
    declared = named or defaults
    url = entry.get("base_url", declared.get("base_url"))
    if url or "base_url" in entry:
        _endpoint(url)
        if is_foreign_provider_endpoint(name, url):
            raise ValueError("Foreign provider endpoint")
    mode = entry.get("api_mode", declared.get("api_mode"))
    canonical = _parse_api_mode(mode)
    if not canonical and (mode or "api_mode" in entry):
        raise ValueError("Invalid mode")
    if name in _VERTEX_NAMES and ("base_url" in entry or canonical not in (None, "chat_completions")):
        raise ValueError("Vertex owns its credential endpoint")
    if canonical == "bedrock_converse" and name not in {"bedrock", "aws-bedrock"}:
        raise ValueError("Incompatible Bedrock mode")
    if canonical == "codex_app_server" and canonical != _maybe_apply_codex_app_server_runtime(
            provider="custom" if named else name, requested_provider=name, api_mode="chat_completions", model_cfg=primary):
        raise ValueError("Ineligible app server")
    if named and "base_url" in entry and str(named.get("base_url") or "").rstrip("/") != url.rstrip("/"):
        raise ValueError("Named credential endpoint mismatch")


def _validate_transport(runtime, entry, config, headers):
    provider = runtime.get("provider")
    mode = _parse_api_mode(entry.get("api_mode", runtime.get("api_mode")))
    if not provider or not mode:
        raise ValueError("Missing transport")
    native = runtime.get("api_mode")
    if mode == "codex_app_server":
        from hermes_cli.runtime_provider import _maybe_apply_codex_app_server_runtime
        eligible = _maybe_apply_codex_app_server_runtime(
            provider=provider, requested_provider=runtime.get("requested_provider") or "",
            api_mode="chat_completions", model_cfg=config.get("model"))
        if eligible != mode or native != mode:
            raise ValueError("Codex runtime not enabled")
    elif mode == "bedrock_converse":
        if native != mode or provider not in {"bedrock", "aws-bedrock"}:
            raise ValueError("Incompatible Bedrock transport")
    elif runtime.get("command") or provider == "moa":
        if mode != native:
            raise ValueError("Incompatible process transport")
    else:
        host = _endpoint(runtime.get("base_url"))
        from hermes_cli.runtime_provider import is_foreign_provider_endpoint
        if is_foreign_provider_endpoint(provider, runtime["base_url"]):
            raise ValueError("Mismatched provider")
        if provider == "vertex":
            from agent.vertex_adapter import is_vertex_oauth_endpoint
            if not is_vertex_oauth_endpoint(runtime["base_url"]):
                raise ValueError("Invalid Vertex endpoint")
        key = runtime.get("api_key")
        usable = isinstance(key, str) and has_usable_secret(key) and "${" not in key
        if key == "no-key-required":
            usable = _loopback_hostname(host)
        if not (usable or is_token_provider(key) or headers):
            raise ValueError("Missing authentication")
    runtime["api_mode"] = mode


def _resolve_fallback_entry_agent_kwargs(entry: dict, *, config: dict) -> tuple[str, dict]:
    from gateway.run import _deep_merge_request_overrides, _runtime_agent_kwargs
    entry = validated_fallback_entry(entry)
    provider, model = entry["provider"].strip(), entry["model"].strip()
    if not provider or not model or "${" in provider + model:
        raise ValueError("Missing provider or model")
    from hermes_cli.runtime_provider import deferred_token_mint
    _preflight(provider, entry, config)
    with deferred_token_mint():
        resolved = resolve_runtime_provider(
            requested=provider, target_model=model, explicit_base_url=entry.get("base_url"),
            explicit_api_key=resolve_entry_api_key(entry, strict=True), config=config)
    runtime = _runtime_agent_kwargs(resolved)
    headers = resolved.get("extra_headers") or {}
    if not isinstance(headers, dict) or any(not isinstance(v, str) or not v.strip() or "${" in v
                                            for v in headers.values()):
        raise ValueError("Unresolved headers")
    _validate_transport(runtime, entry, config, headers)
    # The native client binds headers by provider and endpoint. Only an opaque fingerprint
    # participates in reuse; passing headers to the constructor would bypass that ownership.
    runtime.update(
        capabilities={**(resolved.get("capabilities") or {}), **(entry.get("capabilities") or {})},
        max_tokens=entry.get("max_output_tokens", resolved.get("max_output_tokens")),
        request_overrides=_deep_merge_request_overrides(resolved.get("request_overrides"), entry.get("request_overrides")),
        fallback_service_tier_override=entry.get("service_tier_override"), has_header_auth=bool(headers),
        header_identity=hashlib.sha256(json.dumps(headers, sort_keys=True).encode()).hexdigest())
    return normalize_model_for_provider(model, provider), runtime


def _remaining_accounts(entries: list[dict], endpoint: str | None, config: dict) -> list[dict]:
    """Deduplicate the selected endpoint's aliases without changing later routing inputs."""
    from hermes_cli.fallback_config import _different_accounts, _entry_identity

    selected = _entry_identity({**entries[0], "base_url": endpoint})
    # Preflight already verified that any explicit URL for a named provider
    # matches its configured default. Other explicit overrides can differ.
    from hermes_cli.runtime_provider_custom import _get_named_custom_provider
    default_route = not entries[0].get("base_url") or bool(_get_named_custom_provider(
        entries[0]["provider"].strip(), config=config, resolve_credentials=False))
    accounts, tail = [entries[0]], []
    for row in entries[1:]:
        identity = _entry_identity(row)
        if identity == selected or (default_route and identity == (*selected[:2], "")):
            if not all(_different_accounts(row, earlier) for earlier in accounts):
                continue
            accounts.append(row)
        tail.append(row)
    return tail


def _manual_fallback_runtime(index) -> tuple[str, dict]:
    from gateway.run import _gateway_config_home
    try:
        config = load_user_config_effective(_gateway_config_home() / "config.yaml", fail_closed=True)
        chain = get_fallback_chain(config)
        if type(index) is not int or not 0 <= index < len(chain):
            raise ValueError("Invalid selection")
        model, runtime = _resolve_fallback_entry_agent_kwargs(chain[index], config=config)
        tail = _remaining_accounts(chain[index:], runtime.get("base_url"), config)
        runtime.update(manual_fallback_index=index, fallback_model=tail)
        return model, runtime
    # health: allow BLE001 -- keep credential-bearing resolution errors outside chat and diagnostic logs
    except (Exception, ConfigBackendUnavailable):
        raise ManualFallbackUnavailable(UNAVAILABLE) from None


def selected_runtime(runner, source, key):
    from gateway.config import Platform
    from gateway.session_api_turn import api_runtime_locked
    store = getattr(runner, "session_store", None)
    if not key or store is None or api_runtime_locked() or getattr(source, "platform", None) in (
            Platform.API_SERVER, Platform.LOCAL):
        return None
    entry = store.lookup_by_session_key(key)
    metadata = getattr(entry, "metadata", None)
    if not isinstance(metadata, dict) or KEY not in metadata:
        return None
    try:
        with runner._profile_scope_for_source(source):
            return _manual_fallback_runtime(metadata[KEY])
    # health: allow BLE001 -- keep credential-bearing resolution errors outside chat and diagnostic logs
    except (Exception, ConfigBackendUnavailable):
        raise ManualFallbackUnavailable(UNAVAILABLE) from None


def constructor_kwargs(runtime, *, compression=False):
    """The common route projection. Sites with separate request/chain policy supply those once."""
    keys = ("api_key", "base_url", "provider", "requested_provider", "api_mode", "command", "args",
            "credential_pool", "max_tokens", "capabilities", "fallback_service_tier_override")
    if compression:
        keys += ("request_overrides", "fallback_model", "platform", "gateway_session_key", "reasoning_config")
        return {k: runtime[k] for k in keys if k in runtime}
    return {k: runtime.get(k) for k in keys}


def evict_drift(self, turn_ctx):
    """Restore a manual selection after drift, even on failure. Automatic routes retain failure cooldowns."""
    from agent.fallback_cooldown import primary_still_benched
    session_key, _agent, _result_for_fb = turn_ctx.session_key, turn_ctx.agent_holder[0], turn_ctx.result_holder[0]
    if _agent is None or not hasattr(_agent, 'model'):
        return
    if type(getattr(_agent, "_manual_fallback_index", None)) is int:
        if not (getattr(_agent, "_provider_fallback_active", False) or getattr(_agent, "_fallback_activated", False)):
            return
    elif (_result_for_fb and _result_for_fb.get("failed")) or primary_still_benched(_agent):
        return
    # A provider fallback is drift even when it serves the configured model name on another endpoint.
    elif getattr(_agent, "_provider_fallback_active", False) is not True:
        # A LOCAL session runs its frozen launch policy's model, not the gateway's configured one.
        from gateway.session_authorities import active_authority
        from gateway.session_policy import policy_for_source, turn_model
        policy = policy_for_source(self, turn_ctx.source)
        _cfg_model = self._fallback_baseline_model(
            session_key, turn_ctx.source, _agent, policy_model=turn_model(policy, active_authority(self)) if policy and policy.model else None)
        if _agent.model == _cfg_model or self._is_intentional_model_switch(session_key, _agent, _cfg_model):
            return
    _agent._evicted_on_fallback = session_key or True
    self._evict_cached_agent(session_key)


def has_auth(runtime):
    return bool(runtime.get("api_key") or runtime.get("has_header_auth") or KEY in runtime)


def turn_chain(runner, route, locked=False):
    if locked:
        return None
    return route["fallback_model"] if "fallback_model" in route else runner._refresh_fallback_model()
