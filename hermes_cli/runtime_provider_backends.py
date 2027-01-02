"""Provider-specific runtime builders for :mod:`hermes_cli.runtime_provider`: Azure Foundry, the
OpenRouter / bare-custom fallback resolver, Bedrock, and external-process providers. Origin-internal
collaborators are resolved on the origin module at call time via :func:`_rp` so test patches on
``hermes_cli.runtime_provider.*`` (``_get_model_config``, ``load_config``, ``has_usable_secret``,
``_try_resolve_from_custom_pool``, …) still apply."""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Dict, Optional

from agent.azure_identity_adapter import is_token_provider
from agent.custom_entry_pool import bare_custom_withheld
from agent.secret_scope import get_secret_str
from hermes_constants import OPENROUTER_BASE_URL
from utils import base_url_host_matches, base_url_hostname, base_url_origin

logger = logging.getLogger("hermes_cli.runtime_provider")


def _rp():
    import hermes_cli.runtime_provider as origin
    return origin


# ── Azure Foundry ──────────────────────────────────────────────────────────────────────────


def _azure_entra_credentials(cfg_entra: dict[str, Any]) -> Any:
    """Callable api_key minting a fresh Entra JWT per request (OpenAI SDK accepts it natively;
    ``build_anthropic_client`` injects the bearer via an httpx hook)."""
    AuthError = _rp().AuthError
    try:
        from agent.azure_identity_adapter import SCOPE_AI_AZURE_DEFAULT, EntraIdentityConfig, build_token_provider
    except Exception as exc:
        raise AuthError(
            "Could not load the Azure Foundry Entra ID adapter. "
            "Run hermes pm repair, then restart Hermes. "
            f"(import failed: {exc})"
        ) from exc
    scope = str(cfg_entra.get("scope") or "").strip() or SCOPE_AI_AZURE_DEFAULT
    try:
        return build_token_provider(config=EntraIdentityConfig(scope=scope))
    except ImportError as exc:
        raise AuthError(str(exc)) from exc


def _azure_foundry_api_key(rp, explicit_api_key: str) -> str:
    if explicit_api_key:
        return explicit_api_key
    try:
        from hermes_cli.config import get_env_value
        api_key = get_env_value("AZURE_FOUNDRY_API_KEY") or ""
    except Exception:
        api_key = ""
    api_key = api_key or get_secret_str("AZURE_FOUNDRY_API_KEY", "").strip()
    if not api_key:
        raise rp.AuthError(
            "Azure Foundry requires an API key. Set AZURE_FOUNDRY_API_KEY in "
            "~/.hermes/.env or run 'hermes model' to configure. To use "
            "keyless Microsoft Entra ID auth instead, set "
            "model.auth_mode: entra_id in config.yaml (or pick "
            "'Microsoft Entra ID' in 'hermes model')."
        )
    return api_key


def _resolve_azure_foundry_runtime(*, requested_provider: str, model_cfg: dict[str, Any],
                                   explicit_api_key: Optional[str] = None, explicit_base_url: Optional[str] = None,
                                   target_model: Optional[str] = None) -> dict[str, Any]:
    """Azure Foundry: ``model.base_url`` + ``model.api_mode`` (or explicit overrides), API key from
    ``.env``/env or a per-request Entra ID token, trailing ``/v1`` stripped for Anthropic-style
    endpoints (the Anthropic SDK appends /v1/messages itself)."""
    rp = _rp()
    # Aux ``provider: auto`` forwards the main runtime's api_key — under entra_id that is the token
    # provider callable; str() would turn it into a function repr sent as a static key (401, #72421).
    forwarded_token_provider = explicit_api_key if is_token_provider(explicit_api_key) else None
    explicit_api_key = "" if forwarded_token_provider else str(explicit_api_key or "").strip()
    explicit_base_url_clean = str(explicit_base_url or "").strip().rstrip("/")
    cfg_base_url, cfg_api_mode, cfg_auth_mode, cfg_entra = "", "chat_completions", "api_key", {}
    if rp._cfg_provider(model_cfg) == "azure-foundry":
        cfg_base_url = rp._config_base_url_for_provider(model_cfg, "azure-foundry")
        cfg_api_mode = rp._parse_api_mode(model_cfg.get("api_mode")) or "chat_completions"
        cfg_auth_mode = str(model_cfg.get("auth_mode") or "api_key").strip().lower() or "api_key"
        if isinstance(model_cfg.get("entra"), dict):
            cfg_entra = model_cfg["entra"]
    # GPT-5.x / codex / o1-o4 deployments are Responses-API-only on Foundry.
    effective_model = str(target_model or model_cfg.get("default") or "").strip()
    cfg_api_mode = rp._azure_inferred_api_mode(effective_model, cfg_api_mode)
    env_base_url = get_secret_str("AZURE_FOUNDRY_BASE_URL", "").strip().rstrip("/")
    base_url = explicit_base_url_clean or cfg_base_url or env_base_url
    if not base_url:
        raise rp.AuthError(
            "Azure Foundry requires a base URL. Set it via 'hermes model' or "
            "the AZURE_FOUNDRY_BASE_URL environment variable."
        )
    if cfg_api_mode == "anthropic_messages":
        base_url = re.sub(r"/v1/?$", "", base_url)
    if cfg_auth_mode == "entra_id":
        # --api-key on the CLI while config says entra_id: honour the explicit string (escape hatch
        # for one-off testing).
        if explicit_api_key:
            api_key, source, auth_mode, entra = explicit_api_key, "explicit", "api_key", {}
        else:
            scope = str(cfg_entra.get("scope") or "").strip()
            api_key = forwarded_token_provider or _azure_entra_credentials(cfg_entra)
            source, auth_mode, entra = "entra_id", "entra_id", ({"scope": scope} if scope else {})
        return rp._runtime("azure-foundry", cfg_api_mode, base_url, api_key, auth_mode=auth_mode, entra=entra, source=source,
                           requested_provider=requested_provider)
    return rp._runtime("azure-foundry", cfg_api_mode, base_url, _azure_foundry_api_key(rp, explicit_api_key),
                       auth_mode="api_key", source="explicit" if (explicit_api_key or explicit_base_url) else "config",
                       requested_provider=requested_provider)


# ── OpenRouter / bare custom fallback ──────────────────────────────────────────────────────


def _openrouter_endpoint(requested_norm: str, model_cfg: dict[str, Any], explicit_base_url: Optional[str]):
    rp = _rp()
    cfg_base_url = model_cfg.get("base_url")
    cfg_base_url = cfg_base_url if isinstance(cfg_base_url, str) else ""
    provider = model_cfg.get("provider")
    cfg_provider = provider.strip().lower() if isinstance(provider, str) else ""
    env_openrouter_base_url = get_secret_str("OPENROUTER_BASE_URL", "").strip()
    env_custom_base_url = get_secret_str("CUSTOM_BASE_URL", "").strip()
    use_config_base_url = bool(cfg_base_url.strip()) and not explicit_base_url and (
        (requested_norm == "auto" and cfg_provider in ("", "auto"))
        or (requested_norm == "custom" and rp._config_base_url_trustworthy_for_bare_custom(cfg_base_url, cfg_provider))
        # provider: openrouter + base_url in config.yaml is a deliberate mirror/proxy (#10622).
        or (requested_norm == "openrouter" and cfg_provider == "openrouter")
    )
    base_url = ((explicit_base_url or "").strip() or env_custom_base_url or (cfg_base_url.strip() if use_config_base_url else "")
                or env_openrouter_base_url or OPENROUTER_BASE_URL).rstrip("/")
    # Choose API key based on whether the resolved base_url targets OpenRouter. When hitting OpenRouter,
    # prefer OPENROUTER_API_KEY (issue #289). When hitting a custom endpoint (e.g. Z.ai, local LLM), prefer
    # OPENAI_API_KEY so the OpenRouter key doesn't leak to an unrelated provider (issues #420, #560).
    is_openrouter_url = base_url_host_matches(base_url, "openrouter.ai")
    # Explicitly-configured OpenRouter mirrors (OPENROUTER_BASE_URL, or a config.yaml base_url under
    # provider: openrouter) still count as OpenRouter for key selection — otherwise the mirror's host
    # fails the openrouter.ai match and the generic custom-endpoint branch never selects
    # OPENROUTER_API_KEY for it (#10622).
    is_openrouter_context = is_openrouter_url or (
        requested_norm == "openrouter" and (
            (use_config_base_url and cfg_provider == "openrouter" and base_url == cfg_base_url.strip().rstrip("/"))
            or ((env_openrouter_base_url or base_url == env_openrouter_base_url)
                and base_url == (env_openrouter_base_url or "").rstrip("/"))
        )
    )
    return base_url, use_config_base_url, is_openrouter_url, is_openrouter_context


def _openrouter_env_binding(base_url: str) -> tuple[str, str]:
    rp = _rp()
    is_openrouter_url = base_url_host_matches(base_url, "openrouter.ai")
    # Same read order as the credential pool and _resolve_api_key_provider_secret
    # (.env, then scope-aware os.environ, raw op:// references yielding to the resolved
    # scoped value). get_secret_str sees os.environ only, so a key living solely in
    # ~/.hermes/.env was lost once the pool entry went exhausted/benched (#117667).
    # OPENAI_API_KEY is a legacy home for an OpenRouter key. When OPENAI_BASE_URL binds it, it
    # goes only to that origin: another scheme or port on the same host is another endpoint.
    # Unbound, openrouter.ai gets it only when it is OpenRouter-shaped (sk-or-), so a real OpenAI
    # key never reaches a third party.
    from hermes_cli.config import get_env_value_prefer_dotenv
    openai_key = get_env_value_prefer_dotenv("OPENAI_API_KEY") or ""
    openai_base_url = get_secret_str("OPENAI_BASE_URL", "").strip()
    if base_url_hostname(openai_base_url):
        openai_origin = base_url_origin(openai_base_url)  # empty on a bad port: bound, matches nothing
        openai_key_ok = bool(openai_origin[1]) and openai_origin == base_url_origin(base_url)
    else:
        openai_key_ok = not is_openrouter_url or rp.looks_like_openrouter_key(openai_key)
    keys = (("OPENROUTER_API_KEY", get_env_value_prefer_dotenv("OPENROUTER_API_KEY")),
            ("OPENAI_API_KEY", openai_key if openai_key_ok else ""))
    return next(((name, str(key).strip()) for name, key in keys if rp.has_usable_secret(key)), ("", ""))


def _openrouter_env_key(base_url: str) -> str:
    return _openrouter_env_binding(base_url)[1]


def current_env_binding(name: str, token: str) -> bool:
    """A removed dotenv assignment can survive in both the process and the RPC scope."""
    from agent.credential_pool import get_env_prefer_dotenv
    from hermes_cli.env_loader import is_dotenv_publication
    from hermes_cli.secret_snapshot import build_profile_secret_snapshot
    from hermes_constants import get_hermes_home

    if get_env_prefer_dotenv(name) != token:
        return False
    if not is_dotenv_publication(name, token):
        return True  # shell or independently rotated scoped credential
    # Re-attest the value without the possibly frozen launch environment.
    return build_profile_secret_snapshot(get_hermes_home()).values.get(name) == token


def openrouter_usage_route(entry=None) -> tuple[str | None, str]:
    """Preview without loading a pool. None means revoked, not an anonymous login ("")."""
    from agent.credential_pool_selection import eligible_pool_entries
    from hermes_cli.config_store import ConfigStore

    rp = _rp()
    cfg = rp._FROZEN_RUNTIME_CONFIG.get()
    if cfg is None:
        cfg = ConfigStore.active().read(readonly=True, backup=False)
    model = cfg.get("model")
    model = model if isinstance(model, dict) else {}
    if entry and not entry.source.startswith("env:") and rp._openrouter_should_use_pool("openrouter", model, None, None):
        if eligible_pool_entries([entry]):
            # Use the already-read config. runtime_base_url would re-read it and can
            # trigger local model discovery during what must be a pure preview.
            base = (entry.base_url or OPENROUTER_BASE_URL).rstrip("/")
            configured = rp._config_base_url_for_provider(model, "openrouter")
            if (base == OPENROUTER_BASE_URL and configured.lower().startswith("https://")
                    and base_url_host_matches(configured, "openrouter.ai")):
                base = configured
            return entry.runtime_api_key, base
    # Mirrors may have their own credential. Never infer a native account from one.
    base_url, _, native, _ = _openrouter_endpoint("openrouter", model, None)
    name, key = _openrouter_env_binding(base_url) if native else ("", "")
    # Revalidate the source inference actually picked; never fall through to a
    # different account when the selected key survives only in a launch scope.
    if key and not current_env_binding(name, key):
        return None, base_url
    return key, base_url


def openrouter_usage_key(entry=None) -> str | None:
    return openrouter_usage_route(entry)[0]


def _resolve_openrouter_runtime(
    *, requested_provider: str, explicit_api_key: Optional[str] = None, explicit_base_url: Optional[str] = None
) -> dict[str, Any]:
    """Terminal resolver: OpenRouter, or a bare/aliased ``custom`` endpoint. base_url precedence:
    explicit > CUSTOM_BASE_URL > trusted ``model.base_url`` > OPENROUTER_BASE_URL > default.
    OPENAI_BASE_URL never picks the endpoint (config.yaml is the single source of truth for endpoint
    URLs); it is read only to keep an OPENAI_API_KEY bound to another host out of the OpenRouter
    fallback. OpenRouter contexts prefer OPENROUTER_API_KEY; custom endpoints never receive the
    OpenRouter key and only get env keys gated on their authoritative hosts."""
    rp = _rp()
    model_cfg = rp._get_model_config()
    cfg_base_url = model_cfg.get("base_url") if isinstance(model_cfg.get("base_url"), str) else ""
    cfg_api_key = next((v.strip() for v in (model_cfg.get("api_key"), model_cfg.get("api")) if isinstance(v, str) and v.strip()), "")
    requested_norm = (requested_provider or "").strip().lower()
    # Aliases resolving to "custom" (ollama, vllm, …) follow bare-custom trust + routing rules;
    # OpenRouter aliases ("or") normalize once here so endpoint trust and labeling agree.
    if requested_norm == "or":
        requested_norm = "openrouter"
    elif requested_norm and requested_norm != "custom" and rp._resolves_to_custom(requested_norm):
        requested_norm = "custom"
    base_url, use_config_base_url, is_openrouter_url, is_openrouter_context = _openrouter_endpoint(
        requested_norm, model_cfg, explicit_base_url,
    )
    # A ``providers:`` entry that owns the resolved URL and declares a credential supplies it: on a bare
    # ``custom`` route, and on an OpenRouter mirror off openrouter.ai (the built-in key is another account's).
    from hermes_cli.runtime_provider_custom import (_model_cfg_key_env_for, _owning_entry_credential,
                                                    _warn_model_key_withheld)
    owned_route = requested_norm == "custom" or (is_openrouter_context and not is_openrouter_url)
    declared, entry_key = _owning_entry_credential(rp, base_url) if owned_route else (False, "")
    if is_openrouter_context:
        # A bare ``custom`` block on a trusted openrouter.ai ``model.base_url`` whose same-URL entries are
        # other accounts gets no pool from them: it sends the key declared beside it (an unexpanded
        # ``${VAR}`` is none). Otherwise the env keys keep their documented precedence.
        own_block = requested_norm == "custom" and use_config_base_url and base_url == cfg_base_url.strip().rstrip("/") \
            and bare_custom_withheld(base_url, rp._FROZEN_RUNTIME_CONFIG.get())
        candidates = [explicit_api_key, *((cfg_api_key if "${" not in cfg_api_key else "",
                                          _model_cfg_key_env_for(model_cfg, base_url)) if own_block else ())]
        if not declared:  # an owning entry's declared credential replaces the implicit env keys
            candidates.append(_openrouter_env_key(base_url))
    else:
        # ``model.api_key`` and ``model.key_env`` back a trusted config base_url only; the key_env
        # rung is what a bare ``provider: custom`` block relies on (#67453). CUSTOM_BASE_URL
        # outranks that URL in ``base_url``, so the inline key also checks the URL it is sent to,
        # as _model_cfg_key_env_for does (#154435).
        cfg_key_url = cfg_base_url.strip().rstrip("/")
        candidates = [explicit_api_key, (cfg_api_key if use_config_base_url and base_url == cfg_key_url else ""),
                      (_model_cfg_key_env_for(model_cfg, base_url) if use_config_base_url else ""),
                      *([] if declared else rp._host_gated_env_key_candidates(base_url, ollama=True))]
    api_key = next((str(c or "").strip() for c in candidates if rp.has_usable_secret(c)), "") or entry_key
    source = "explicit" if (explicit_api_key or explicit_base_url) else "env/config"
    # A persisted api_mode belongs to the provider it was recorded for and never follows a switch
    # (``_configured_api_mode``): a config naming another provider (direct Anthropic's anthropic_messages)
    # must not pin this route's wire. Unset/``auto`` providers, OpenRouter's ``or`` alias and, on bare
    # custom, local-server aliases (ollama, vllm, …) keep their mode.
    route = "custom" if requested_norm == "custom" else "openrouter"
    cfg_provider = rp._cfg_provider(model_cfg)
    if cfg_provider not in ("auto", "or") and not (
        rp._provider_supports_explicit_api_mode(route, cfg_provider) or (route == "custom" and rp._resolves_to_custom(cfg_provider))
    ):
        model_cfg = {k: v for k, v in model_cfg.items() if k != "api_mode"}
    cfg_api_mode = rp._parse_api_mode(model_cfg.get("api_mode"))
    # Generic relays (auto-selected or overriding provider: openrouter via --base-url / CUSTOM_BASE_URL)
    # resolve as "custom" with credentials & api_mode unchanged so strict relays do not get cache_control.
    if requested_norm != "custom":
        _warn_model_key_withheld(model_cfg, base_url, api_key, use_config_base_url, is_openrouter_context)
        if is_openrouter_context:
            is_or_route = True
        else:
            from hermes_cli.route_identity import normalize_route_base_url
            env_or_url = get_secret_str("OPENROUTER_BASE_URL", "").strip()
            is_or_route = bool(env_or_url) and normalize_route_base_url(base_url) == normalize_route_base_url(env_or_url)
        return rp._runtime("openrouter" if is_or_route else "custom",
                           cfg_api_mode or rp._detect_api_mode_for_url(base_url) or "chat_completions", base_url,
                           api_key, source=source)
    # An explicit launch key is the operator's credential for this route and wins over the pool (R2-M1).
    if base_url and not rp.has_usable_secret(explicit_api_key):
        pool_result = rp._try_resolve_from_custom_pool(base_url, "custom", cfg_api_mode, provider_name=None)
        if pool_result:
            return pool_result
    _warn_model_key_withheld(model_cfg, base_url, api_key, use_config_base_url, is_openrouter_context)
    # Local no-auth servers get a placeholder key — the OpenAI SDK requires a non-empty string.
    if not api_key and not is_openrouter_url:
        api_key = "no-key-required"
    return rp._runtime("custom", rp._resolve_plain_custom_api_mode(model_cfg, base_url), base_url, api_key, source=source)


# ── AWS Bedrock ────────────────────────────────────────────────────────────────────────────


def _bedrock_endpoint(bedrock_cfg: Any, model: str) -> tuple[str, str]:
    """``(region, base_url)`` startup calls *model* at: ``bedrock.region`` in config.yaml → env → us-east-1 (the adapter's
    order), on Mantle for bare in-Region OpenAI ids and on bedrock-runtime for the rest."""
    from agent.bedrock_adapter import bedrock_openai_base_url, bedrock_openai_uses_mantle, resolve_bedrock_runtime_region
    region = resolve_bedrock_runtime_region({"bedrock": bedrock_cfg})
    return region, (bedrock_openai_base_url(region) if bedrock_openai_uses_mantle(model)
                    else f"https://bedrock-runtime.{region}.amazonaws.com")


def _resolve_bedrock_runtime(requested_provider: str, model_cfg: dict[str, Any], target_model: Optional[str]) -> dict[str, Any]:
    """AWS Bedrock with triple-path routing: bare in-Region OpenAI IDs → Bedrock Mantle's Responses
    endpoint (their ``us.``/``global.`` profile IDs are bedrock-runtime IDs and take Converse);
    Claude → AnthropicBedrock SDK (prompt caching, thinking budgets); others → Converse API.
    AWS_BEARER_TOKEN_BEDROCK auth is unsupported by AnthropicBedrock (SigV4 only), so bearer users
    go through Converse regardless of model."""
    from agent.bedrock_adapter import (bedrock_guardrail_config, bedrock_openai_uses_mantle, has_aws_credentials,
                                       is_anthropic_bedrock_model, resolve_aws_auth_env_var, resolve_bedrock_bearer_token)
    from hermes_cli.config import load_config  # direct (not the origin delegate), as before
    rp = _rp()
    # Explicitly selected bedrock trusts boto3's credential chain (IMDS, ECS/Lambda roles, SSO)
    # which the env-var check can't detect.
    is_explicit = requested_provider in {"bedrock", "aws", "aws-bedrock", "amazon-bedrock", "amazon"}
    if not is_explicit and not has_aws_credentials():
        raise rp.AuthError(
            "No AWS credentials found for Bedrock. Configure one of:\n"
            "  - AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY\n"
            "  - AWS_PROFILE (for SSO / named profiles)\n"
            "  - IAM instance role (EC2, ECS, Lambda)\n"
            "Or run 'aws configure' to set up credentials.",
            code="no_aws_credentials",
        )
    bedrock_cfg = load_config().get("bedrock", {})
    current_model = str(target_model or model_cfg.get("default") or "").strip()
    region, base_url = _bedrock_endpoint(bedrock_cfg, current_model)
    auth_source = resolve_aws_auth_env_var() or "aws-sdk-default-chain"
    guardrail_config = bedrock_guardrail_config({"bedrock": bedrock_cfg})
    # Scoped read, not os.environ: under multiplexing the process env holds the LAUNCH profile's
    # bearer, which must not steer a served profile's model routing (#132685).
    has_bearer_token = bool(resolve_bedrock_bearer_token())
    runtime = rp._runtime("bedrock", "bedrock_converse", base_url, "aws-sdk",
                          source=auth_source, region=region, requested_provider=requested_provider)
    if bedrock_openai_uses_mantle(current_model):
        bearer = resolve_bedrock_bearer_token()
        runtime.update(api_mode="codex_responses", api_key=bearer or "aws-sdk",
                       source="AWS_BEARER_TOKEN_BEDROCK" if bearer else auth_source, model=current_model, bedrock_openai=True)
    elif is_anthropic_bedrock_model(current_model) and not has_bearer_token:
        runtime.update(api_mode="anthropic_messages", bedrock_anthropic=True)
    if guardrail_config:
        runtime["guardrail_config"] = guardrail_config
    return runtime


# ── External-process (agent CLI over stdio, e.g. ACP) ──────────────────────────────────────


def _is_external_process_provider(provider: str) -> bool:
    """Keyed on the registered provider's auth_type (CLI registry first, then the profile registry
    so the check works before the CLI registry has been extended)."""
    name = (provider or "").strip().lower()
    if not name:
        return False
    try:
        pconfig = _rp().PROVIDER_REGISTRY.get(name)
        if pconfig is not None:
            return pconfig.auth_type == "external_process"
    except Exception:
        pass
    try:
        from providers import get_provider_profile

        profile = get_provider_profile(name)
    except Exception:
        return False
    return profile is not None and getattr(profile, "auth_type", "") == "external_process"


def _resolve_external_process_runtime(provider: str, requested_provider: str) -> dict[str, Any]:
    rp = _rp()
    # The pool's selection picks the login (credential_pool_strategies apply) and it rides as api_key; the pool, on that
    # row, rides along so a usage-limit error benches it and rotates to the next login.
    creds = rp.resolve_external_process_provider_credentials(provider, login="select")
    pooled = {"credential_pool": creds["credential_pool"]} if creds["credential_pool"] is not None else {}
    return rp._runtime(provider, "chat_completions", creds.get("base_url", "").rstrip("/"), creds.get("api_key", ""),
                       command=creds.get("command", ""), args=list(creds.get("args") or []),
                       source=creds.get("source", "process"), requested_provider=requested_provider, **pooled)


# ── Read-only endpoint preview ─────────────────────────────────────────────────────────────


def preview_base_url(requested: str, model: str, config: dict[str, Any]) -> str:
    """The endpoint :func:`~hermes_cli.runtime_provider.resolve_runtime_provider` picks for *requested* and *model*
    under *config*, or "" when that is not certain. Mints no token, picks no pool row and contacts no endpoint.

    A caller may send the user's key there. So this walks the ladder's rungs with their own URL rules, and answers
    only when every login the ladder could pick leads to the same endpoint.
    """
    rp = _rp()
    requested = (requested or "").strip().lower()
    if requested in ("", "auto", "moa", *rp._VERTEX_NAMES) or not model:
        return ""
    section = config.get("model")
    try:
        # With a model set, no rung asks a local server which one it has loaded.
        with rp.frozen_runtime_config({**config, "model": {**(section if isinstance(section, dict) else {}), "default": model}}):
            rp._raise_if_provider_disabled(requested)
            urls = _preview_candidates(rp, requested, model)
    except (rp.AuthError, OSError, ValueError):  # unreadable login store, malformed URL, unknown or disabled provider
        return ""
    return urls.pop() if len(urls) == 1 else ""


def own_endpoints(requested: str, model: str, config: dict[str, Any]) -> set[str]:
    """Every endpoint *requested* may run on now under *config*, to tell whether a URL is its own. Unlike
    :func:`preview_base_url` it names them all when more than one login could answer. Same promise: no token is
    minted or refreshed and no endpoint is contacted."""
    from agent.models_dev import cached_catalog_only
    rp, section = _rp(), config.get("model")
    try:
        with cached_catalog_only(), rp.frozen_runtime_config(
                {**config, "model": {**(section if isinstance(section, dict) else {}), "default": model or "m"}}):
            urls = _preview_candidates(rp, requested.strip().lower(), model or "m", stored_only=True)
            # The address saved for it in config.yaml stays its own while a ``*_BASE_URL`` variable outranks it.
            saved = rp._config_base_url_for_provider(rp._get_model_config(), requested.strip().lower())
            if "" in urls:
                urls |= _stored_endpoints(rp, requested)
            return (urls if rp._is_other_provider_inference_host(requested, saved) else urls | {saved}) - {""}
    except (rp.AuthError, OSError, ValueError):  # unreadable login store, malformed URL, unknown or disabled provider
        return set()


def _stored_endpoints(rp, requested: str) -> set[str]:
    """The endpoints of a provider whose key, account or region picks one, from what is already stored."""
    from agent.bedrock_adapter import resolve_bedrock_runtime_region
    from hermes_cli.auth_declared_providers import resolve_provider_base_url
    from hermes_cli.auth_zai_kimi import cached_zai_base_url
    from hermes_cli.config import get_env_value_prefer_dotenv

    route = rp.resolve_provider(requested)
    registered = rp.PROVIDER_REGISTRY.get(route)
    if registered is None:
        return set()
    if route == "bedrock":
        return {f"https://bedrock-runtime.{resolve_bedrock_runtime_region()}.amazonaws.com"}
    key = next((value for name in registered.api_key_env_vars if (value := get_env_value_prefer_dotenv(name))), "")
    default, env_url = registered.inference_base_url or "", rp.provider_env_base_url(registered)
    derived = (cached_zai_base_url(key, default) if route == "zai" and key and not env_url
               else resolve_provider_base_url(route, key, default, env_url, bundled_only=True))
    rows = [row.get("base_url") for row in rp.auth_mod.read_credential_pool(route) if isinstance(row, dict)]
    return {url for url in (derived, rp._config_base_url_for_provider(rp._get_model_config(), route), *rows) if url}


def _preview_candidates(rp, requested: str, model: str, *, stored_only: bool = False) -> set[str]:
    """Every endpoint a rung or login could give *requested*. "" stands for one that is not known here.
    *stored_only* leaves out the registry default when a stored login answers and no environment key or URL is set."""
    model_cfg = rp._get_model_config()
    # On this opt-in codex calls the endpoint in its own config, for its own providers and for named entries.
    codex = str(model_cfg.get("openai_runtime") or "").strip().lower() == "codex_app_server"
    if codex and requested in ("openai", "openai-codex"):
        return {""}
    if requested != "azure-foundry":  # that rung comes before the named entries
        if entry := rp._get_named_custom_provider(requested, resolve_credentials=False):
            named = rp._normalize_custom_provider_name(requested) != "custom"  # codex has no id for a bare `custom`
            return {""} if codex and named else _preview_named(rp, requested, model, entry)
        if requested in rp._LLAMACPP_ALIASES:
            return {""}  # the managed server
        expanded, direct = rp.expand_direct_api_alias(requested, None)
        if direct:
            return {direct.rstrip("/")}
        requested = expanded or requested
    route = rp.resolve_provider(requested)
    if codex and route == "openai-codex":
        return {""}
    if route == "custom":
        url, configured, *_ = _openrouter_endpoint(route, model_cfg, None)
        known = configured or get_secret_str("CUSTOM_BASE_URL", "").strip()
        # A login stored for the bare `custom` route answers before the endpoint above, at its own URL.
        rows = [row for row in rp.auth_mod.read_credential_pool(route) if isinstance(row, dict)]
        return {rp._runtime(route, "", url, "")["base_url"] if known else "",
                *(_preview_login(rp, route, model, model_cfg, row) for row in rows)}
    if route == "openrouter":
        # The key's own address: the configured one, else the variable's. Never CUSTOM_BASE_URL, another endpoint's.
        fallback = (rp._config_base_url_for_provider(model_cfg, route) or get_secret_str("OPENROUTER_BASE_URL", "").strip()
                    or OPENROUTER_BASE_URL).rstrip("/") if stored_only else _openrouter_endpoint(requested, model_cfg, None)[0]
        pooled = rp._openrouter_should_use_pool(requested, model_cfg, None, None)
        return {fallback} | (_preview_logins(rp, route, model, model_cfg, "", stored_only) if pooled else set())
    if route == "bedrock":
        return _preview_bedrock(rp, model)
    registered = rp.PROVIDER_REGISTRY.get(route)
    if registered is None:
        return {""}
    env_url = (rp._qwen_base_url() if route == "qwen-oauth" else rp.provider_env_base_url(registered)).rstrip("/")
    default = (registered.inference_base_url or "").rstrip("/")
    saved = rp._config_base_url_for_provider(model_cfg, route)
    if _derives_endpoint(route, bool(saved), bool(env_url)):
        return {""}
    if requested == "azure-foundry":  # its rung reads no login
        return {_preview_login(rp, route, model, model_cfg, {"base_url": env_url})}
    urls = _preview_logins(rp, route, model, model_cfg, env_url, stored_only)
    host = base_url_hostname(saved)
    # A URL left over from another provider. xai-oauth is not judged: its rung only takes xAI's own hosts.
    leftover = (route != "xai-oauth" and host != base_url_hostname(default) and host in map(base_url_hostname, urls)
                and rp._is_other_provider_inference_host(route, saved))
    return {""} if leftover else urls


def _preview_named(rp, requested: str, model: str, entry: dict[str, Any]) -> set[str]:
    """A ``providers:`` entry's endpoint. OpenCode moves ``/v1`` by model, but only off the credential-pool path."""
    from hermes_cli.models import normalize_opencode_base_url, opencode_model_api_mode
    from hermes_cli.runtime_provider_custom import _opencode_family_for_custom

    url = rp._runtime("custom", "", str(entry["base_url"]).rstrip("/"), "")["base_url"]
    family = _opencode_family_for_custom(requested, url)
    if family is None or entry.get("api_mode"):
        return {url}
    return {url, *(normalize_opencode_base_url(family, opencode_model_api_mode(family, name), url)
                   for name in (model, str(entry.get("model") or "")) if name)}


def _preview_bedrock(rp, model: str) -> set[str]:
    from agent.bedrock_adapter import bedrock_openai_base_url, bedrock_openai_uses_mantle, resolve_bedrock_runtime_region

    if not bedrock_openai_uses_mantle(model) or rp.auth_mod.read_credential_pool("bedrock"):
        return {""}
    return {bedrock_openai_base_url(resolve_bedrock_runtime_region())}


def _derives_endpoint(route: str, saved: bool, from_env: bool) -> bool:
    """Whether *route*'s profile picks its endpoint from the key. A *saved* URL replaces only the registry default,
    so it does not settle the endpoint of a provider whose pool rows are seeded with the one their key gives. A URL
    *from_env* does, unless the profile seeds its own rows: it may give each one an endpoint of its account."""
    from agent.credential_pool.seeding import _ENV_SEED_PROFILE_BASE_URL
    from providers import get_provider_profile
    from providers.base import ProviderProfile

    kind = type(get_provider_profile(route) or ProviderProfile(route))
    if kind.seed_pool_credentials is not ProviderProfile.seed_pool_credentials:
        return True
    if from_env:
        return False
    return route in _ENV_SEED_PROFILE_BASE_URL if saved else kind.runtime_base_url is not ProviderProfile.runtime_base_url


def _preview_logins(rp, route: str, model: str, model_cfg: dict[str, Any], env_url: str, stored_only: bool = False) -> set[str]:
    """The endpoint of *route*'s environment key, of each stored pool row and of its sign-in."""
    logins = [{"base_url": env_url, "source": "env:"}]
    logins += [row for row in rp.auth_mod.read_credential_pool(route) if isinstance(row, dict)]
    state = rp.auth_mod.get_provider_auth_state(route) or {}
    if own := state.get("inference_base_url") or state.get("base_url"):
        logins.append({"base_url": own, "inference_base_url": own})
    names = registered.api_key_env_vars if (registered := rp.PROVIDER_REGISTRY.get(route)) else ("OPENROUTER_API_KEY",)
    if stored_only and not env_url and len(logins) > 1 and not any(get_secret_str(name, "") for name in names):
        del logins[0]
    return {_preview_login(rp, route, model, model_cfg, login) for login in logins}


def _preview_login(rp, route: str, model: str, model_cfg: dict[str, Any], login: dict[str, Any]) -> str:
    from agent.credential_pool import PooledCredential

    return _login_url(rp, route, model, model_cfg, PooledCredential.from_dict(route, login))


def _login_url(rp, route: str, model: str, model_cfg: dict[str, Any], entry: Any) -> str:
    """The URL half of ``_resolve_runtime_from_pool_entry`` for one stored login."""
    api_mode, url = rp._pool_entry_mode_and_url(route, entry, model_cfg, model, rp._pool_entry_base_url(entry).rstrip("/"))
    return str(rp._runtime(route, api_mode, rp._finalize_base_url(route, api_mode, url), "")["base_url"] or "").rstrip("/")


def _stored_rows(route: str, model: Optional[str] = None) -> list[Any]:
    """*route*'s eligible pool rows, highest priority first, as a start would hydrate them but in memory only: none is
    saved, probed, refreshed or counted. Empty for a profile that seeds its own rows: it may validate or exchange keys
    over the network."""
    from agent.credential_pool import PooledCredential
    from agent.credential_pool.seeding import _profile_seeds_pool, hydrate_pool_rows
    from agent.credential_pool_selection import eligible_pool_entries, rows_for_publisher
    from hermes_cli.config_store import without_config_backups

    if _profile_seeds_pool(route):
        return []
    rows = [row for row in _rp().auth_mod.read_credential_pool(route) if isinstance(row, dict)]
    entries = [PooledCredential.from_dict(route, row) for row in rows]
    with without_config_backups():
        hydrate_pool_rows(route, entries, {entry.id for entry in entries}, offline=True)
    entries = rows_for_publisher(route, sorted(entries, key=lambda entry: entry.priority))
    return eligible_pool_entries(entries, model=model or None)


def stored_pool(route: str) -> Any:
    """``load_pool`` for :func:`runtime_provider.stored_logins_only`, never saved. Empty unless every login a turn may
    pick can go out as it is: a sign-in needs a recorded expiry that has not passed."""
    from agent.credential_pool import AUTH_TYPE_OAUTH, CredentialPool
    from agent.credential_pool.pool import oauth_entry_needs_refresh

    rp = _rp()

    def ready(entry: Any) -> bool:
        if route == "nous":
            return rp._nous_entry_key_usable(entry, rp._nous_min_key_ttl())
        if entry.auth_type == AUTH_TYPE_OAUTH:
            expires = (entry.expires_at_ms or 0) / 1000 or rp.auth_mod._decode_jwt_claims(entry.access_token).get("exp")
            if not isinstance(expires, (int, float)) or expires <= time.time() or oauth_entry_needs_refresh(route, entry):
                return False
        return rp.has_usable_secret(rp._pool_entry_api_key(entry))
    rows = _stored_rows(route)
    return CredentialPool(route, rows if all(map(ready, rows)) else [])


def pickable_login_urls(rp, route: str, model: Optional[str], model_cfg: dict[str, Any]) -> set[Optional[str]]:
    """The endpoints of the stored logins ``_resolve_from_pool`` may pick for *route* now; empty when it can pick none, and
    None among them for a login with a placeholder key, which startup picks and then leaves for the configured URL.
    Under ``fill_first`` that is one login. The other strategies move on with every start, the one that made a running
    child included, so any eligible login counts. The rows are the ones startup hydrates (``hydrate_pool_rows``), made in
    memory only: none is saved, probed, refreshed or counted. A login whose saved URL cannot be read is skipped, and so
    is a due one the pick passes over because it cannot be refreshed."""
    from agent.credential_pool import STRATEGY_FILL_FIRST, get_pool_strategy
    from agent.credential_pool.pool import pick_skips_unrefreshable

    try:
        eligible = [entry for entry in _stored_rows(route, model) if not pick_skips_unrefreshable(route, entry)]
    except Exception as exc:  # health: allow BLE001 -- startup goes on without a pool it cannot load (_optional_runtime_pool)
        logger.debug("Stored %s logins unreadable: %s", route, type(exc).__name__)
        return set()
    if get_pool_strategy(route) == STRATEGY_FILL_FIRST:
        eligible = eligible[:1]
    effective_model = rp._effective_model(model_cfg, model)
    urls: set[Optional[str]] = set()
    for entry in eligible:
        if not rp.has_usable_secret(rp._pool_entry_api_key(entry)):
            urls.add(None)
            continue
        try:
            urls.add(_login_url(rp, route, effective_model, model_cfg, entry))
        except (AttributeError, TypeError, ValueError) as exc:  # a hand-edited base_url startup cannot use either
            logger.debug("Stored %s login %s has an unusable URL: %s", route, entry.id, type(exc).__name__)
    return urls
