"""`services.models.endpoint`: a provider's endpoint and request headers, for a plugin that sends its own calls.

The one SDK answer that carries a model credential. Only a bundled, verified or official plugin whose manifest
lists the provider under `requires_model_endpoints` gets it. The credential never enters a log line or an
error: a failure reaches the plugin as text, without the exception whose frames hold tokens.
"""

import logging
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, cast, get_args
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from hermes_cli.plugins_context import PluginContext
    from hermes_sdk.models import EndpointApiMode, ModelEndpoint, SignInKind

logger = logging.getLogger(__name__)

MODEL_ENDPOINT_RULE = ("model provider credentials are handed only to plugins bundled with Hermes or installed from "
                       "the Hermes plugin catalog at tier verified or official")
ANY_PROVIDER = "*"
# Names that pick a provider instead of being one, so no declaration or log line could say whose key was used.
_NOT_A_PROVIDER = frozenset({"", "auto", "moa", ANY_PROVIDER})


def _uses_custom_endpoint(provider: str) -> bool:
    """Whether *provider* is a local server name (`ollama`, `vllm`) with no route of its own in the bound profile.
    Hermes then resolves it to the user's `custom` endpoint, whatever server that is."""
    from hermes_cli.config import load_config_readonly
    from hermes_cli.models_detect import _is_custom_alias
    from hermes_cli.runtime_provider_custom import _get_named_custom_provider

    from .facts import _is_main_route, _main_model

    if not _is_custom_alias(provider):
        return False
    config = load_config_readonly() or {}
    return not (_get_named_custom_provider(provider, config=config, resolve_credentials=False)
                or _is_main_route(provider, _main_model(config)))


def require_access(ctx: "PluginContext", provider: str, normalize: Callable[[str], str]) -> None:
    """`PermissionError` unless *ctx*'s plugin may have *provider*'s credential. Call it in the owning profile."""
    from hermes_cli.plugins_cmd_catalog import login_backend_provenance_error

    if refusal := login_backend_provenance_error(ctx.manifest, rule=MODEL_ENDPOINT_RULE):
        raise PermissionError(refusal)
    declared = [name.lower() for name in ctx.manifest.requires_model_endpoints]
    if ANY_PROVIDER in declared:
        return
    if _uses_custom_endpoint(provider):
        if "custom" in declared:
            return
        raise PermissionError(
            f"Plugin '{ctx.plugin_id}' must list 'custom' under `requires_model_endpoints` in plugin.yaml: "
            f"{provider!r} has no endpoint of its own in this profile, so Hermes would use the custom one")
    if provider in declared:
        return
    # Local server names (`ollama`, `vllm`) all normalize to `custom`, yet each is an endpoint of its own.
    canonical = normalize(provider)
    if canonical == "custom" or canonical not in map(normalize, declared):
        raise PermissionError(
            f"Plugin '{ctx.plugin_id}' must list {provider!r} under `requires_model_endpoints` in plugin.yaml")


def _account(asked: str, runtime: Mapping[str, Any], normalize: Callable[[str], str]) -> str:
    """The provider whose credential *runtime* holds. The resolver may answer *asked* with another one's: the
    variables CUSTOM_BASE_URL and OPENROUTER_BASE_URL move a route, and a missing endpoint falls back to OpenRouter."""
    from hermes_cli.auth import looks_like_openrouter_key
    from hermes_cli.config import load_config_readonly
    from hermes_cli.runtime_provider import _same_registered_provider
    from hermes_cli.runtime_provider_backends import _openrouter_env_binding
    from hermes_cli.runtime_provider_custom import _get_named_custom_provider, expand_direct_api_alias
    from utils import base_url_host_matches, base_url_origin

    from .facts import _is_main_route, _main_model

    if runtime.get("source") == "local-runtime":  # Hermes' own llama.cpp server, which only its names resolve to
        return asked
    used, url = str(runtime.get("provider") or "").strip().lower(), str(runtime.get("base_url") or "")
    config = load_config_readonly() or {}
    if used == "custom" and _get_named_custom_provider(asked, config=config, resolve_credentials=False):
        return asked
    if used == "openrouter" or (used == "custom" and base_url_host_matches(url, "openrouter.ai")):
        variable, key = _openrouter_env_binding(url)
        if key and key == runtime["api_key"]:
            return "openai-api" if variable == "OPENAI_API_KEY" and not looks_like_openrouter_key(key) else "openrouter"
    if used != "custom":
        same = normalize(asked) == normalize(used) or _same_registered_provider(asked, used)
        return asked if same else used
    if expand_direct_api_alias(asked, None)[0] != asked:  # `openai`, which Hermes runs as a custom endpoint
        return asked
    main = _main_model(config)
    own = _is_main_route(asked, main) and base_url_origin(str(main.get("base_url") or "")) == base_url_origin(url)
    return asked if own else "custom"


def _require_account(ctx: "PluginContext", asked: str, account: str, normalize: Callable[[str], str]) -> None:
    """`PermissionError` when *asked* resolved to the credential of an *account* the plugin does not list."""
    declared = {name.lower() for name in ctx.manifest.requires_model_endpoints}
    if account == asked or declared & {ANY_PROVIDER, account}:
        return
    canonical = normalize(account)
    if canonical != "custom" and canonical in map(normalize, declared):
        return
    if account == "openai-api" and "openai" in declared:
        return
    raise PermissionError(f"Plugin '{ctx.plugin_id}' must list {account!r} under `requires_model_endpoints` in "
                          f"plugin.yaml: in this profile {asked!r} uses that provider's credential")


def _failure(exc: Exception) -> str:
    """What the user can act on. An unexpected exception may quote a request, so only its type is named."""
    from agent.redact import redact_for_egress
    from hermes_cli.auth_constants import AuthError
    from hermes_cli.runtime_provider import format_runtime_provider_error

    if isinstance(exc, (AuthError, ValueError)):
        return redact_for_egress(format_runtime_provider_error(exc), urls=True) or type(exc).__name__
    return type(exc).__name__


def _runtime(provider: str, model: str) -> tuple[dict[str, Any], str]:
    """The live runtime with its key as text, or `({}, why it failed)`. Refreshes a sign-in like any Hermes call.
    `minted` tells a key made per request from a stored one."""
    from hermes_cli.runtime_provider import resolve_runtime_provider

    try:
        runtime = resolve_runtime_provider(requested=provider, target_model=model)
        key = runtime.get("api_key")
        if callable(key):  # `key_cmd` and cloud sign-ins mint a token per request
            key = key()
    except Exception as exc:  # health: allow BLE001 -- the caller raises plain text, without the frames holding tokens
        return {}, _failure(exc)
    return {**runtime, "api_key": str(key or "").strip(), "minted": callable(runtime.get("api_key"))}, ""


def _sign_in_kind(runtime: Mapping[str, Any], key: str) -> "SignInKind":
    from agent.anthropic_credentials import anthropic_route_is_oauth
    from hermes_cli.auth_plugin_providers import registry_lookup

    provider = str(runtime.get("provider") or "")
    if not key:
        return "none"
    if anthropic_route_is_oauth(runtime.get("base_url"), key, provider=provider):
        return "claude_subscription"
    if runtime.get("auth_mode") == "entra_id" or runtime.get("source") == "vertex-oauth":
        return "oauth"
    pool = runtime.get("credential_pool")
    if pool is not None:  # a provider with a sign-in can also hold plain API keys
        used = pool.entry_id_for_api_key(key)
        kinds = {entry.auth_type for entry in pool.entries() if entry.id == used}
        if kinds:
            return "api_key" if kinds == {"api_key"} else "oauth"
    registered = registry_lookup(provider)
    return "oauth" if registered is not None and registered.auth_type.startswith("oauth") else "api_key"


def _anthropic_headers(key: str, base_url: str, provider: str, *, minted: bool) -> dict[str, str]:
    from agent import anthropic_adapter as adapter
    from agent.anthropic_credentials import is_native_anthropic_host

    style = adapter._auth_style(key, base_url, base_url, provider)
    if minted and style != "oauth" and not is_native_anthropic_host(base_url):
        style = "bearer"  # as the client's request hook sends a minted key
    credential = {"Authorization": f"Bearer {key}"} if style in ("bearer", "oauth") else {"x-api-key": key}
    return {**(credential if key else {}), **adapter.route_headers(style, base_url, base_url)}


def _headers(runtime: Mapping[str, Any], key: str, base_url: str) -> dict[str, str]:
    """What Hermes' own client sends on this route: the credential, the provider's headers, then the user's."""
    from agent.anthropic_adapter import merge_extra_headers
    from agent.auxiliary_client import _endpoint_default_headers
    from agent.codex_headers import apply_required_codex_headers
    from agent.custom_entry_pool import custom_header_name
    from agent.header_merge import merge_headers_ci
    from hermes_cli.config import get_custom_provider_extra_headers

    provider = str(runtime.get("provider") or "")
    configured = str(runtime.get("base_url") or "")  # as the user's entry spells it
    extra = get_custom_provider_extra_headers(configured, provider_name=custom_header_name(
        provider, str(runtime.get("requested_provider") or ""), configured, key))
    if runtime.get("api_mode") == "anthropic_messages":
        minted = bool(runtime.get("minted"))
        if minted:  # the client's request hook drops configured credentials for the minted one
            extra = {name: value for name, value in extra.items()
                     if name.lower() not in ("authorization", "api-key", "x-api-key")}
        return merge_extra_headers(_anthropic_headers(key, base_url, provider, minted=minted), extra)
    client = {"default_headers": merge_headers_ci(
        {"Authorization": f"Bearer {key}"} if key else None,
        _endpoint_default_headers(configured, provider, xai=True), extra)}
    apply_required_codex_headers(client, access_token=key, base_url=configured)
    return client["default_headers"]


def _endpoint(provider: str, model: str, runtime: Mapping[str, Any]) -> "ModelEndpoint":
    """What the plugin gets of *runtime*, *provider*'s for *model*. The caller checked access."""
    from agent.anthropic_adapter import _base_client_kwargs
    from agent.auxiliary_client import _extract_url_query_params
    from agent.image_routing import _lookup_supports_vision
    from hermes_cli.auth_constants import LMSTUDIO_NOAUTH_PLACEHOLDER
    from hermes_cli.config import load_config_readonly
    from hermes_cli.runtime_provider_missing_key import NO_KEY_PLACEHOLDER
    from hermes_sdk.models import EndpointApiMode, ModelEndpoint

    api_mode, base_url = str(runtime.get("api_mode") or ""), str(runtime.get("base_url") or "").strip()
    if api_mode not in get_args(EndpointApiMode):
        raise ValueError(f"Model provider {provider!r} uses the {api_mode or 'unknown'} API for {model!r}, "
                         f"not one of: {', '.join(get_args(EndpointApiMode))}")
    if urlsplit(base_url).scheme not in ("http", "https"):
        raise ValueError(f"Model provider {provider!r} has no HTTP endpoint")
    key = str(runtime["api_key"])
    if key == "aws-sdk":
        raise ValueError(f"Model provider {provider!r} signs each request, so it has no reusable headers")
    if not key:
        raise LookupError(f"Model provider {provider!r} has no API key or sign-in in this profile")
    if key in (NO_KEY_PLACEHOLDER, LMSTUDIO_NOAUTH_PLACEHOLDER):
        key = ""
    # The plugin appends a path to the address, so what the user wrote after `?` travels in `query`.
    url, query = base_url.partition("?")[0].rstrip("/"), _extract_url_query_params(base_url)[1] or {}
    if api_mode == "anthropic_messages":
        url, options = _base_client_kwargs(url, None)
        query = {**options.get("default_query", {}), **query}
    return ModelEndpoint(
        base_url=url, api_mode=cast("EndpointApiMode", api_mode), headers=_headers(runtime, key, url),
        sign_in_kind=_sign_in_kind(runtime, key), query=query,
        accepts_images=_lookup_supports_vision(
            provider, model, load_config_readonly() or {}, requested_provider=provider))


def plugin_endpoint(ctx: "PluginContext", provider: str, model: str, normalize: Callable[[str], str]) -> "ModelEndpoint":
    """Check *ctx*'s plugin, resolve, and log the hand-over. The caller bound the owning profile and its secrets."""
    from hermes_cli.runtime_provider import live_runtime_config

    asked, model = provider.strip().lower(), model.strip()
    if asked in _NOT_A_PROVIDER or not model:
        raise ValueError("Name one model provider and a model")
    # All of it on the live config: a turn's frozen one would pair the live key with the headers of an old account.
    with live_runtime_config():
        require_access(ctx, asked, normalize)
        runtime, failure = _runtime(asked, model)
        if failure:
            raise LookupError(f"Model provider {asked!r} cannot be used now: {failure}")
        account = _account(asked, runtime, normalize)
        _require_account(ctx, asked, account, normalize)
        found = _endpoint(asked, model, runtime)
    logger.info("Plugin %s was handed the endpoint and credential of model provider %r (asked for %r)",
                ctx.plugin_id, account, asked)
    return found
