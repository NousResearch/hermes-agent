"""Model providers, the pooled logins of an external CLI, and what Hermes knows about models.

Return a ModelProvider from plugin.model_provider. Its hooks price a call (`CallUsage` to
`UsageCost`), report the account's limits (`AccountUsage`) and add fields to a request
(`RequestContext`). Read the profile's providers, models, account limits and main route through
`services.models`. The sign-in, effort and HTTP helpers a provider package shares with Hermes load on
first use.
"""

import importlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, NotRequired, Protocol, TypedDict

if TYPE_CHECKING:
    import httpx

    from agent.bounded_response import read_streaming_error_body
    from agent.credential_pool.logins import ExternalLogin, ExternalLogins, LoginState
    from agent.reasoning_effort import clamp_effort
    from agent.retry_utils import parse_retry_after_seconds
    from hermes_cli.auth import default_httpx_verify
    from hermes_cli.auth_constants import AuthError
    from hermes_cli.auth_oauth_pkce_plugin import (
        DEFAULT_OAUTH_TIMEOUT_SECONDS,
        POOL_SOURCE,
        OAuthLoginCancelled,
        OAuthPKCEConfig,
        login,
        start_pkce_session,
    )
    from hermes_dir_acl import make_user_dir
    from providers.model import (
        AcpOptions,
        ApiEndpoint,
        AsyncCompletions,
        ClientFactory,
        ClientOptions,
        Completions,
        ExternalProcess,
        ModelProvider,
        ProcessClient,
    )

__all__ = [
    "DEFAULT_OAUTH_TIMEOUT_SECONDS",
    "POOL_SOURCE",
    "AccountUsage",
    "AcpOptions",
    "ApiEndpoint",
    "AsyncCompletions",
    "AuthError",
    "CallUsage",
    "ClientFactory",
    "ClientOptions",
    "Completions",
    "CostBreakdown",
    "ExternalLogin",
    "ExternalLogins",
    "ExternalProcess",
    "LoginState",
    "ModelFacts",
    "ModelProvider",
    "ModelRoute",
    "OAuthLoginCancelled",
    "OAuthPKCEConfig",
    "ProcessClient",
    "ProviderRow",
    "ReasoningEffort",
    "RequestContext",
    "UsageCost",
    "UsageWindow",
    "clamp_effort",
    "default_httpx_verify",
    "login",
    "make_user_dir",
    "parse_retry_after_seconds",
    "provider_http_client",
    "read_streaming_error_body",
    "start_pkce_session",
]

ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra", "persistent"]
"""Every reasoning level Hermes accepts in config and routes, weakest first. `ModelFacts.efforts` lists
the ones a model takes; `clamp_effort` maps a level onto the ones an endpoint accepts."""


@dataclass(frozen=True, slots=True)
class ProviderRow:
    """A model provider the profile can use now: Hermes' own or a plugin's with credentials present, or
    a custom endpoint (`custom` True, `base_url` set without credentials, query or fragment)."""

    id: str
    label: str
    custom: bool = False
    base_url: str = ""


@dataclass(frozen=True, slots=True)
class ModelRoute:
    """The provider and model the profile's conversations use, as config.yaml has them now."""

    provider: str
    model: str


@dataclass(frozen=True, slots=True)
class UsageWindow:
    """One limit of a provider account. `scope` `model` caps one model family, never the account."""

    label: str
    used_percent: float | None = None
    reset_at: float | None = None
    """When the window resets (epoch seconds), if the provider says."""
    detail: str = ""
    scope: Literal["account", "model"] = "account"


@dataclass(frozen=True, slots=True)
class AccountUsage:
    """A provider account's limits as its usage endpoint reports them, without credentials or the raw reply.

    `unavailable_reason` names why no limits could be read for a signed-in account.
    """

    provider: str
    title: str
    fetched_at: float
    plan: str = ""
    windows: tuple[UsageWindow, ...] = ()
    details: tuple[str, ...] = ()
    unavailable_reason: str = ""


class CostBreakdown(TypedDict, total=False):
    """What each kind of token cost in US dollars, for the kinds the call used.

    Reasoning tokens are billed as `output`. `request` is a flat fee per call.
    """

    input: float
    output: float
    cache_read: float
    cache_write: float
    request: float


class UsageCost(TypedDict):
    """The price of one model call: Hermes' own, or the one a `ModelProvider.usage_cost` hook returns.

    `amount_usd` is None when the price is unknown; `included` is a subscription route with no
    per-call invoice. `label` is the text Hermes shows (`~$0.0046`, `included`, `n/a`). `notes` say
    what the amount is not (`not subscription invoice`). `breakdown` adds up to `amount_usd` when Hermes
    priced the call by token kind; it is absent when only a total, or no price,
    is known.
    """

    amount_usd: float | None
    status: Literal["actual", "estimated", "included", "unknown"]
    label: str
    notes: NotRequired[tuple[str, ...]]
    breakdown: NotRequired[CostBreakdown]


@dataclass(frozen=True, slots=True)
class CallUsage:
    """The tokens one model call used, as Hermes counted them for pricing.

    `input_tokens` excludes cached reads and writes. `reported` is the usage object the provider's
    reply carried, as plain data (a client may add its own fields there, such as a native cost).
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    reported: Mapping[str, object] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True, slots=True)
class RequestContext:
    """The request a `ModelProvider.request_options` hook adds fields to.

    `effort` is the reasoning level asked for (`none` when reasoning is off, None when unset), as
    configured. `auxiliary` is a side task (titles, compression summaries) rather than the
    conversation; `delegated_child` is a subagent's turn, sharing its parent's prompt cache.
    """

    model: str
    effort: str | None = None
    auxiliary: bool = False
    delegated_child: bool = False


class ModelFacts(Protocol):
    """What Hermes knows about models in this profile, for a plugin's own pickers and checks.

    Every answer is read now and never includes a credential.
    """

    def providers(self) -> tuple[ProviderRow, ...]:
        """The providers `hermes model` offers in this profile."""
        ...

    def models(self, provider: str) -> tuple[str, ...]:
        """The models Hermes lists for *provider* (the catalog's, or the endpoint's when it lists them)."""
        ...

    def efforts(self, provider: str, model: str) -> tuple[str, ...]:
        """The reasoning levels *model* takes on *provider* (empty: none, or unknown)."""
        ...

    def known(self, provider: str) -> bool:
        """Whether *provider* names a provider or custom endpoint Hermes can resolve."""
        ...

    def normalize_provider(self, name: str) -> str:
        """The provider id Hermes uses for *name* (`claude` is `anthropic`); a name without an alias is lowercased.

        A custom endpoint the profile configures under *name* keeps that name.
        """
        ...

    def service_tier(self, provider: str, model: str, tier: str) -> str | None:
        """The speed tier *tier* names (`normal`, `fast` or `ultrafast`) if *model* on *provider* offers it.

        None when the route does not offer it; `ValueError` for a word that is no tier. A provider may still
        refuse `ultrafast` to an account without it.
        """
        ...

    def route(self) -> ModelRoute:
        """The profile's main provider and model."""
        ...

    def account_usage(self, provider: str) -> AccountUsage | None:
        """Read *provider*'s account limits with the profile's sign-in, without refreshing or rotating it.

        None when the provider reports no limits or no sign-in is present.
        """
        ...


def provider_http_client(base_url: str) -> "httpx.Client":
    """A new HTTP client for a provider endpoint, with the proxy and TLS settings Hermes' own calls use.

    Applies the `ssl_ca_cert` and `ssl_verify` of the custom provider configured at *base_url*. It has no
    read timeout, for streamed replies; pass `timeout=` to a request that needs one. Close it after use.
    """
    import httpx

    from agent.model_metadata_http import resolve_verify
    from agent.process_bootstrap import build_keepalive_http_client

    verify = resolve_verify(base_url)
    if client := build_keepalive_http_client(base_url, verify=verify):
        return client
    timeout = httpx.Timeout(connect=15.0, read=None, write=15.0, pool=10.0)  # as the shared builder sets it
    return httpx.Client(verify=verify, timeout=timeout)


def _exports() -> dict[str, str]:
    logins = "agent.credential_pool.logins"
    pkce = "hermes_cli.auth_oauth_pkce_plugin"
    return {
        "DEFAULT_OAUTH_TIMEOUT_SECONDS": pkce,
        "POOL_SOURCE": pkce,
        "AcpOptions": "providers.model",
        "ApiEndpoint": "providers.model",
        "AsyncCompletions": "providers.model",
        "AuthError": "hermes_cli.auth_constants",
        "ClientFactory": "providers.model",
        "ClientOptions": "providers.model",
        "Completions": "providers.model",
        "ExternalLogin": logins,
        "ExternalLogins": logins,
        "ExternalProcess": "providers.model",
        "LoginState": logins,
        "ModelProvider": "providers.model",
        "OAuthLoginCancelled": pkce,
        "OAuthPKCEConfig": pkce,
        "ProcessClient": "providers.model",
        "clamp_effort": "agent.reasoning_effort",
        "default_httpx_verify": "hermes_cli.auth",
        "login": pkce,
        "make_user_dir": "hermes_dir_acl",
        "parse_retry_after_seconds": "agent.retry_utils",
        "read_streaming_error_body": "agent.bounded_response",
        "start_pkce_session": pkce,
    }


def __getattr__(name: str) -> object:
    module_name = _exports().get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
