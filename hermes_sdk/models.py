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
from typing import TYPE_CHECKING, Literal, NotRequired, Protocol, TypedDict, cast

if TYPE_CHECKING:
    import httpx

    from agent.bounded_response import read_streaming_error_body
    from agent.credential_pool.logins import ExternalLogin, ExternalLogins, LoginState
    from agent.fast_mode import parse_exact_service_tier
    from agent.prompt_cache_scope import is_sibling_cache_scope
    from agent.reasoning_effort import clamp_effort
    from agent.retry_utils import parse_retry_after_seconds
    from agent.secret_scope import UnscopedSecretError
    from agent.usage_pricing import format_cost_label
    from hermes_cli.auth import default_httpx_verify
    from hermes_cli.auth_constants import AuthError
    from hermes_cli.plugin_sdk.services import ModelHost
    from hermes_cli.auth_oauth_pkce_plugin import (
        DEFAULT_OAUTH_TIMEOUT_SECONDS,
        POOL_SOURCE,
        OAuthLoginCancelled,
        OAuthPKCEConfig,
        login,
        start_pkce_session,
    )
    from hermes_constants import parse_reasoning_effort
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
    from tools.schema_sanitizer import normalize_type_array, strip_nullable_unions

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
    "OwnedExternalLogins",
    "OwnedLogin",
    "OwnedLogins",
    "ProcessClient",
    "ProviderRow",
    "ReasoningEffort",
    "RequestContext",
    "UnscopedSecretError",
    "UsageCost",
    "UsageWindow",
    "clamp_effort",
    "default_httpx_verify",
    "format_cost_label",
    "is_sibling_cache_scope",
    "login",
    "make_user_dir",
    "normalize_type_array",
    "parse_exact_service_tier",
    "parse_reasoning_effort",
    "parse_retry_after_seconds",
    "provider_http_client",
    "read_streaming_error_body",
    "start_pkce_session",
    "strip_nullable_unions",
]

ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra", "persistent"]
"""Every reasoning level Hermes accepts in config and routes, weakest first. `ModelFacts.efforts` lists
the ones a model takes; `clamp_effort` maps a level onto the ones an endpoint accepts."""


@dataclass(frozen=True, slots=True)
class ProviderRow:
    """A model provider the profile can use now: Hermes' own or a plugin's with credentials present, or
    a custom endpoint (`custom` True, `base_url` set without credentials, query or fragment).

    `sign_in` is True for a provider reached through an account sign-in (OAuth) instead of an API key;
    `anthropic` takes either and is False. `model_count` is how many models Hermes lists for it.
    """

    id: str
    label: str
    custom: bool = False
    base_url: str = ""
    sign_in: bool = False
    model_count: int = 0


@dataclass(frozen=True, slots=True)
class ModelRoute:
    """The provider and model the profile's conversations use, as config.yaml has them now.

    `base_url` is the endpoint Hermes calls for them, without credentials, query or fragment. It is empty
    when Hermes cannot name it for certain: `auto`, a provider without an HTTP endpoint, or one whose
    endpoint depends on the sign-in or key. Do not send a key to a guess instead.
    """

    provider: str
    model: str
    base_url: str = ""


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

    `unavailable_reason` names why no limits could be read for a signed-in account. `model_shares` pairs a
    model with its share of the usage so far: parts of one allowance, not limits per model.
    """

    provider: str
    title: str
    fetched_at: float
    plan: str = ""
    windows: tuple[UsageWindow, ...] = ()
    details: tuple[str, ...] = ()
    unavailable_reason: str = ""
    model_shares: tuple[tuple[str, float], ...] = ()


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

    def providers(
        self, *, current_provider: str = "", current_model: str = "", current_base_url: str = "",
    ) -> tuple[ProviderRow, ...]:
        """The providers `hermes model` offers in this profile.

        A picker for another route than the main one passes that route as `current_*`, so its endpoint and
        model are listed too. An empty value keeps the profile's own, but `model.base_url` is never paired with
        another provider: `custom` without a URL is the custom endpoint the profile configures, if any. Hermes
        never calls `current_base_url`: an endpoint the profile does not configure lists only `current_model`.
        """
        ...

    def models(self, provider: str, *, current_model: str = "", current_base_url: str = "") -> tuple[str, ...]:
        """The models Hermes lists for *provider* (the catalog's, or the endpoint's when it lists them).

        `current_model` and `current_base_url` describe a route on *provider* that is not the main one. Hermes
        never calls `current_base_url`.
        """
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

    def service_tier(self, provider: str, model: str, tier: str, *, base_url: str | None = None) -> str | None:
        """The speed tier *tier* names (`normal`, `fast` or `ultrafast`) if *model* on *provider* offers it.

        None when the route does not offer it; `ValueError` for a word that is no tier. A provider may still
        refuse `ultrafast` to an account without it. `base_url` is the endpoint of a route that names its own;
        *provider* may then be empty.
        """
        ...

    def daybreak_offered(self, provider: str, model: str, *, base_url: str | None = None) -> bool:
        """Whether a delegation route on *provider* and *model* may set `daybreak`: the ChatGPT/Codex subscription,
        when the signed-in account's Codex catalog lists OpenAI Daybreak for the model.

        Any plugin may ask, about the profile it runs in. False when the catalog cannot be read. Hermes checks
        again when the subagent starts, and then also that the chat is the owner's own.
        """
        ...

    def route(self) -> ModelRoute:
        """The profile's main provider and model."""
        ...

    def alias(self, name: str) -> ModelRoute | None:
        """What the `model_aliases` entry *name* runs on now (any letter case), or None when there is no such entry.

        `provider` is `custom` for an entry with its own endpoint. The answer never includes the entry's key: a
        delegation route that should follow the entry returns `{"model_alias": name}`, and Hermes adds the key.
        """
        ...

    def account_usage(self, provider: str) -> AccountUsage | None:
        """Read *provider*'s account limits with the profile's sign-in, without refreshing or rotating it.

        None when the provider reports no limits or no sign-in is present.
        """
        ...


@dataclass(frozen=True, slots=True)
class OwnedLogin:
    """One pooled login of a provider this package published. It never carries a token."""

    id: str
    label: str
    kind: str
    state: "LoginState"
    """`active` for the login Hermes would use next. `rate_limited` for any login resting until `reset_at`."""
    reset_at: float | None
    """When a resting login returns to rotation (epoch seconds)."""
    login_dir: str = ""
    subject: str = ""
    """The account ID passed to `add`, or found under a `subject_extra_keys` name. Empty when there is none."""
    inherited: bool = False
    """The default profile's login, which this profile uses but cannot change."""
    limit_bench: bool = False
    """The login rests because the provider answered 429, not because it refused the sign-in."""


@dataclass(frozen=True, slots=True)
class OwnedLogins:
    """The pooled logins of a provider this package published, from `ModelServices.logins`.

    Every call answers for the profile being served and checks again that the package may use them.

    `refresh_credential` may read logins, but a call that changes one raises `RuntimeError` there: Hermes holds
    the login store until it has saved the refreshed login. Report a dead login by raising `AuthError` with
    `relogin_required=True`.
    """

    provider: str
    _host: "ModelHost" = field(repr=False)
    _subject_extra_keys: tuple[str, ...] = field(default=(), repr=False)

    def _ask(self, operation: str, **arguments: object) -> object:
        return self._host.logins(self.provider, operation, {
            **arguments, "subject_extra_keys": self._subject_extra_keys})

    def logins(self) -> tuple[OwnedLogin, ...]:
        """Every login in rotation order. It refreshes no token."""
        return cast("tuple[OwnedLogin, ...]", self._ask("logins"))

    def add(self, reference: str, *, label: str, kind: str = "", login_dir: str = "", priority: int | None = None,
            refresh_token: str = "", expires_at: float | None = None, subject: str = "") -> OwnedLogin:
        """Save a sign-in in the serving profile. `priority` sets its place in the rotation, from 0.

        For an OAuth provider *reference* is the access token, `expires_at` is in epoch seconds, and this
        profile's own login with the same `subject` is replaced. For an external CLI *reference* is what its
        client gets as `api_key`: a token, or a name for the folder in `login_dir`.

        A named profile with a login of its own no longer uses the default profile's.
        """
        return cast(OwnedLogin, self._ask(
            "add", reference=reference, label=label, kind=kind, login_dir=login_dir, priority=priority,
            refresh_token=refresh_token, expires_at=expires_at, subject=subject))

    def remove(self, login_id: str) -> bool:
        """Delete a login. `False` when this profile has none of its own with that ID."""
        return bool(self._ask("remove", login_id=login_id))

    def find_reference(self, reference: str) -> OwnedLogin | None:
        """The login stored with exactly this reference, to refuse a duplicate."""
        return cast("OwnedLogin | None", self._ask("find_reference", reference=reference))

    def sign_out(self, login_id: str, message: str) -> bool:
        """Take a login out of rotation until it is reinstated. `False` when this profile has none of its
        own with that ID."""
        return bool(self._ask("sign_out", login_id=login_id, message=message))

    def reinstate(self, login_id: str) -> bool:
        """Return a login to rotation. `False` when this profile has none of its own with that ID."""
        return bool(self._ask("reinstate", login_id=login_id))


@dataclass(frozen=True, slots=True)
class OwnedExternalLogins(OwnedLogins):
    """The pooled logins of an `ExternalProcess` provider, from `ModelServices.external_logins`.

    A reference can be a token. Give it to the CLI and nothing else.
    """

    def current(self) -> tuple[OwnedLogin, str] | None:
        """The login Hermes would use next and its reference, or `None` when none is usable. Nothing is
        counted or rotated. `None` too when that login is not a CLI login this package may use."""
        return cast("tuple[OwnedLogin, str] | None", self._ask("current"))

    def reference(self, login_id: str) -> str | None:
        """The reference stored for a login, or `None` when the ID is unknown or the login holds an OAuth token
        or API key instead."""
        return cast("str | None", self._ask("reference", login_id=login_id))

    def record_login_dir(self, login_id: str, login_dir: str) -> bool:
        """Save the CLI's config folder for a login. `False` when the ID is unknown."""
        return bool(self._ask("record_login_dir", login_id=login_id, login_dir=login_dir))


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
        "UnscopedSecretError": "agent.secret_scope",
        "clamp_effort": "agent.reasoning_effort",
        "default_httpx_verify": "hermes_cli.auth",
        "format_cost_label": "agent.usage_pricing",
        "is_sibling_cache_scope": "agent.prompt_cache_scope",
        "login": pkce,
        "make_user_dir": "hermes_dir_acl",
        "normalize_type_array": "tools.schema_sanitizer",
        "parse_exact_service_tier": "agent.fast_mode",
        "parse_reasoning_effort": "hermes_constants",
        "parse_retry_after_seconds": "agent.retry_utils",
        "read_streaming_error_body": "agent.bounded_response",
        "start_pkce_session": pkce,
        "strip_nullable_unions": "tools.schema_sanitizer",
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
