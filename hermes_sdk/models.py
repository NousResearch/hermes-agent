"""Model providers, the pooled logins of an external CLI, and what Hermes knows about models.

Return a ModelProvider from plugin.model_provider. Its hooks price a call (`CallUsage` to
`UsageCost`), report the account's limits (`AccountUsage`) and add fields to a request
(`RequestContext`). Read the profile's providers, models, account limits and main route through
`services.models`.
"""

import importlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, NotRequired, Protocol, TypedDict

if TYPE_CHECKING:
    from agent.credential_pool.logins import ExternalLogin, ExternalLogins, LoginState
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
    "AccountUsage",
    "AcpOptions",
    "ApiEndpoint",
    "AsyncCompletions",
    "CallUsage",
    "ClientFactory",
    "ClientOptions",
    "Completions",
    "ExternalLogin",
    "ExternalLogins",
    "ExternalProcess",
    "LoginState",
    "ModelFacts",
    "ModelProvider",
    "ModelRoute",
    "ProcessClient",
    "ProviderRow",
    "RequestContext",
    "UsageCost",
    "UsageWindow",
]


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


class UsageCost(TypedDict):
    """The price of one model call: Hermes' own, or the one a `ModelProvider.usage_cost` hook returns.

    `amount_usd` is None when the price is unknown; `included` is a subscription route with no
    per-call invoice. `label` is the text Hermes shows (`~$0.0046`, `included`, `n/a`). `notes` say
    what the amount is not (`not subscription invoice`).
    """

    amount_usd: float | None
    status: Literal["actual", "estimated", "included", "unknown"]
    label: str
    notes: NotRequired[tuple[str, ...]]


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

    def route(self) -> ModelRoute:
        """The profile's main provider and model."""
        ...

    def account_usage(self, provider: str) -> AccountUsage | None:
        """Read *provider*'s account limits with the profile's sign-in, without refreshing or rotating it.

        None when the provider reports no limits or no sign-in is present.
        """
        ...


def _exports() -> dict[str, str]:
    logins = "agent.credential_pool.logins"
    return {
        "AcpOptions": "providers.model",
        "ApiEndpoint": "providers.model",
        "AsyncCompletions": "providers.model",
        "ClientFactory": "providers.model",
        "ClientOptions": "providers.model",
        "Completions": "providers.model",
        "ExternalLogin": logins,
        "ExternalLogins": logins,
        "ExternalProcess": "providers.model",
        "LoginState": logins,
        "ModelProvider": "providers.model",
        "ProcessClient": "providers.model",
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
