"""Model providers, the pooled logins of an external CLI, and what Hermes knows about models.

Return a ModelProvider from plugin.model_provider. Read the profile's providers, models,
account limits and main route through `services.models`.
"""

import importlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict

if TYPE_CHECKING:
    from agent.credential_pool.logins import ExternalLogin, ExternalLogins, LoginState
    from providers.model import (
        ApiEndpoint,
        ClientFactory,
        ClientOptions,
        ExternalProcess,
        ModelProvider,
        ProcessClient,
    )

__all__ = [
    "AccountUsage",
    "ApiEndpoint",
    "ClientFactory",
    "ClientOptions",
    "ExternalLogin",
    "ExternalLogins",
    "ExternalProcess",
    "LoginState",
    "ModelFacts",
    "ModelProvider",
    "ModelRoute",
    "ProcessClient",
    "ProviderRow",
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
    """Hermes' price for one model call, from the same pricing as `/usage`.

    `amount_usd` is None when the price is unknown; `included` is a subscription route with no
    per-call invoice. `label` is the text Hermes shows (`~$0.0046`, `included`, `n/a`).
    """

    amount_usd: float | None
    status: Literal["actual", "estimated", "included", "unknown"]
    label: str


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
        "ApiEndpoint": "providers.model",
        "ClientFactory": "providers.model",
        "ClientOptions": "providers.model",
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
