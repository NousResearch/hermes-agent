"""Model providers and the pooled logins of an external CLI. Return a ModelProvider from plugin.model_provider."""

import importlib
from typing import TYPE_CHECKING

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
    "ApiEndpoint",
    "ClientFactory",
    "ClientOptions",
    "ExternalLogin",
    "ExternalLogins",
    "ExternalProcess",
    "LoginState",
    "ModelProvider",
    "ProcessClient",
]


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
