"""Model declarations lower into the registry's native profile before discovery captures them."""

import inspect
import math
from argparse import Namespace
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Protocol, TypedDict, TypeVar, Unpack, cast

from providers.base import ProviderProfile, check_default_timeouts

if TYPE_CHECKING:
    from agent.account_usage import AccountUsageSnapshot
    from agent.credential_pool.logins import ExternalLogins
    from agent.usage_pricing import CanonicalUsage, CostResult
    from hermes_sdk.models import AccountUsage, CallUsage, RequestContext, UsageCost

_Profile = TypeVar("_Profile", bound=ProviderProfile)

@dataclass(frozen=True, slots=True)
class ApiEndpoint:
    """An OpenAI-compatible endpoint. The host resolves credentials from the named keys."""

    base_url: str
    env_vars: tuple[str, ...]


class Completions(Protocol):
    """``client.chat.completions`` of a process client. ``create(stream=True)`` returns an iterator of chunks."""

    def create(self, **kwargs: object) -> object:
        """Send one chat completion request."""
        ...


class AsyncCompletions(Completions, Protocol):
    """Completions that serve both kinds of caller: Hermes calls ``create`` from synchronous code and awaits
    ``acreate`` from asynchronous code, so neither has to inspect its caller. ``acreate(stream=True)``
    returns an async iterator of chunks.

    Only an ``async def acreate`` opts in; a synchronous one is refused when the client is built. A client
    without ``acreate`` reaches Hermes unchanged. Under ``plugins.isolation: host`` a client factory is
    refused, since a live client cannot cross the plugin host.
    """

    async def acreate(self, **kwargs: object) -> object:
        """Send one chat completion request without blocking the event loop."""
        ...


class Chat(Protocol):
    @property
    def completions(self) -> Completions: ...


class ProcessClient(Protocol):
    """The client an `ExternalProcess` factory returns."""

    @property
    def chat(self) -> Chat:
        """The object that holds `completions`."""
        ...

    def close(self) -> None:
        """Release the client's process and connections."""
        ...


class ClientOptions(TypedDict, total=False):
    """Keyword arguments Hermes can pass to a client factory."""

    api_key: str | None
    base_url: str | None
    default_headers: dict[str, str] | None
    command: str | None
    args: list[str] | None
    acp_command: str | None
    acp_args: list[str] | None
    acp_cwd: str | None
    env: dict[str, str]


EnvBuilder = Callable[[tuple[str, ...]], dict[str, str]]


class ClientFactory(Protocol):
    """Builds a `ProcessClient` for an `ExternalProcess`."""

    def __call__(self, **kwargs: Unpack[ClientOptions]) -> ProcessClient:
        """Build a client. Hermes supplies only the options that apply."""
        ...


@dataclass(frozen=True, slots=True)
class AcpOptions:
    """Options for the host's Agent Client Protocol subprocess.

    `env` supplies literal, non-secret settings. Use ExternalProcess.keep_env for declared
    values from the serving profile. False `select_model` leaves the CLI on its own model.
    `timeout` caps a completion, including the ACP handshake, in seconds.
    """

    env: Mapping[str, str] = field(default_factory=dict)
    select_model: bool = True
    timeout: float | None = None

    def __post_init__(self) -> None:
        if self.timeout is not None and (not math.isfinite(self.timeout) or self.timeout <= 0):
            raise ValueError("An ACP timeout must be finite and positive")


@dataclass(frozen=True, slots=True)
class ExternalProcess:
    """A CLI transport. Command and argument overrides are resolved by the host at launch.

    The client factory receives `env`: the serving profile's environment with Hermes' secrets removed.
    Names in `keep_env` carry that profile's own values. Each must
    be declared in `requires_env` or `optional_env`.
    """

    command: str
    args: tuple[str, ...] = ()
    command_env_vars: tuple[str, ...] = ()
    args_env_var: str = ""
    login_args: tuple[str, ...] = ()
    login_dir_env_var: str = ""
    auth_handler: Callable[[str, Namespace], bool] | None = None
    client: ClientFactory | None = None
    keep_env: tuple[str, ...] = ()
    acp: AcpOptions | None = None

    def __post_init__(self) -> None:
        if self.acp is not None and self.client is not None:
            raise ValueError("ACP options require the built-in client")
        if not self.command.strip():
            raise ValueError("An external process needs a command")
        if self.login_dir_env_var and self.client is None:
            raise ValueError("Multiple accounts require an account-aware client factory")
        if self.login_dir_env_var and not (self.login_args and self.auth_handler):
            raise ValueError("Multiple accounts require login_args and an auth_handler")


@dataclass(frozen=True, slots=True)
class ModelProvider:
    """A model provider. The optional hooks run in the plugin's process with plain data only.

    `usage_cost(model, usage)` prices one call; None leaves the price to Hermes. `account_usage(options)`
    reads the account's limits for `/usage` with the route's `api_key` and `base_url`. `request_options(request)`
    returns fields to add to each request: the endpoint's JSON body for an `ApiEndpoint`, the client's
    `create()` keywords for an `ExternalProcess`. A provider with `request_options` sends reasoning itself.

    `request_timeout_seconds` and `stale_timeout_seconds` are defaults for a provider that is slow by design. The
    user's `providers.<name>` settings of the same names win.
    """

    name: str
    transport: ApiEndpoint | ExternalProcess
    aliases: tuple[str, ...] = ()
    display_name: str = ""
    models: tuple[str, ...] = ()
    supports_streaming: bool | None = None
    usage_cost: "Callable[[str, CallUsage], UsageCost | None] | None" = None
    account_usage: "Callable[[ClientOptions], AccountUsage | None] | None" = None
    request_options: "Callable[[RequestContext], Mapping[str, object]] | None" = None
    request_timeout_seconds: float | None = None
    stale_timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        check_default_timeouts(request_timeout_seconds=self.request_timeout_seconds,
                               stale_timeout_seconds=self.stale_timeout_seconds)

    def register(self) -> None:
        """Register in the current discovery scope, including isolated profile capture."""
        from providers import register_provider

        register_provider(self.profile())

    def profile(self) -> ProviderProfile:
        """The native registry profile this declaration describes. Registers nothing."""
        spec = self.transport
        if isinstance(spec, ApiEndpoint):
            profile = self._hooked(ProviderProfile)(name=self.name, base_url=spec.base_url, env_vars=spec.env_vars)
        else:
            profile = (self._hooked(ProviderProfile)(name=self.name, use_builtin_acp=True) if spec.client is None
                       else self._hooked(_ProcessProfile)(self.name, spec.client, spec.keep_env))
            profile.base_url = f"acp://{self.name}"
            profile.auth_type = "external_process"
            # A bare CLI keeps the built-in client's own environment policy.
            if spec.client is None and (spec.acp is not None or spec.keep_env):
                profile.acp_options = spec.acp or AcpOptions()
                profile.acp_keep_env = spec.keep_env
            profile.process_command = spec.command
            profile.process_args = spec.args
            profile.process_command_env_vars = spec.command_env_vars
            profile.process_args_env_var = spec.args_env_var
            profile.login_args = spec.login_args
            profile.login_dir_env_var = spec.login_dir_env_var
            profile.auth_handler = spec.auth_handler
            profile.supports_health_check = profile.supports_model_listing = False
        profile.aliases = self.aliases
        profile.display_name = self.display_name
        profile.fallback_models = self.models
        profile.supports_streaming = self.supports_streaming
        profile.request_timeout_seconds = self.request_timeout_seconds
        profile.stale_timeout_seconds = self.stale_timeout_seconds
        return profile

    def _hooked(self, base: type[_Profile]) -> type[_Profile]:
        """*base* overriding only the profile methods whose hook is declared: Hermes treats an
        overridden method as the provider's own (a usage fetch, reasoning sent by the provider)."""
        namespace: dict[str, Any] = {}
        if (price := self.usage_cost) is not None:
            def get_usage_cost(profile: ProviderProfile, model: str, usage: "CanonicalUsage") -> "CostResult | None":
                cost = price(model, call_usage(usage))
                return None if cost is None else cost_result(cost)
            namespace["get_usage_cost"] = get_usage_cost
        if (limits := self.account_usage) is not None:
            def fetch_account_usage(
                profile: ProviderProfile, *, base_url: str | None = None, api_key: str | None = None,
            ) -> "AccountUsageSnapshot | None":
                usage = limits({"api_key": api_key, "base_url": base_url})
                return None if usage is None else usage_snapshot(profile.name, usage)
            namespace["fetch_account_usage"] = fetch_account_usage
        if (options := self.request_options) is not None:
            process = isinstance(self.transport, ExternalProcess)

            def build_api_kwargs_extras(
                profile: ProviderProfile, *, reasoning_config: dict | None = None, **context: Any,
            ) -> tuple[dict[str, Any], dict[str, Any]]:
                fields = options(request_context(reasoning_config, context))
                if not isinstance(fields, Mapping):
                    raise TypeError(f"Expected request fields, got {type(fields).__name__}")
                added = {str(key): value for key, value in fields.items()}
                return ({}, added) if process else (added, {})
            namespace["build_api_kwargs_extras"] = build_api_kwargs_extras
        return cast("type[_Profile]", type(base.__name__, (base,), namespace)) if namespace else base

    def logins(self) -> "ExternalLogins":
        """Manage the external CLI's account metadata in the active Hermes profile."""
        from agent.credential_pool.logins import ExternalLogins

        if not isinstance(self.transport, ExternalProcess):
            raise ValueError("Only external-process providers have CLI logins")
        if self.transport.client is None:
            raise ValueError("Pooled logins require an account-aware client factory")
        return ExternalLogins(self.name)


class _ProcessProfile(ProviderProfile):
    def __init__(self, name: str, client: ClientFactory, keep_env: tuple[str, ...]) -> None:
        super().__init__(name=name)
        self._client = client
        self._keep_env = keep_env
        self._process_env: EnvBuilder = _undeclared_env

    def create_client(self, **client_kwargs: Unpack[ClientOptions]) -> ProcessClient:
        from hermes_cli.plugins_dispatch import PluginDispatchMixin

        # A factory written before `env` existed, or one that cannot say, keeps its own environment policy.
        if PluginDispatchMixin._hook_callback_kwargs(self._client, {"env": None}, on_uninspectable_all=False):
            client_kwargs["env"] = self._process_env(self._keep_env)
        client = self._client(**client_kwargs)
        acreate = getattr(getattr(getattr(client, "chat", None), "completions", None), "acreate", None)
        if acreate is None:
            return client
        if not inspect.iscoroutinefunction(acreate):
            raise TypeError(f"{self.name}: chat.completions.acreate must be an async def")
        return SelectingClient(client)


class AsyncSelectingClient:
    """The awaiting face of a :class:`SelectingClient`: ``await chat.completions.create(...)`` runs the
    plugin's ``acreate``."""

    def __init__(self, client: "SelectingClient") -> None:
        self._client = client
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=client.acreate))

    def close(self) -> None:
        self._client.close()

    def __getattr__(self, name: str) -> object:
        return getattr(self._client, name)


class SelectingClient:
    """A process client whose completions declare ``acreate``. Synchronous callers reach the plugin's
    ``create``; the auxiliary router builds :class:`AsyncSelectingClient` for awaiting callers. Every
    other attribute (``cancel``, ``base_url``, capability flags) is the plugin client's own."""

    HERMES_ASYNC_CLIENT = AsyncSelectingClient

    def __init__(self, client: ProcessClient) -> None:
        self._client = client

    @property
    def chat(self) -> Chat:
        return self._client.chat

    def acreate(self, **kwargs: object) -> Awaitable[object]:
        completions = cast(AsyncCompletions, self._client.chat.completions)
        return completions.acreate(**kwargs)

    def close(self) -> None:
        self._client.close()

    def __getattr__(self, name: str) -> object:
        return getattr(self._client, name)


def acp_environment(profile: ProviderProfile) -> dict[str, str]:
    """Resolve the serving profile at spawn, not when a cached client was constructed."""
    from hermes_cli.plugin_sdk.model_host import NETWORK_ENV
    from terminal_backends.local import _scrub_credentials

    options = profile.acp_options
    if options is None:
        raise ValueError("No ACP settings for this provider")
    additions = _scrub_credentials(dict(options.env), inherit_credentials=False)
    if additions != options.env:
        raise ValueError("Use keep_env instead of embedding credential variables in ACP settings")
    env = (profile._acp_env or _undeclared_env)(tuple(profile.acp_keep_env))
    # Unless kept by name, an inherited proxy, CA or locale value yields to the provider's, in either spelling.
    replaceable = set(NETWORK_ENV) - set(profile.acp_keep_env)
    replaced = {name.upper() for name in additions}
    env = {name: value for name, value in env.items() if name not in replaceable or name.upper() not in replaced}
    if additions.keys() & env.keys():
        raise ValueError("ACP settings cannot override the profile environment")
    return {**env, **additions}


def _undeclared_env(keep: tuple[str, ...]) -> dict[str, str]:
    from hermes_cli.plugin_sdk.services import process_env

    return process_env(keep, None)


def bind_process_env(profile: ProviderProfile, build: EnvBuilder) -> None:
    """Build the `env` a declared CLI client receives with *build*, which knows the package's declarations."""
    if isinstance(profile, _ProcessProfile):
        profile._process_env = build
    elif profile.acp_options is not None:
        profile._acp_env = build


def call_usage(usage: "CanonicalUsage") -> "CallUsage":
    """Hermes' counted usage as the plain record a pricing hook reads."""
    from types import MappingProxyType

    from hermes_sdk.models import CallUsage

    reported = usage.raw_usage if isinstance(usage.raw_usage, Mapping) else {}
    return CallUsage(
        usage.input_tokens, usage.output_tokens, usage.cache_read_tokens, usage.cache_write_tokens,
        usage.reasoning_tokens, MappingProxyType({str(key): value for key, value in reported.items()}),
    )


def cost_result(cost: "UsageCost") -> "CostResult":
    """A pricing hook's answer as the price Hermes records; an amount is the provider's own figure."""
    from decimal import Decimal

    from agent.usage_pricing import CostResult
    from hermes_sdk.models import CostBreakdown

    if not isinstance(cost, Mapping):
        raise TypeError(f"Expected UsageCost, got {type(cost).__name__}")
    status, amount = cost["status"], cost["amount_usd"]
    if status not in ("actual", "estimated", "included", "unknown"):
        raise ValueError(f"Unknown cost status: {status!r}")
    if amount is not None and (isinstance(amount, bool) or not isinstance(amount, (int, float))):
        raise TypeError("UsageCost amount_usd must be a number or None")
    if amount is not None and (amount < 0 or not Decimal(str(amount)).is_finite()):
        return CostResult(amount_usd=None, status="unknown", source="none", label="n/a")
    priced = amount is not None and status in ("actual", "estimated")
    breakdown = cost.get("breakdown") or {}
    if unknown := set(breakdown) - CostBreakdown.__annotations__.keys():
        raise ValueError(f"Unknown cost breakdown: {sorted(map(str, unknown))}")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < math.inf
           for value in breakdown.values()):
        raise TypeError("UsageCost breakdown amounts must be finite numbers of dollars")
    return CostResult(
        amount_usd=None if amount is None else Decimal(str(amount)), status=status,
        source="provider_cost_api" if priced else "none", label=str(cost["label"]),
        notes=tuple(str(note) for note in cost.get("notes", ())),
        breakdown=tuple((kind, Decimal(str(value))) for kind, value in breakdown.items()),
    )


def usage_snapshot(provider: str, usage: "AccountUsage") -> "AccountUsageSnapshot":
    """An account-usage hook's answer as the snapshot `/usage` renders for *provider*."""
    from datetime import UTC, datetime

    from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow
    from hermes_sdk.models import AccountUsage

    if not isinstance(usage, AccountUsage):
        raise TypeError(f"Expected AccountUsage, got {type(usage).__name__}")
    windows = tuple(
        AccountUsageWindow(
            label=window.label, used_percent=window.used_percent,
            reset_at=None if window.reset_at is None else datetime.fromtimestamp(window.reset_at, UTC),
            detail=window.detail or None, scope=window.scope,
        )
        for window in usage.windows
    )
    return AccountUsageSnapshot(
        provider=provider, source=f"plugin:{provider}", fetched_at=datetime.fromtimestamp(usage.fetched_at, UTC),
        title=usage.title, plan=usage.plan or None, windows=windows, details=tuple(usage.details),
        unavailable_reason=usage.unavailable_reason or None,
        model_shares=tuple((str(model), float(share)) for model, share in usage.model_shares),
    )


def request_context(reasoning_config: Mapping[str, object] | None, context: Mapping[str, object]) -> "RequestContext":
    """The request `build_api_kwargs_extras` describes. Only the conversation's own requests carry a
    session id; a delegated child's carry its parent's sibling cache scope."""
    from agent.prompt_cache_scope import is_sibling_cache_scope
    from hermes_sdk.models import RequestContext

    effort: str | None = None
    if isinstance(reasoning_config, Mapping):
        level = reasoning_config.get("effort")
        effort = "none" if reasoning_config.get("enabled") is False else level if isinstance(level, str) else None
    return RequestContext(
        model=str(context.get("model") or ""), effort=effort, auxiliary="session_id" not in context,
        delegated_child=is_sibling_cache_scope(context.get("cache_scope_id")),
    )
