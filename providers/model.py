"""Model declarations lower into the registry's native profile before discovery captures them."""

from argparse import Namespace
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, TypedDict, Unpack

from providers.base import ProviderProfile

if TYPE_CHECKING:
    from agent.credential_pool.logins import ExternalLogins


@dataclass(frozen=True, slots=True)
class ApiEndpoint:
    """An OpenAI-compatible endpoint. The host resolves credentials from the named keys."""

    base_url: str
    env_vars: tuple[str, ...]


class Completions(Protocol):
    def create(self, **kwargs: object) -> object: ...


class Chat(Protocol):
    @property
    def completions(self) -> Completions: ...


class ProcessClient(Protocol):
    @property
    def chat(self) -> Chat: ...

    def close(self) -> None: ...


class ClientOptions(TypedDict, total=False):
    api_key: str | None
    base_url: str | None
    default_headers: dict[str, str] | None
    command: str | None
    args: list[str] | None
    acp_command: str | None
    acp_args: list[str] | None
    acp_cwd: str | None


class ClientFactory(Protocol):
    def __call__(self, **kwargs: Unpack[ClientOptions]) -> ProcessClient: ...


@dataclass(frozen=True, slots=True)
class ExternalProcess:
    """A CLI transport. Command and argument overrides are resolved by the host at launch."""

    command: str
    args: tuple[str, ...] = ()
    command_env_vars: tuple[str, ...] = ()
    args_env_var: str = ""
    login_args: tuple[str, ...] = ()
    login_dir_env_var: str = ""
    auth_handler: Callable[[str, Namespace], bool] | None = None
    client: ClientFactory | None = None

    def __post_init__(self) -> None:
        if not self.command.strip():
            raise ValueError("An external process needs a command")
        if self.login_dir_env_var and not (self.login_args and self.auth_handler):
            raise ValueError("Multiple accounts require login_args and an auth_handler")


@dataclass(frozen=True, slots=True)
class ModelProvider:
    name: str
    transport: ApiEndpoint | ExternalProcess
    aliases: tuple[str, ...] = ()
    display_name: str = ""
    models: tuple[str, ...] = ()
    supports_streaming: bool | None = None

    def register(self) -> None:
        """Register in the current discovery scope, including isolated profile capture."""
        from providers import register_provider

        spec = self.transport
        if isinstance(spec, ApiEndpoint):
            profile = ProviderProfile(name=self.name, base_url=spec.base_url, env_vars=spec.env_vars)
        else:
            profile = _ProcessProfile(self.name, spec)
        profile.aliases = self.aliases
        profile.display_name = self.display_name
        profile.fallback_models = self.models
        profile.supports_streaming = self.supports_streaming
        register_provider(profile)

    def logins(self) -> "ExternalLogins":
        """Manage the external CLI's account metadata in the active Hermes profile."""
        from agent.credential_pool.logins import ExternalLogins

        if not isinstance(self.transport, ExternalProcess):
            raise ValueError("Only external-process providers have CLI logins")
        return ExternalLogins(self.name)


class _ProcessProfile(ProviderProfile):
    def __init__(self, name: str, process: ExternalProcess) -> None:
        super().__init__(
            name=name, base_url=f"acp://{name}", auth_type="external_process",
            process_command=process.command, process_args=process.args,
            process_command_env_vars=process.command_env_vars, process_args_env_var=process.args_env_var,
            login_args=process.login_args, login_dir_env_var=process.login_dir_env_var,
            auth_handler=process.auth_handler, supports_health_check=False, supports_model_listing=False,
        )
        self._process = process

    def create_client(self, **client_kwargs: Unpack[ClientOptions]) -> ProcessClient:
        if self._process.client is not None:
            return self._process.client(**client_kwargs)
        from agent.acp_client import ACPClient

        if not client_kwargs.get("command"):
            client_kwargs["command"] = self._process.command
        if client_kwargs.get("args") is None:
            client_kwargs["args"] = list(self._process.args)
        return ACPClient(**client_kwargs)
