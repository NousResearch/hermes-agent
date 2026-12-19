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
        if self.login_dir_env_var and self.client is None:
            raise ValueError("Multiple accounts require an account-aware client factory")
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

        register_provider(self.profile())

    def profile(self) -> ProviderProfile:
        """The native registry profile this declaration describes. Registers nothing."""
        spec = self.transport
        if isinstance(spec, ApiEndpoint):
            profile = ProviderProfile(name=self.name, base_url=spec.base_url, env_vars=spec.env_vars)
        else:
            profile = (ProviderProfile(name=self.name, use_builtin_acp=True) if spec.client is None
                       else _ProcessProfile(self.name, spec.client))
            profile.base_url = f"acp://{self.name}"
            profile.auth_type = "external_process"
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
        return profile

    def logins(self) -> "ExternalLogins":
        """Manage the external CLI's account metadata in the active Hermes profile."""
        from agent.credential_pool.logins import ExternalLogins

        if not isinstance(self.transport, ExternalProcess):
            raise ValueError("Only external-process providers have CLI logins")
        if self.transport.client is None:
            raise ValueError("Pooled logins require an account-aware client factory")
        return ExternalLogins(self.name)


class _ProcessProfile(ProviderProfile):
    def __init__(self, name: str, client: ClientFactory) -> None:
        super().__init__(name=name)
        self._client = client

    def create_client(self, **client_kwargs: Unpack[ClientOptions]) -> ProcessClient:
        return self._client(**client_kwargs)
