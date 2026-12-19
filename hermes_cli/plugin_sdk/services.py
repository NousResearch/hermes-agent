"""Profile-scoped service implementations and conversion of host RPC results."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar
from urllib.parse import unquote

if TYPE_CHECKING:
    from hermes_cli.plugins_manifest import PluginManifest
    from hermes_sdk import NavigationDecision, OAuthResponse, OAuthStatus, Services
    from .activation import Registrar


class HostPolicy:
    """Host-only operations. RPC carries plain decisions, never a matcher or config tree."""

    def __init__(self, home: Callable[[], Path]) -> None:
        self._home = home

    def version(self) -> str:
        from hermes_cli.version_info import get_version_info

        return get_version_info().base_version

    def is_managed(self, key: str) -> bool:
        from hermes_cli.managed_scope import managed_config_keys

        if not all(key.split(".")):
            raise ValueError("Expected a dotted configuration key")
        return any(
            key == pin or key.startswith(pin + ".") or pin.startswith(key + ".")
            for pin in managed_config_keys()
        )

    def redact_registered(self, text: str) -> str:
        from agent.redact import redact_registered_vault_values
        from hermes_cli.plugins_loader import _plugin_home_scope

        with _plugin_home_scope(self._home()):
            return redact_registered_vault_values(text)

    def cache_path(self, path: str) -> str:
        from hermes_cli.plugins_loader import _plugin_home_scope
        from terminal_backends.credential_files import to_agent_visible_cache_path

        with _plugin_home_scope(self._home()):
            translated = to_agent_visible_cache_path(path)
            if translated is None:
                raise ValueError("No agent-visible cache path")
            return translated

    def check_read(self, path: str | Path) -> str | None:
        from agent.file_safety import get_read_block_error
        from hermes_cli.plugins_loader import _plugin_home_scope

        with _plugin_home_scope(self._home()):
            return get_read_block_error(str(path))

    def check_write(self, path: str | Path) -> str | None:
        from agent.file_safety import get_write_denied_error
        from hermes_cli.plugins_loader import _plugin_home_scope

        with _plugin_home_scope(self._home()):
            return get_write_denied_error(str(path))

    def check_navigation(self, url: str) -> "NavigationDecision":
        from agent.redact import contains_secret_prefix
        from hermes_cli.plugins_loader import _plugin_home_scope
        from tools.website_policy import check_website_access
        from utils.url_safety import is_always_blocked_url, normalize_url_for_request

        target = normalize_url_for_request(url)
        result: NavigationDecision = {
            "url": None,
            "error": None,
            "host": None,
            "rule": None,
            "source": None,
        }
        if any(
            contains_secret_prefix(s)
            for s in (url, unquote(url), target, unquote(target))
        ):
            result["error"] = (
                "Blocked: URL contains what appears to be an API key or token. "
                "Secrets must not be sent in URLs."
            )
        elif is_always_blocked_url(target):
            result["error"] = "Blocked: URL targets a cloud metadata endpoint"
        else:
            with _plugin_home_scope(self._home()):
                denied = check_website_access(target)
            if denied:
                result.update(
                    error=denied["message"],
                    host=denied["host"],
                    rule=denied["rule"],
                    source=denied["source"],
                )
            else:
                result["url"] = target
        return result


class _Settings:
    def __init__(self, ctx: "Registrar") -> None:
        self._ctx = ctx

    def get(self, key: str, default: object = None) -> object:
        return self._ctx.get_config(key, default)

    def set(self, key: str, value: object) -> None:
        self._ctx.set_config(key, value)

    def provider(self, family: str, name: str, key: str, default: object = None) -> object:
        return self._ctx.provider_setting(family, name, key, default)


def model_manifest(directory: Path) -> "PluginManifest":
    from hermes_cli.plugins_manifest import parse_manifest_file
    from .manifest import _manifest

    manifest = parse_manifest_file(_manifest(directory), directory, "user", "")
    if manifest is None or manifest.kind != "model-provider":
        raise ValueError("Expected a model-provider manifest")
    return manifest


class ModelSecrets:
    def __init__(self, manifest: "PluginManifest", read: Callable[[str], str | None]) -> None:
        self._manifest = manifest
        self._read = read

    def get(self, name: str) -> str | None:
        from hermes_cli.plugins_manifest import require_declared_env

        require_declared_env(self._manifest, name)
        return self._read(name)

    def location(self) -> str:
        from hermes_constants import display_hermes_home

        return f"{display_hermes_home()}/.env"


class _Secrets:
    def __init__(self, ctx: "Registrar") -> None:
        self._ctx = ctx

    def get(self, name: str) -> str | None:
        return self._ctx.declared_secret(name)

    def location(self) -> str:
        return self._ctx.secret_location()


class _Redaction:
    def __init__(self, ctx: "Registrar") -> None:
        self._ctx = ctx

    def redact(self, text: str) -> str:
        return self._ctx.redact_text(text, force=True)

    def redact_registered(self, text: str) -> str:
        return self._ctx.policy.redact_registered(text)


class _Tools:
    def __init__(self, ctx: "Registrar") -> None:
        self._ctx = ctx

    def call(self, name: str, args: Mapping[str, object]) -> object:
        return self._ctx.call_tool(name, dict(args))


class _Llm:
    def __init__(self, ctx: "Registrar") -> None:
        self._ctx = ctx

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        max_tokens: int | None = None,
        task: str | None = None,
        purpose: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
    ) -> str:
        return self._ctx.llm.complete(
            [dict(m) for m in messages],
            max_tokens=max_tokens,
            task=task,
            purpose=purpose,
            temperature=temperature,
            timeout=timeout,
        ).text


_Value = TypeVar("_Value")


class _OAuth:
    def __init__(self, ctx: "Registrar") -> None:
        self._ctx = ctx

    def status(self, client: str) -> "OAuthStatus":
        from hermes_sdk import OAuthStatus

        return _rebuilt(OAuthStatus, self._ctx.oauth.status(client))

    def request(
        self,
        client: str,
        method: str,
        url: str,
        *,
        json: object = None,
        content: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float = 30.0,
    ) -> "OAuthResponse":
        from hermes_sdk import OAuthResponse

        answer = self._ctx.oauth.request(
            client,
            method,
            url,
            json=json,
            content=content,
            headers=None if headers is None else dict(headers),
            timeout=timeout,
        )
        return _rebuilt(OAuthResponse, answer)

    def sign_in(
        self, client: str, *, open_browser: bool = True, timeout: float | None = None
    ) -> "OAuthStatus":
        from hermes_sdk import OAuthStatus

        status = self._ctx.oauth.sign_in(
            client, open_browser=open_browser, timeout=timeout
        )
        return _rebuilt(OAuthStatus, status)

    def sign_out(self, client: str) -> bool:
        return bool(self._ctx.oauth.sign_out(client))


def _rebuilt(cls: type[_Value], value: object) -> _Value:
    """*value* as *cls*: a host-mode answer arrives as a field mapping."""
    if isinstance(value, cls):
        return value
    if isinstance(value, Mapping):
        return cls(**{str(key): field for key, field in value.items()})
    raise TypeError(f"Expected {cls.__name__}, got {type(value).__name__}")


def _media_dir(kind: str) -> Path:
    from agent.provider_media import GENERATED_SUBDIR, cache_dir

    return cache_dir(f"{GENERATED_SUBDIR}/{kind}")


def bind_services(ctx: "Registrar") -> "Services":
    from hermes_sdk import Services
    from hermes_sdk.services import Profiles

    def profiles() -> Profiles:
        names, active = ctx.sdk_profiles()
        return Profiles(tuple(names), active)

    return Services(
        _Settings(ctx), _Secrets(ctx), _Llm(ctx), _Redaction(ctx), ctx.policy,
        _OAuth(ctx), lambda: ctx.media, lambda: Path(ctx.state.data_dir), lambda: Path(ctx.state.profile_home),
        _media_dir, ctx.has_provider, ctx.inventory,
        tools=_Tools(ctx), _profiles=profiles,
        _process_role=ctx.process_role,
    )
