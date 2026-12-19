"""Profile-scoped service implementations and conversion of host RPC results."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar, get_args
from urllib.parse import unquote

if TYPE_CHECKING:
    from hermes_cli.plugins_context import PluginContext
    from hermes_sdk import NavigationDecision, OAuthResponse, OAuthStatus, Services
    from .activation import Registrar

_Value = TypeVar("_Value")


class HostPolicy:
    """Host-only operations. RPC carries plain decisions, never a matcher or config tree."""

    def __init__(self, home: Callable[[], Path], ctx: "PluginContext | None" = None) -> None:
        self._home = home
        self._ctx = ctx

    def _require_ctx(self) -> "PluginContext":
        if self._ctx is None:
            raise RuntimeError("HostPolicy requires an owning PluginContext for this operation")
        return self._ctx

    def _in_owner_home(self, fn: Callable[[], _Value]) -> _Value:
        from hermes_cli.plugins_loader import _plugin_home_scope

        with _plugin_home_scope(self._home()):
            return fn()

    def version(self) -> str:
        from hermes_cli.version_info import get_version_info

        return get_version_info().base_version

    def is_managed(self, key: str) -> bool:
        from hermes_cli.managed_scope import managed_config_keys

        if not all(key.split(".")):
            raise ValueError("Expected a dotted configuration key")
        return self._in_owner_home(lambda: any(
            key == pin or key.startswith(pin + ".") or pin.startswith(key + ".")
            for pin in managed_config_keys()
        ))

    def data_dir(self) -> str:
        return self._in_owner_home(lambda: str(self._require_ctx().state.data_dir))

    def state_get(self, key: str, default: object = None) -> object:
        return self._in_owner_home(lambda: self._require_ctx().state.get(key, default))

    def state_set(self, key: str, value: object) -> None:
        self._in_owner_home(lambda: self._require_ctx().state.set(key, value))

    def state_delete(self, key: str) -> None:
        self._in_owner_home(lambda: self._require_ctx().state.delete(key))

    def get_config(self, key: str, default: object = None) -> object:
        return self._in_owner_home(lambda: self._require_ctx().get_config(key, default))

    def set_config(self, key: str, value: object) -> None:
        self._in_owner_home(lambda: self._require_ctx().set_config(key, value))

    def declared_secret(self, name: str) -> str | None:
        return self._in_owner_home(lambda: self._require_ctx().declared_secret(name))

    def secret_location(self) -> str:
        return self._in_owner_home(lambda: self._require_ctx().secret_location())

    def redact_text(self, text: str) -> str:
        return self._in_owner_home(lambda: self._require_ctx().redact_text(text, force=True))

    def redact_registered(self, text: str) -> str:
        from agent.redact import redact_registered_vault_values
        from hermes_cli.plugins_loader import _plugin_home_scope

        with _plugin_home_scope(self._home()):
            return redact_registered_vault_values(text)

    def download_image(self, url: str) -> str:
        from agent.image_gen_provider import save_url_image
        from hermes_cli.plugins_loader import _plugin_home_scope

        with _plugin_home_scope(self._home()):
            return str(save_url_image(url))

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

    def media_dir(self, kind: str) -> str:
        from agent.provider_media import GENERATED_SUBDIR, cache_dir
        from hermes_cli.plugins_loader import _plugin_home_scope
        from hermes_sdk.services import MediaKind

        if kind not in get_args(MediaKind):
            raise ValueError(f"Unknown media kind: {kind}")
        with _plugin_home_scope(self._home()):
            return str(cache_dir(f"{GENERATED_SUBDIR}/{kind}"))

    def profile_home(self) -> str:
        from hermes_cli.plugins_loader import _plugin_home_scope
        from hermes_constants import get_hermes_home

        with _plugin_home_scope(self._home()):
            return str(get_hermes_home())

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


DISPOSED_ERROR = "plugin activation has been disposed"


def _ensure_active(is_disposed: Callable[[], bool] | None) -> Callable[[], None]:
    def check() -> None:
        if is_disposed is not None and is_disposed():
            raise RuntimeError(DISPOSED_ERROR)

    return check


class _Settings:
    def __init__(self, ctx: "Registrar", check: Callable[[], None], scoped: Callable[[], bool]) -> None:
        self._ctx = ctx
        self._check = check
        self._scoped = scoped

    def get(self, key: str, default: object = None) -> object:
        self._check()
        return self._ctx.policy.get_config(key, default) if self._scoped() else self._ctx.get_config(key, default)

    def set(self, key: str, value: object) -> None:
        self._check()
        if self._scoped():
            self._ctx.policy.set_config(key, value)
        else:
            self._ctx.set_config(key, value)

    def provider(self, family: str, name: str, key: str, default: object = None) -> object:
        self._check()
        return self._ctx.provider_setting(family, name, key, default)


class _State:
    def __init__(self, ctx: "Registrar", check: Callable[[], None], scoped: Callable[[], bool]) -> None:
        self._ctx = ctx
        self._check = check
        self._scoped = scoped

    def get(self, key: str, default: object = None) -> object:
        self._check()
        return self._ctx.policy.state_get(key, default) if self._scoped() else self._ctx.state.get(key, default)

    def set(self, key: str, value: object) -> None:
        self._check()
        if self._scoped():
            self._ctx.policy.state_set(key, value)
        else:
            self._ctx.state.set(key, value)

    def delete(self, key: str) -> None:
        self._check()
        if self._scoped():
            self._ctx.policy.state_delete(key)
        else:
            self._ctx.state.delete(key)


class _Secrets:
    def __init__(self, ctx: "Registrar", check: Callable[[], None], scoped: Callable[[], bool]) -> None:
        self._ctx = ctx
        self._check = check
        self._scoped = scoped

    def get(self, name: str) -> str | None:
        self._check()
        return self._ctx.policy.declared_secret(name) if self._scoped() else self._ctx.declared_secret(name)

    def location(self) -> str:
        self._check()
        return self._ctx.policy.secret_location() if self._scoped() else self._ctx.secret_location()


class _Redaction:
    def __init__(self, ctx: "Registrar", check: Callable[[], None], scoped: Callable[[], bool]) -> None:
        self._ctx = ctx
        self._check = check
        self._scoped = scoped

    def redact(self, text: str) -> str:
        self._check()
        return self._ctx.policy.redact_text(text) if self._scoped() else self._ctx.redact_text(text, force=True)

    def redact_registered(self, text: str) -> str:
        self._check()
        return self._ctx.policy.redact_registered(text)


class _Policy:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def version(self) -> str:
        self._check()
        return self._ctx.policy.version()

    def is_managed(self, key: str) -> bool:
        self._check()
        return bool(self._ctx.policy.is_managed(key))

    def check_read(self, path: str | Path) -> str | None:
        self._check()
        return self._ctx.policy.check_read(path)

    def check_write(self, path: str | Path) -> str | None:
        self._check()
        return self._ctx.policy.check_write(path)

    def check_navigation(self, url: str) -> "NavigationDecision":
        self._check()
        return self._ctx.policy.check_navigation(url)

    def download_image(self, url: str) -> str:
        self._check()
        return self._ctx.policy.download_image(url)

    def cache_path(self, path: str) -> str:
        self._check()
        return self._ctx.policy.cache_path(path)


class _Llm:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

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
        self._check()
        return self._ctx.llm.complete(
            [dict(m) for m in messages],
            max_tokens=max_tokens,
            task=task,
            purpose=purpose,
            temperature=temperature,
            timeout=timeout,
        ).text


class _OAuth:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def status(self, client: str) -> "OAuthStatus":
        from hermes_sdk import OAuthStatus

        self._check()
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

        self._check()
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

        self._check()
        status = self._ctx.oauth.sign_in(
            client, open_browser=open_browser, timeout=timeout
        )
        return _rebuilt(OAuthStatus, status)

    def sign_out(self, client: str) -> bool:
        self._check()
        return bool(self._ctx.oauth.sign_out(client))


def _rebuilt(cls: type[_Value], value: object) -> _Value:
    """*value* as *cls*: a host-mode answer arrives as a field mapping."""
    if isinstance(value, cls):
        return value
    if isinstance(value, Mapping):
        return cls(**{str(key): field for key, field in value.items()})
    raise TypeError(f"Expected {cls.__name__}, got {type(value).__name__}")


def bind_services(
    ctx: "Registrar", *, is_disposed: Callable[[], bool] | None = None
) -> "Services":
    from hermes_sdk import Services

    check = _ensure_active(is_disposed)
    use_policy: bool | None = None

    def owner_scoped() -> bool:
        nonlocal use_policy
        if use_policy is None:
            use_policy = ctx.policy.profile_home() is not None
        return use_policy

    def data_dir() -> Path:
        check()
        return Path(ctx.policy.data_dir() if owner_scoped() else ctx.state.data_dir)

    def profile_home() -> Path:
        check()
        scoped = ctx.policy.profile_home()
        return Path(ctx.state.profile_home if scoped is None else scoped)

    def media_dir(kind: str) -> Path:
        check()
        return Path(ctx.policy.media_dir(kind))

    def has_provider(family: str, name: str) -> bool:
        check()
        return bool(ctx.has_provider(family, name))

    return Services(
        _Settings(ctx, check, owner_scoped), _Secrets(ctx, check, owner_scoped), _Llm(ctx, check),
        _Redaction(ctx, check, owner_scoped), _Policy(ctx, check), _OAuth(ctx, check),
        _State(ctx, check, owner_scoped), data_dir, profile_home,
        media_dir, has_provider,
    )
