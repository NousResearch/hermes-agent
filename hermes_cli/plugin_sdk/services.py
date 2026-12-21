"""Profile-scoped service implementations and conversion of host RPC results."""

import asyncio
import base64
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar, get_args
from urllib.parse import unquote

if TYPE_CHECKING:
    from cron.execution_identity import CronExecution
    from agent.plugin_llm import PluginLlmStructuredResult
    from hermes_cli.plugins_context import PluginContext
    from hermes_cli.plugins_manifest import PluginManifest
    from hermes_sdk import NavigationDecision, OAuthResponse, OAuthStatus, Services
    from hermes_sdk.services import (
        Attachment,
        Choice,
        CronJob,
        NativeImage,
        PostedMessage,
        SessionHit,
        SessionInfo,
        SessionMessage,
        SessionOrigin,
        SessionService,
        SessionUsage,
        SpeechAudio,
        SpeechSettings,
        Transcript,
    )
    from hermes_sdk.services import HostSetting, HttpResponse, McpResult, SkillInfo
    from hermes_sdk.services import Completion, Image
    from hermes_sdk.models import AccountUsage, ModelRoute, ProviderRow
    from .activation import Registrar


HOST_SETTINGS = ("display.language", "terminal.backend")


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
        return self._in_owner_home(lambda: str(self._require_ctx().state.sdk_data_dir))

    def profile_home(self) -> str:
        from hermes_constants import get_hermes_home

        return self._in_owner_home(lambda: str(get_hermes_home()))

    def media_dir(self, kind: str) -> str:
        from agent.provider_media import GENERATED_SUBDIR, cache_dir
        from hermes_sdk.services import MediaKind

        if kind not in get_args(MediaKind):
            raise ValueError(f"Unknown media kind: {kind}")
        return self._in_owner_home(lambda: str(cache_dir(f"{GENERATED_SUBDIR}/{kind}")))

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

    def set_declared_secret(self, name: str, value: str) -> None:
        self._in_owner_home(lambda: self._require_ctx().set_declared_secret(name, value))

    def secret_location(self) -> str:
        return self._in_owner_home(lambda: self._require_ctx().secret_location())

    def redact_text(self, text: str) -> str:
        return self._in_owner_home(lambda: self._require_ctx().redact_text(text, force=True))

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

    def check_fetch(self, url: str) -> str | None:
        from agent.redact import contains_secret_prefix
        from hermes_cli.plugins_loader import _plugin_home_scope
        from tools.website_policy import check_website_access
        from utils.url_safety import is_safe_url, normalize_url_for_request

        target = normalize_url_for_request(url)
        if any(contains_secret_prefix(s) for s in (url, unquote(url), target, unquote(target))):
            return (
                "Blocked: URL contains what appears to be an API key or token. "
                "Secrets must not be sent in URLs."
            )
        with _plugin_home_scope(self._home()):
            denied = check_website_access(target)
            if denied:
                return denied["message"]
            if not is_safe_url(target):
                return "Blocked: URL is not public http(s), or resolves to a private or internal address"
        return None

    def host_setting(self, key: str) -> "HostSetting":
        """One `HOST_SETTINGS` value of this profile's config, Hermes' default when unset."""
        from hermes_cli.config_store import ConfigLayer, ConfigStore

        if key not in HOST_SETTINGS:
            raise ValueError(f"Plugins can read only these host settings: {', '.join(HOST_SETTINGS)}")
        value: object = ConfigStore.for_home(self._home()).read(ConfigLayer.MERGED, readonly=True)
        for part in key.split("."):
            value = value.get(part) if isinstance(value, Mapping) else None
        return value if isinstance(value, (str, int, float, bool)) else None

    def skills(self) -> list[dict[str, object]]:
        """Loadable skills in this profile's skill folders, each with whether the user enabled it."""
        from hermes_cli.plugins_loader import _plugin_home_scope
        from tools.skills_tool import _skill_catalog, find_all_skills

        with _plugin_home_scope(self._home()):
            enabled = {row["name"] for row in find_all_skills()}
            rows = _skill_catalog(skip_disabled=True)
        return [
            {
                "name": row["load_name"],
                "description": row["description"],
                "category": row["category"],
                "enabled": row["load_name"] in enabled,
                "path": str(row["path"]),
            }
            for row in rows
            if row["load_name"]
        ]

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


class _StateAdapter:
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


class ModelHost(Protocol):
    """Facts a model package reads from the Hermes process serving its call."""

    def login_dir(self) -> Path: ...

    def owner_setting(self, key: str) -> tuple[object, ...]: ...

    def process_env(self, keep: tuple[str, ...]) -> dict[str, str]: ...


CLI_LOGIN_DIRS = "cli-logins"


class ProfileModelHost:
    """Answers for one model package from the profile scope bound to the calling thread."""

    def __init__(self, manifest: "PluginManifest") -> None:
        self._manifest = manifest

    def login_dir(self) -> Path:
        from hermes_constants import get_hermes_home

        return get_hermes_home() / CLI_LOGIN_DIRS / self._manifest.name

    def owner_setting(self, key: str) -> tuple[object, ...]:
        return owner_setting(self._manifest.name, key)

    def process_env(self, keep: tuple[str, ...]) -> dict[str, str]:
        return process_env(keep, self._manifest)


def owner_setting(package: str, key: str) -> tuple[object, ...]:
    """*package*'s setting *key* in the launch profile's config, then the install root's, each once where set.

    A served profile's own config never counts. An owner config that cannot be read raises PermissionError.
    """
    import copy
    from hermes_cli.config_store import ConfigLayer, ConfigStore, OnReadError
    from hermes_cli.plugins_state import _nested_plugin_value, _plugin_settings_entry
    from hermes_constants import get_default_hermes_root, get_routing_process_hermes_home, hermes_home_key

    homes = {hermes_home_key(home): home for home in (get_routing_process_hermes_home(), get_default_hermes_root())}
    unset = object()
    values: list[object] = []
    for home in homes.values():
        try:
            config = ConfigStore.for_home(home).read(ConfigLayer.EFFECTIVE, on_error=OnReadError.RAISE, readonly=True)
        except (Exception, SystemExit) as error:
            raise PermissionError(f"Cannot read the install owner's config in {home}") from error
        entry = _plugin_settings_entry(config, package) or {}
        value = _nested_plugin_value(entry.get("settings"), tuple(key.split(".")), unset)
        if value is not unset:
            values.append(copy.deepcopy(value))
    return tuple(values)


def process_env(keep: Sequence[str], manifest: "PluginManifest | None") -> dict[str, str]:
    """The serving profile's environment for a child process, scrubbed by Hermes' spawn policy.

    Each name in *keep* carries the serving profile's own value. A name Hermes never passes to a child is
    refused; each additional name needs a declaration in *manifest*.
    """
    from agent.secret_scope import get_secret
    from hermes_cli.plugins_manifest import require_declared_env
    from terminal_backends.local import _scrub_credentials, served_profile_child_env

    names = tuple(dict.fromkeys(keep))
    sealed = set(names) - _scrub_credentials(dict.fromkeys(names, ""), inherit_credentials=True).keys()
    if sealed:
        raise ValueError(f"Hermes never passes {', '.join(sorted(sealed))} to a child process")
    for name in names:
        if manifest is None:
            raise ValueError(f"Declare {name} in requires_env or optional_env to keep it")
        require_declared_env(manifest, name)
    base = served_profile_child_env(inherit_credentials=False)
    runtime = ("PATH", "HOME", "HERMES_HOME", "LANG", "LC_ALL", "TMPDIR", "TMP", "TEMP", "TERM",
               "USERPROFILE", "SYSTEMROOT", "SystemRoot", "APPDATA", "LOCALAPPDATA", "PATHEXT", "COMSPEC")
    env = {key: base[key] for key in runtime if key in base}
    for name in names:
        value = get_secret(name)
        if value is not None:
            env[name] = value
    return env


class _Secrets:
    def __init__(self, ctx: "Registrar", check: Callable[[], None], scoped: Callable[[], bool]) -> None:
        self._ctx = ctx
        self._check = check
        self._scoped = scoped

    def get(self, name: str) -> str | None:
        self._check()
        return self._ctx.policy.declared_secret(name) if self._scoped() else self._ctx.declared_secret(name)

    def set(self, name: str, value: str) -> None:
        self._check()
        if self._scoped():
            self._ctx.policy.set_declared_secret(name, value)
        else:
            self._ctx.set_declared_secret(name, value)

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

    def check_fetch(self, url: str) -> str | None:
        self._check()
        return self._ctx.policy.check_fetch(url)

    def check_navigation(self, url: str) -> "NavigationDecision":
        self._check()
        return self._ctx.policy.check_navigation(url)

    def cache_path(self, path: str) -> str:
        self._check()
        return self._ctx.policy.cache_path(path)


class _Mcp:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def call(
        self, server: str, tool: str, args: Mapping[str, object] | None = None, *, timeout: float = 30.0
    ) -> "McpResult":
        from hermes_sdk.services import McpResult

        self._check()
        answer = self._ctx.call_mcp(server, tool, dict(args or {}), timeout)
        failure = answer.get("error")
        return McpResult(
            answer.get("ok") is True,
            answer.get("result"),
            None if failure is None else str(failure),
            answer.get("structuredContent"),
            answer.get("truncated") is True,
        )


class _HostSettings:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def get(self, key: str) -> "HostSetting":
        self._check()
        return self._ctx.policy.host_setting(key)


def _skills(ctx: "Registrar") -> "tuple[SkillInfo, ...]":
    from hermes_sdk.services import SkillInfo

    return tuple(
        _rebuilt(SkillInfo, {**row, "path": Path(str(row["path"]))}) for row in ctx.policy.skills()
    )


class _Tools:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def call(self, name: str, args: Mapping[str, object]) -> object:
        self._check()
        return self._ctx.call_tool(name, dict(args))


def _picture(image: "Image") -> tuple[str, bytes]:
    mime, data = image
    if not isinstance(mime, str) or not isinstance(data, bytes):
        raise TypeError("An image is a (mime type, bytes) pair")
    return mime, data


def _with_images(messages: Sequence[Mapping[str, object]], images: Sequence["Image"]) -> list[dict[str, object]]:
    sent = [dict(m) for m in messages]
    parts: list[object] = []
    for image in images:
        mime, data = _picture(image)
        url = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
        parts.append({"type": "image_url", "image_url": {"url": url}})
    if not parts:
        return sent
    for message in reversed(sent):
        if message.get("role") == "user":
            content = message.get("content")
            text = [{"type": "text", "text": content}] if isinstance(content, str) else content
            message["content"] = [*(text if isinstance(text, list) else ()), *parts]
            return sent
    sent.append({"role": "user", "content": parts})
    return sent


def _blocks(inputs: Sequence["str | Image"]) -> list[dict[str, object]]:
    blocks: list[dict[str, object]] = []
    for item in inputs:
        if isinstance(item, str):
            blocks.append({"type": "text", "text": item})
        else:
            mime, data = _picture(item)
            blocks.append({"type": "image", "data": data, "mime_type": mime})
    return blocks


class _Llm:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        images: Sequence["Image"] = (),
        max_tokens: int | None = None,
        task: str | None = None,
        purpose: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
    ) -> str:
        self._check()
        return self._ctx.llm.complete(
            _with_images(messages, images),
            max_tokens=max_tokens,
            task=task,
            purpose=purpose,
            temperature=temperature,
            timeout=timeout,
        ).text

    async def acomplete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        images: Sequence["Image"] = (),
        max_tokens: int | None = None,
        task: str | None = None,
        purpose: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
    ) -> str:
        self._check()
        result = await self._ctx.llm.acomplete(
            _with_images(messages, images),
            max_tokens=max_tokens,
            task=task,
            purpose=purpose,
            temperature=temperature,
            timeout=timeout,
        )
        return result.text

    def structured(
        self,
        instructions: str,
        inputs: Sequence["str | Image"],
        *,
        schema: Mapping[str, object] | None = None,
        system: str | None = None,
        max_tokens: int | None = None,
        task: str | None = None,
        purpose: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
    ) -> "Completion":
        self._check()
        result = self._ctx.llm.complete_structured(**_structured_call(
            instructions, inputs, schema, system,
            max_tokens=max_tokens, task=task, purpose=purpose, temperature=temperature, timeout=timeout,
        ))
        return self._completion(result)

    async def astructured(
        self,
        instructions: str,
        inputs: Sequence["str | Image"],
        *,
        schema: Mapping[str, object] | None = None,
        system: str | None = None,
        max_tokens: int | None = None,
        task: str | None = None,
        purpose: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
    ) -> "Completion":
        self._check()
        result = await self._ctx.llm.acomplete_structured(**_structured_call(
            instructions, inputs, schema, system,
            max_tokens=max_tokens, task=task, purpose=purpose, temperature=temperature, timeout=timeout,
        ))
        return await asyncio.to_thread(self._completion, result)

    def _completion(self, result: "PluginLlmStructuredResult") -> "Completion":
        from hermes_sdk.services import Completion

        usage = result.usage
        cached, written = usage.cache_read_tokens, usage.cache_write_tokens
        buckets = {
            "input_tokens": max(0, usage.input_tokens - cached - written),
            "output_tokens": usage.output_tokens,
            "cache_read_tokens": cached,
            "cache_write_tokens": written,
        }
        return Completion(
            result.text, result.model, result.parsed, result.provider, usage.input_tokens, usage.output_tokens,
            self._ctx.models.usage_cost(result.provider, result.model, buckets),
        )


def _structured_call(
    instructions: str,
    inputs: Sequence["str | Image"],
    schema: Mapping[str, object] | None,
    system: str | None,
    **options: object,
) -> dict[str, object]:
    return {
        "instructions": instructions,
        "input": _blocks(inputs),
        "json_schema": None if schema is None else dict(schema),
        "json_mode": schema is None,
        "system_prompt": system,
        **options,
    }


class _Models:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def providers(self) -> "tuple[ProviderRow, ...]":
        from hermes_sdk.models import ProviderRow

        self._check()
        return tuple(_rebuilt(ProviderRow, row) for row in self._ctx.models.providers())

    def models(self, provider: str) -> tuple[str, ...]:
        self._check()
        return tuple(str(model) for model in self._ctx.models.models(provider))

    def efforts(self, provider: str, model: str) -> tuple[str, ...]:
        self._check()
        return tuple(str(level) for level in self._ctx.models.efforts(provider, model))

    def known(self, provider: str) -> bool:
        self._check()
        return self._ctx.models.known(provider) is True

    def route(self) -> "ModelRoute":
        from hermes_sdk.models import ModelRoute

        self._check()
        return _rebuilt(ModelRoute, self._ctx.models.route())

    def account_usage(self, provider: str) -> "AccountUsage | None":
        from hermes_sdk.models import AccountUsage, UsageWindow

        self._check()
        value = self._ctx.models.account_usage(provider)
        if value is None or isinstance(value, AccountUsage):
            return value
        if not isinstance(value, Mapping):
            raise TypeError(f"Expected AccountUsage, got {type(value).__name__}")
        fields = {str(key): item for key, item in value.items()}
        windows = fields.pop("windows", ())
        details = fields.pop("details", ())
        if not isinstance(windows, (list, tuple)) or not isinstance(details, (list, tuple)):
            raise TypeError("Expected AccountUsage windows and details")
        return _rebuilt(AccountUsage, {
            **fields,
            "windows": tuple(_rebuilt(UsageWindow, window) for window in windows),
            "details": tuple(str(detail) for detail in details),
        })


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


class _Sessions:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def list(self, *, limit: int = 20, offset: int = 0) -> "tuple[SessionInfo, ...]":
        from hermes_sdk.services import SessionInfo

        self._check()
        rows = self._ctx.sessions.list_sessions(limit, offset)
        return tuple(_rebuilt(SessionInfo, row) for row in rows)

    def transcript(
        self, session_id: str, *, limit: int | None = None
    ) -> "tuple[SessionMessage, ...]":
        from hermes_sdk.services import SessionMessage

        self._check()
        rows = self._ctx.sessions.transcript(session_id, limit)
        return tuple(_rebuilt(SessionMessage, row) for row in rows)

    def usage(self, session_id: str) -> "SessionUsage | None":
        from hermes_sdk.services import SessionUsage

        self._check()
        row = self._ctx.sessions.usage(session_id)
        return None if row is None else _rebuilt(SessionUsage, row)

    def search(self, query: str, *, limit: int = 20) -> "tuple[SessionHit, ...]":
        from hermes_sdk.services import SessionHit

        self._check()
        rows = self._ctx.sessions.search(query, limit)
        return tuple(_rebuilt(SessionHit, row) for row in rows)

    def delete(self, session_id: str) -> tuple[str, ...]:
        self._check()
        return tuple(str(removed) for removed in self._ctx.sessions.delete(session_id))


def bind_session(
    ctx: "Registrar",
    session_id: str,
    cwd: Callable[[], str],
    surface: Callable[[], str],
    cron: "Callable[[], CronExecution | None]",
    *,
    is_disposed: Callable[[], bool] | None = None,
) -> "SessionService":
    """The session a call serves. Chat operations run on the host in the calling context."""
    from hermes_sdk.services import PostedMessage, SessionOrigin, SessionService

    check = _ensure_active(is_disposed)

    def identity() -> "tuple[str, SessionOrigin | None]":
        check()
        answer = ctx.sessions.identity()
        origin = answer.get("origin")
        return str(answer.get("key") or ""), None if origin is None else _rebuilt(SessionOrigin, origin)

    def posted(answer: Mapping[str, object]) -> "PostedMessage":
        message_id = answer.get("message_id")
        error = answer.get("error")

        def edit(mid: str, text: str) -> "PostedMessage":
            check()
            return posted(ctx.sessions.edit(mid, text, str(answer.get("receipt", ""))))

        return PostedMessage(
            bool(answer.get("ok")),
            None if message_id is None else str(message_id),
            None if error is None else str(error),
            edit,
        )

    def post(text: str) -> "PostedMessage":
        check()
        return posted(ctx.sessions.post(text))

    def ask(question: str, choices: "Sequence[Choice]") -> str | None:
        check()
        offered = [
            {"value": c.value, "label": c.label, "description": c.description}
            for c in choices
        ]
        answer = ctx.sessions.ask(question, offered)
        return None if answer is None else str(answer)

    def inject(text: str) -> bool:
        check()
        return bool(ctx.sessions.inject(text))

    return SessionService(session_id, cwd, surface, cron, identity, post, ask, inject)


def _cron_job(row: Mapping[str, object]) -> "CronJob":
    from hermes_sdk.services import CronJob

    skills = row.get("skills")
    return _rebuilt(CronJob, {**row, "skills": tuple(str(s) for s in skills) if isinstance(skills, (list, tuple)) else ()})


class _Cron:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def list(self) -> "tuple[CronJob, ...]":
        self._check()
        return tuple(_cron_job(row) for row in self._ctx.cron.list_jobs())

    def create(
        self,
        schedule: str,
        prompt: str,
        *,
        name: str | None = None,
        deliver: str | None = None,
        skills: Sequence[str] = (),
        repeat: int | None = None,
    ) -> "CronJob":
        self._check()
        return _cron_job(self._ctx.cron.create(
            schedule, prompt, name=name, deliver=deliver, skills=tuple(skills), repeat=repeat,
        ))

    def update(
        self,
        job_id: str,
        *,
        name: str | None = None,
        schedule: str | None = None,
        prompt: str | None = None,
        deliver: str | None = None,
        skills: Sequence[str] | None = None,
        repeat: int | None = None,
    ) -> "CronJob":
        self._check()
        return _cron_job(self._ctx.cron.update(
            job_id, name=name, schedule=schedule, prompt=prompt, deliver=deliver,
            skills=None if skills is None else tuple(skills), repeat=repeat,
        ))

    def pause(self, job_id: str, *, reason: str | None = None) -> "CronJob":
        self._check()
        return _cron_job(self._ctx.cron.pause(job_id, reason=reason))

    def resume(self, job_id: str) -> "CronJob":
        self._check()
        return _cron_job(self._ctx.cron.resume(job_id))

    def remove(self, job_id: str) -> None:
        self._check()
        self._ctx.cron.remove(job_id)


class _Http:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        json: object = None,
        content: bytes | None = None,
        auth: str | None = None,
        timeout: float = 30.0,
    ) -> "HttpResponse":
        from hermes_sdk.services import HttpResponse

        self._check()
        answer = self._ctx.http.request(
            method,
            url,
            headers=None if headers is None else dict(headers),
            json=json,
            content=content,
            auth=auth,
            timeout=timeout,
        )
        return _rebuilt(HttpResponse, answer)


class _Backends:
    def __init__(self, inner: Any, check: Callable[[], None]) -> None:
        self._inner = inner
        self._check = check

    def list(self, family: str):
        self._check()
        return self._inner.list(family)

    def selected(self, family: str) -> str:
        self._check()
        return self._inner.selected(family)

    def select(self, family: str, name: str, *, now=None) -> None:
        self._check()
        self._inner.select(family, name, now=now)

    def section(self, family: str):
        self._check()
        return self._inner.section(family)

    def config(self, name: str):
        self._check()
        return self._inner.config(name)

    def update_config(self, name: str, change) -> None:
        self._check()
        self._inner.update_config(name, change)


class _Media:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def settings(self) -> "SpeechSettings":
        self._check()
        return self._ctx.media.settings()

    def transcribe(self, path: str, *, model: str | None = None) -> "Transcript":
        self._check()
        return self._ctx.media.transcribe(path, model=model)

    def transcribe_local(self, path: str, *, model: str | None = None) -> "Transcript":
        self._check()
        return self._ctx.media.transcribe_local(path, model=model)

    def synthesize(self, text: str) -> "SpeechAudio":
        self._check()
        return self._ctx.media.synthesize(text)

    def stream_pcm(self, text: str, receive: Callable[[bytes, int], bool]) -> bool:
        self._check()
        return self._ctx.media.stream_pcm(text, receive)

    def cache(self, kind: Literal["image", "video"], url: str) -> str:
        self._check()
        return self._ctx.media.cache(kind, url)

    def save_inbound(
        self, data: bytes, *, filename: str = "", mime_type: str = "",
        kind: Literal["image", "video", "audio", "document"] | None = None,
    ) -> "Attachment":
        self._check()
        return self._ctx.media.save_inbound(data, filename=filename, mime_type=mime_type, kind=kind)

    def accepts_images(self) -> bool:
        self._check()
        return self._ctx.media.accepts_images()

    async def native_image(self, source: str, question: str) -> "NativeImage":
        self._check()
        return await self._ctx.media.native_image(source, question)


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


def bind_services(
    ctx: "Registrar", *, is_disposed: Callable[[], bool] | None = None
) -> "Services":
    from hermes_constants import get_hermes_home
    from hermes_sdk import Services
    from hermes_sdk.services import Profiles
    from .backends import PluginBackends

    check = _ensure_active(is_disposed)
    use_policy: bool | None = None

    def owner_scoped() -> bool:
        nonlocal use_policy
        if use_policy is None:
            use_policy = ctx.policy.profile_home() is not None
        return use_policy

    def media() -> _Media:
        check()
        return _Media(ctx, check)

    def data_dir() -> Path:
        check()
        scoped = ctx.policy.data_dir() if owner_scoped() else None
        if scoped is not None:
            return Path(scoped)
        return Path(getattr(ctx.state, "sdk_data_dir", None) or ctx.state.data_dir)

    def profile_home() -> Path:
        check()
        scoped = ctx.policy.profile_home()
        if scoped is not None:
            return Path(scoped)
        fallback = getattr(ctx.state, "profile_home", None)
        return Path(fallback) if fallback is not None else get_hermes_home()

    def media_dir(kind: str) -> Path:
        check()
        scoped = ctx.policy.media_dir(kind) if owner_scoped() else None
        return _media_dir(kind) if scoped is None else Path(scoped)

    def has_provider(family: str, name: str) -> bool:
        check()
        return bool(ctx.has_provider(family, name))

    def inventory():
        check()
        return ctx.inventory()

    def profiles() -> Profiles:
        check()
        names, active = ctx.sdk_profiles()
        return Profiles(tuple(names), active)

    def process_role():
        check()
        return ctx.process_role()

    def skills() -> "tuple[SkillInfo, ...]":
        check()
        return _skills(ctx)

    return Services(
        _Settings(ctx, check, owner_scoped), _Secrets(ctx, check, owner_scoped), _Llm(ctx, check),
        _Redaction(ctx, check, owner_scoped), _Policy(ctx, check),
        _OAuth(ctx, check), _Sessions(ctx, check), _Backends(PluginBackends(ctx), check),
        _Http(ctx, check), _Models(ctx, check),
        media, data_dir, profile_home,
        media_dir, has_provider, inventory,
        tools=_Tools(ctx, check), cron=_Cron(ctx, check), _profiles=profiles,
        _process_role=process_role,
        mcp=_Mcp(ctx, check), host_settings=_HostSettings(ctx, check), _skills=skills,
        state=_StateAdapter(ctx, check, owner_scoped),
    )
