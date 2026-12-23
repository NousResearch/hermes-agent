"""Host policy for one plugin: `HostPolicy` answers in the owning process, the adapters read it from either."""

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar, get_args
from urllib.parse import unquote

from .adapters import _public_url, _rebuilt
from .backends import reserved_names

if TYPE_CHECKING:
    from hermes_cli.plugins_context import PluginContext
    from hermes_sdk import NavigationDecision
    from hermes_sdk.services import HostSetting, SkillInfo
    from .activation import Registrar

_INVALID_URL = "Blocked: invalid URL"
# Named one by one, so a credential added to a section later stays unreadable. `browser.cdp_url` is left
# out on purpose: hosted browsers put their API key in it.
HOST_SETTINGS = (
    "display.language", "terminal.backend", "terminal.cwd", "terminal.home_mode",
    *(f"browser.{key}" for key in (
        "cloud_provider", "engine", "headed", "command_timeout", "inactivity_timeout", "allow_private_urls",
        "auto_local_for_private_urls", "use_real_profile", "dialog_policy", "dialog_timeout_s",
        "restrict_evaluate", "allow_unsafe_evaluate", "snapshot_threshold")),
    *(f"web.{key}" for key in (
        "backend", "search_backend", "extract_backend", "extract_char_limit", "keyless_fallback",
        "keyless_rescue", "cache_enabled", "cache_ttl_minutes")),
    "gateway.trust_env", "gateway.max_inbound_media_bytes",
    "voice.silence_threshold", "voice.voice_chat_mode",
    *(f"auxiliary.vision.{key}" for key in ("provider", "model", "base_url", "timeout", "temperature")),
)

_Value = TypeVar("_Value")


def _bare_id(plugin_id: str) -> str:
    """A plugin id without its category folder."""
    return plugin_id.rpartition("/")[2]


def _terminal_prefix(plugin_id: str) -> str:
    return _bare_id(plugin_id).lower().replace("-", "_") + "_"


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

    def delete_declared_secret(self, name: str) -> None:
        self._in_owner_home(lambda: self._require_ctx().delete_declared_secret(name))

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
            try:
                denied = check_website_access(target)
            except ValueError:  # urllib refuses the URL, e.g. an unclosed IPv6 bracket
                return _INVALID_URL
            if denied:
                return denied["message"]
            if not is_safe_url(target):
                return "Blocked: URL is not public http(s), or resolves to a private or internal address"
        return None

    def host_setting(self, key: str) -> "HostSetting":
        """One `HOST_SETTINGS` value, or a setting named after this plugin, from this profile's config;
        Hermes' default when unset."""
        from hermes_cli.config_store import ConfigLayer, ConfigStore

        config = ConfigStore.for_home(self._home()).read(ConfigLayer.MERGED, readonly=True)
        if key not in HOST_SETTINGS and not self._own_setting(key, config):
            raise ValueError(f"Plugins cannot read the host setting {key!r}, only: {', '.join(HOST_SETTINGS)}")
        value: object = config
        for part in key.split("."):
            value = value.get(part) if isinstance(value, Mapping) else None
        if key == "auxiliary.vision.base_url":
            return _public_url(value)
        return value if isinstance(value, (str, int, float, bool)) else None

    def _own_setting(self, key: object, config: Mapping[str, object]) -> bool:
        """Whether *key* is a non-secret `terminal.<plugin>_*` or `browser.<plugin>.*` setting of this plugin alone."""
        from agent.redact import is_secret_field_name

        parts = key.split(".") if isinstance(key, str) else []
        if self._ctx is None or not all(parts) or any(map(is_secret_field_name, parts)):
            return False
        name = _bare_id(self._ctx.plugin_id)
        match parts:
            case ["browser", section, _] if section == name and name not in reserved_names("browser"):
                return self._outranks(rival for rival in self._rivals(config) if _bare_id(rival) == name)
            case ["terminal", leaf]:
                return self._owns_terminal_key(leaf, name, config)
        return False

    def _owns_terminal_key(self, leaf: str, name: str, config: Mapping[str, object]) -> bool:
        own = _terminal_prefix(name)
        if not leaf.startswith(own) or leaf == own or any(k.startswith(own) for k in reserved_names("terminal")):
            return False
        rivals = {rival: _terminal_prefix(rival) for rival in self._rivals(config)}
        # Plugin `foo` must not read `terminal.foo_bar_*` of plugin `foo-bar`.
        if any(prefix != own and prefix.startswith(own) and leaf.startswith(prefix) for prefix in rivals.values()):
            return False
        return self._outranks(rival for rival, prefix in rivals.items() if prefix == own)

    def _rivals(self, config: Mapping[str, object]) -> set[str]:
        """Ids of this profile's other plugins: installed ones in any state, and ones only `plugins` names."""
        from hermes_cli.plugin_identity import keyed_identity, plugin_identity

        ctx = self._require_ctx()
        installed = ctx._manager.installed_manifests()
        section = config.get("plugins")
        plugins = section if isinstance(section, Mapping) else {}
        entries, listed = plugins.get("entries"), [plugins.get("enabled"), plugins.get("disabled")]
        # `entries` is keyed by id; the two lists may also name a plugin by its manifest name.
        named = {str(key) for key in entries} if isinstance(entries, Mapping) else set()
        rivals = {*installed, *ctx._manager._plugins.copy(), *named} - plugin_identity(ctx.plugin_id)
        mine = keyed_identity(ctx.plugin_id, ctx.manifest.name, installed)
        return rivals | ({str(key) for keys in listed if isinstance(keys, list) for key in keys} - mine)

    def _outranks(self, namesakes: Iterable[str]) -> bool:
        """Whether this plugin owns the settings named after it although *namesakes* share the name: a bundled
        plugin comes first, then one without a category folder. Between equals nobody reads them."""
        ctx = self._require_ctx()
        installed = ctx._manager.installed_manifests()

        def rank(plugin_id: str) -> tuple[bool, bool]:
            manifest = installed.get(plugin_id)
            return manifest is not None and manifest.source == "bundled", "/" not in plugin_id

        return all(rank(ctx.plugin_id) > rank(other) for other in namesakes)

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
            try:
                with _plugin_home_scope(self._home()):
                    denied = check_website_access(target)
            except ValueError:
                result["error"] = _INVALID_URL
                return result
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
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def get(self, key: str, default: object = None) -> object:
        self._check()
        return self._ctx.policy.get_config(key, default)

    def set(self, key: str, value: object) -> None:
        self._check()
        self._ctx.policy.set_config(key, value)

    def provider(self, family: str, name: str, key: str, default: object = None) -> object:
        self._check()
        return self._ctx.provider_setting(family, name, key, default)


class _StateAdapter:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def get(self, key: str, default: object = None) -> object:
        self._check()
        return self._ctx.policy.state_get(key, default)

    def set(self, key: str, value: object) -> None:
        self._check()
        self._ctx.policy.state_set(key, value)

    def delete(self, key: str) -> None:
        self._check()
        self._ctx.policy.state_delete(key)


class _Secrets:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def get(self, name: str) -> str | None:
        self._check()
        return self._ctx.policy.declared_secret(name)

    def set(self, name: str, value: str) -> None:
        self._check()
        self._ctx.policy.set_declared_secret(name, value)

    def delete(self, name: str) -> None:
        self._check()
        self._ctx.policy.delete_declared_secret(name)

    def location(self) -> str:
        self._check()
        return self._ctx.policy.secret_location()


class _Redaction:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def redact(self, text: str) -> str:
        self._check()
        return self._ctx.policy.redact_text(text)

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
