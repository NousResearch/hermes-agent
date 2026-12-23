"""Host policy for one plugin: `HostPolicy` answers in the owning process, the adapters read it from either."""

import os
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar, get_args
from urllib.parse import unquote, urlsplit

from .adapters import _public_url, _rebuilt
from .backends import host_start_secrets, reserved_names

if TYPE_CHECKING:
    from gateway.platform_adapter import PlatformSettings
    from gateway.platform_registry import PlatformEntry
    from hermes_cli.plugins_context import PluginContext
    from hermes_cli.plugins_manifest import PluginManifest
    from hermes_secret_port import SecretStore
    from hermes_sdk import NavigationDecision
    from hermes_sdk.projection import Json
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


@contextmanager
def owner_profile_scope(home: Path) -> Iterator[None]:
    """Bind the profile at *home*, whichever thread or turn calls. The profile's own turn keeps the secrets and
    terminal policy it runs under, and the launch profile of a process that serves one profile keeps the process
    environment. Everyone else gets the owner's as they are now: another profile's turn, a thread that carries
    no turn, and a hosted plugin's own thread, whose context has only the secrets its host started with."""
    from agent.runtime_scope import bind_profile_scope
    from agent.secret_scope import current_secret_scope, current_secret_scope_home, is_multiplex_active
    from hermes_cli.plugins_loader import _plugin_home_scope
    from hermes_cli.profile_env import is_process_home
    from hermes_constants import get_routing_process_hermes_home, hermes_home_key

    secrets = current_secret_scope()
    if secrets is None:
        own = not is_multiplex_active() and is_process_home(home)
    else:  # a scope without a home is the process's own profile's
        bound = current_secret_scope_home() or get_routing_process_hermes_home()
        own = secrets is not host_start_secrets.get() and hermes_home_key(bound) == hermes_home_key(home)
    if own:
        with _plugin_home_scope(home):
            yield
    else:
        # No vault fetch: a secret source's plugin can ask for its token while the fetch waits for it.
        with bind_profile_scope(home, hydrate_secrets=False, defer_terminal=True):
            yield


def _named_platforms(manifest: "PluginManifest") -> set[str]:
    """The platforms a platform plugin's manifest names: `provides_platforms`, and the one the loader derives."""
    from hermes_cli.plugins import PluginManager
    from pm.plugin_declarations import native_manifest_file, read_native_manifest

    if manifest.kind != "platform":
        return set()
    names = {PluginManager._platform_name_from_manifest(manifest)}
    try:
        path = native_manifest_file(Path(manifest.path)) if manifest.path else None
        listed = read_native_manifest(path).get("provides_platforms") if path else None
    except ValueError:  # unreadable, so it names nothing more
        listed = None
    return names.union(name for name in listed if isinstance(name, str)) if isinstance(listed, list) else names


def _unlocks_secret_manager() -> Callable[[str], bool]:
    """Tells the names holding a token that opens a secret manager, renamed ones included, in the bound profile."""
    from terminal_backends.local_env_policy import _bootstrap_token_env_now, _is_op_vault_auth

    tokens = _bootstrap_token_env_now()
    return lambda name: name.upper() in tokens or _is_op_vault_auth(name)


def _is_hermes_internal(name: str) -> bool:
    from terminal_backends.local_env_policy import _is_hermes_internal_secret

    return _is_hermes_internal_secret(name)


def _may_hold_proxy_login(url: str) -> bool:
    """Whether an unlabelled request URL reads as a proxy with a login, or cannot be read at all.

    An unencoded ``/``, ``?`` or ``#`` ends the authority inside a password, so ``http://bob:12/x@proxy``
    parses as host ``bob``, port 12. It looks the same as a target with a port and an ``@`` in its path,
    and such a target counts as a proxy too.
    """
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        return True
    if "@" in parsed.netloc:
        return True
    return "@" in url and (not parsed.netloc or port is not None or parsed.netloc.endswith(":"))


class HostPolicy:
    """Host-only operations. RPC carries plain decisions, never a matcher or config tree."""

    def __init__(self, home: Callable[[], Path], ctx: "PluginContext | None" = None) -> None:
        self._home = home
        self._ctx = ctx
        # Set for a dashboard route's policy, whose plugin may not be loaded in this process: `_own_platform`.
        self.serves_dashboard = False

    def _require_ctx(self) -> "PluginContext":
        if self._ctx is None:
            raise RuntimeError("HostPolicy requires an owning PluginContext for this operation")
        return self._ctx

    def _in_owner_home(self, fn: Callable[[], _Value]) -> _Value:
        from hermes_cli.plugins_loader import _plugin_home_scope

        with _plugin_home_scope(self._home()):
            return fn()

    def _in_owner_profile(self, fn: Callable[[], _Value]) -> _Value:
        with owner_profile_scope(self._home()):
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

    def legacy_data_dir(self) -> str:
        return self._in_owner_home(lambda: str(self._require_ctx().state.data_dir))

    def curated_memory(self, target: str) -> str:
        from hermes_sdk.services import CuratedMemory
        from tools.context import host_feature_enabled
        from tools.memory_tool import MemoryStore

        if target not in get_args(CuratedMemory):
            raise ValueError(f"Unknown curated memory: {target}")
        if not host_feature_enabled("builtin_memory"):
            return ""
        return self._in_owner_home(lambda: MemoryStore._read_raw_checked(MemoryStore._path_for(target))[0])

    def emit_event(self, event: str, payload: "Mapping[str, Json]") -> bool:
        """The plugin ID comes from the loaded context, never from the caller."""
        from hermes_cli import plugin_events

        plugin_id = self._require_ctx().plugin_id
        self._in_owner_home(lambda: plugin_events.broadcast_plugin_event(plugin_id, event, dict(payload)))
        return True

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
        return self._in_owner_profile(lambda: self._require_ctx().declared_secret(name))

    def set_declared_secret(self, name: str, value: str) -> None:
        self._in_owner_profile(lambda: self._require_ctx().set_declared_secret(name, value))

    def delete_declared_secret(self, name: str) -> None:
        self._in_owner_profile(lambda: self._require_ctx().delete_declared_secret(name))

    def _placement_store(self) -> "SecretStore":
        """The owning profile's secrets, only for the plugin whose provider places that profile's tasks.
        Call it in the owner's profile scope."""
        from agent.placement_registry import selected_provider_name
        from hermes_secret_port import resolve_secret_store

        selected = selected_provider_name()
        if not selected or not self._require_ctx()._owns_provider("placement_provider", selected):
            raise PermissionError("Only the active placement provider can read forwardable secrets")
        return resolve_secret_store("local").open(self._home())

    def placement_secret_names(self) -> list[str]:
        def collect() -> list[str]:
            store = self._placement_store()
            unlocks = _unlocks_secret_manager()
            return [name for name in store.names() if not unlocks(name) and not _is_hermes_internal(name)]

        return self._in_owner_profile(collect)

    def placement_secret(self, name: str) -> str | None:
        def read() -> str | None:
            store = self._placement_store()
            unlocks = _unlocks_secret_manager()
            if unlocks(name) or _is_hermes_internal(name) or not (value := store.get(name)):
                return None
            # The same token saved under an ordinary name would still open the whole vault.
            tokens = [store.get(key) for key in store.names() if unlocks(key)]
            tokens += [token for key, token in os.environ.items() if unlocks(key)]
            return None if value.strip() in {token.strip() for token in tokens if token} else value

        return self._in_owner_profile(read)

    def secret_location(self) -> str:
        return self._in_owner_home(lambda: self._require_ctx().secret_location())

    def redact_text(self, text: str) -> str:
        return self._in_owner_home(lambda: self._require_ctx().redact_text(text, force=True))

    def redact_registered(self, text: str) -> str:
        from agent.redact import redact_registered_vault_values
        from hermes_cli.plugins_loader import _plugin_home_scope

        with _plugin_home_scope(self._home()):
            return redact_registered_vault_values(text)

    def redact_output(self, text: str) -> str:
        from agent.redact import redact_sensitive_text

        return self._in_owner_home(lambda: redact_sensitive_text(text, redact_url_credentials=True))

    def register_redaction_value(self, value: str) -> None:
        from agent.placement_provider import register_secret_redaction_value

        self._in_owner_home(lambda: register_secret_redaction_value(value))

    def redact_value(self, value: "Json") -> "Json":
        """Structure and key names first, then the URL and assignment rules `redact_text` adds."""
        from agent.redact_structured import distinct_keys, redact_structured

        redact = self._require_ctx().redact_text

        def sweep(node: "Json") -> "Json":
            if isinstance(node, str):
                return redact(node, force=True)
            if isinstance(node, dict):
                names = distinct_keys(node, [redact(key, force=True) for key in node])
                return {name: sweep(item) for name, item in zip(names, node.values(), strict=True)}
            return [sweep(item) for item in node] if isinstance(node, list) else node

        return self._in_owner_home(lambda: sweep(redact_structured(value)))

    def proxy_error(self, kind: str, text: str, urls: list[str], proxy: str | None = None) -> str:
        """*kind* and *text* stand for the exception, which cannot cross from the plugin host."""
        from gateway.platforms.base_log_safety import (
            describe_proxy_error, env_proxy_for_redaction, safe_proxy_url_for_log)

        # NO_PROXY never applies to a proxy the plugin configured, named or found among the URLs.
        candidates = [proxy or "", *filter(_may_hold_proxy_login, urls), env_proxy_for_redaction(*urls) or ""]
        for candidate in candidates:
            if describe_proxy_error(Exception(), candidate) is not None:
                return f"{kind} via {safe_proxy_url_for_log(candidate, max_len=len(candidate) + 64)}"
        return self.redact_text(text or kind)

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

    def protected_paths(self, home: str | None = None) -> list[str]:
        from agent.file_safety import (
            _credential_store_dirs, _guard_homes, build_write_denied_paths, build_write_denied_prefixes)
        from hermes_cli.home_data_layout import HERMES_PROTECTED_SUBPATHS

        def collect() -> list[str]:
            homes = _guard_homes() if home is None else {str(Path(home).expanduser())}
            entries = {
                path for base in homes
                for path in (*build_write_denied_paths(base), *build_write_denied_prefixes(base))
            }
            for store in _credential_store_dirs():
                for sub in HERMES_PROTECTED_SUBPATHS:
                    path = os.path.realpath(store.joinpath(*sub.split("/")))
                    entries.add(path if sub == "state.db" else path + os.sep)
            return sorted(entries)

        return self._in_owner_home(collect)

    def connected_platforms(self) -> list[str]:
        from gateway import status
        from gateway.status_served import local_liveness_pid, served_profile_runtime

        def collect() -> list[str]:
            home = self._home()
            live = status.resolve_gateway_liveness(profile_dir=home, use_cache=False)
            if not live.running:
                return []
            own = status.read_runtime_status(home / "gateway_state.json")
            record = served_profile_runtime(home, own, gateway_pid=local_liveness_pid(live)) or own or {}
            rows = record.get("platforms")
            # A "<profile>:<platform>" row belongs to another profile this gateway serves.
            return sorted(name for name, row in (rows if isinstance(rows, Mapping) else {}).items()
                          if ":" not in name and isinstance(row, Mapping) and row.get("state") == "connected")

        return self._in_owner_home(collect)

    def session_surface(self) -> str:
        return self._require_ctx().session_surface()

    def in_delegated_child(self, include_subprocesses: bool = False) -> bool:
        return self._require_ctx().in_delegated_child(include_subprocesses=include_subprocesses)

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
        Hermes' default when unset. ``HERMES_LANGUAGE`` wins over ``display.language``, as in `agent.i18n`."""
        from agent.secret_scope import get_secret
        from hermes_cli.config_store import ConfigLayer, ConfigStore

        config = ConfigStore.for_home(self._home()).read(ConfigLayer.MERGED, readonly=True)
        if key not in HOST_SETTINGS and not self._own_setting(key, config):
            raise ValueError(f"Plugins cannot read the host setting {key!r}, only: {', '.join(HOST_SETTINGS)}")
        if key == "display.language" and (language := self._in_owner_profile(lambda: get_secret("HERMES_LANGUAGE"))):
            return language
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

    def _own_platform(self, name: str) -> "PlatformEntry | None":
        """This plugin's registration of platform *name*, or None when a dashboard route asks for a plugin not
        loaded in this process and the platform is its own by manifest. ValueError for any other platform, and
        while the plugin is being set up: only a finished load is in `_plugins`, so setup looks unloaded there."""
        from gateway.platform_registry import platform_registry

        ctx = self._require_ctx()
        manager = ctx._manager
        # Without the discovery lock: a sweep holding it can be waiting for the very callback that asks.
        held = next((item for item in reversed(list(manager._registration_order))
                     if item.active and item.kind == "platform" and item.key == name), None)
        entry, _ = platform_registry.snapshot_registration(name, scope=manager.scope_key)
        if held is not None and held.plugin_key == ctx.plugin_id and entry is not None:
            return entry
        loaded = manager._plugins.get(ctx.plugin_id)
        if self.serves_dashboard and (loaded is None or loaded.deferred) and (
                held.plugin_key == ctx.plugin_id if held is not None else self._names_platform_alone(name)):
            return None
        raise ValueError(f"This plugin has not registered a platform named {name!r}")

    def _names_platform_alone(self, name: str) -> bool:
        """Whether this plugin's manifest names platform *name*, which neither core, a registration nor another
        installed plugin (in any state) claims."""
        from gateway.platform_registry import core_ships_platform, platform_registry
        from hermes_cli.plugin_identity import plugin_identity

        ctx = self._require_ctx()
        if name not in _named_platforms(ctx.manifest) or (
                ctx.manifest.source != "bundled" and core_ships_platform(name)):
            return False
        if any(any(platform_registry.snapshot_registration(name, scope=scope))
               for scope in (ctx._manager.scope_key, None)):
            return False
        mine = plugin_identity(ctx.plugin_id)
        return not any(name in _named_platforms(manifest)
                       for key, manifest in ctx._manager.installed_manifests().items() if key not in mine)

    def platform_settings(self, name: str) -> "PlatformSettings":
        """The settings of platform *name*, only for the plugin whose registration of it is current, or for its
        dashboard route while the plugin is not loaded here. Then they are the saved ones: the plugin's code is
        what reads its environment values."""
        from gateway.config_env import own_platform_config, saved_platform_settings
        from gateway.platform_adapter import platform_settings

        entry, home = self._own_platform(name), self._home()
        return self._in_owner_profile(lambda: saved_platform_settings(home, name) if entry is None
                                      else platform_settings(own_platform_config(home, entry)))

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

    def platform(self, name: str) -> "PlatformSettings":
        from gateway.platform_adapter import PlatformSettings
        from hermes_cli.plugin_host_wire import restore

        self._check()
        return restore(self._ctx.policy.platform_settings(name), PlatformSettings)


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


class _PlacementSecrets:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def names(self) -> tuple[str, ...]:
        self._check()
        return tuple(self._ctx.policy.placement_secret_names())

    def get(self, name: str) -> str | None:
        self._check()
        return self._ctx.policy.placement_secret(name)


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

    def redact_output(self, text: str) -> str:
        self._check()
        return self._ctx.policy.redact_output(text)

    def register_value(self, value: str) -> None:
        self._check()
        self._ctx.policy.register_redaction_value(value)

    def redact_value(self, value: object) -> "Json":
        from hermes_sdk.projection import thaw

        self._check()
        return self._ctx.policy.redact_value(thaw(value))

    def proxy_error(self, exc: BaseException | str, *urls: str, proxy: str | None = None) -> str:
        self._check()
        kind = "ProxyError" if isinstance(exc, str) else type(exc).__name__
        return self._ctx.policy.proxy_error(kind, str(exc), [str(url) for url in urls],
                                            None if proxy is None else str(proxy))


class _Events:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def emit(self, event: str, payload: Mapping[str, object] | None = None) -> bool:
        from hermes_sdk.services import _json_object

        self._check()
        return self._ctx.policy.emit_event(event, _json_object(payload)) is True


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

    def protected_paths(self, home: str | Path | None = None) -> tuple[str, ...]:
        self._check()
        return tuple(self._ctx.policy.protected_paths(None if home is None else str(home)))

    def connected_platforms(self) -> tuple[str, ...]:
        self._check()
        return tuple(self._ctx.policy.connected_platforms())

    def session_surface(self) -> str:
        self._check()
        return self._ctx.policy.session_surface()

    def in_delegated_child(self, *, include_subprocesses: bool = False) -> bool:
        self._check()
        return bool(self._ctx.policy.in_delegated_child(include_subprocesses))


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
