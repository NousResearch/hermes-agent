"""Host facts for model-provider packages: manifest, declared secrets, settings and child environment."""

from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import date, time
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from . import owner_login
from .owned_logins import ModelPackage

if TYPE_CHECKING:
    from hermes_cli.plugins_manifest import PluginManifest

CLI_LOGIN_DIRS = "cli-logins"

_PROXY_ENV = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY")
# Passed to every CLI besides the basic runtime names. A provider's own ``AcpOptions.env`` may replace them.
NETWORK_ENV = ("USER", "LOGNAME", "TZ", *_PROXY_ENV, *(name.lower() for name in _PROXY_ENV),
               "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "NODE_EXTRA_CA_CERTS")


def model_manifest(directory: Path, installed: Path | None = None, *,
                   frozen: Mapping[Path, bytes] | None = None) -> "PluginManifest":
    """*directory*'s manifest. A package its parent plugin lists under ``provides_model_providers`` is keyed
    ``<plugin>/<dir>``, as provider discovery labels it: its own ``name`` may be another plugin's.
    *installed*: where the package is installed, when *directory* is a copy of it."""
    from hermes_cli.plugin_identity import tree_key
    from hermes_cli.plugins_manifest import companion_providers, parse_manifest_file
    from pm.plugin_declarations import native_manifest_file, read_native_manifest
    from .manifest import _manifest

    parent = (installed or directory).parent
    owner = native_manifest_file(parent)
    owned = read_native_manifest(owner) if owner else {}
    prefix = parent.name if directory.name in companion_providers(owned.get("provides_model_providers"), parent) else ""
    if frozen is None:
        manifest = parse_manifest_file(_manifest(directory), directory, "user", prefix)
    else:
        # Match _manifest on the regular files admitted by HostedRevision.
        files = [name for name in ("plugin.yaml", "plugin.yml") if Path(name) in frozen]
        if len(files) != 1 or Path("__init__.py") not in frozen:
            raise ValueError("Expected one provider manifest and package entry point")
        manifest = parse_manifest_file(directory / files[0], directory, "user", prefix, frozen=frozen)
    if manifest is None or manifest.kind != "model-provider":
        raise ValueError("Expected a model-provider manifest")
    if prefix:
        manifest.companion_of = str(tree_key("", parent.name, owned.get("name", parent.name)))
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

    def inherited_login_dir(self) -> Path | None: ...

    def cli_prefix(self) -> str: ...

    def owner_setting(self, key: str) -> tuple[object, ...]: ...

    def plugin_setting(self, key: str) -> tuple[object, ...]: ...

    def process_env(self, keep: tuple[str, ...]) -> dict[str, str]: ...

    def env_present(self, names: tuple[str, ...]) -> frozenset[str]: ...

    def logins(self, provider: str, operation: str, arguments: Mapping[str, object]) -> object: ...

    def serves_other_profile(self) -> bool: ...

    def owner_secret(self, name: str) -> str | None: ...

    def is_owner_path(self, name: str, path: str) -> bool | None: ...


class ProfileModelHost:
    """Answers for one model package from the profile scope bound to the calling thread.

    *installed* is the package's installed directory when *manifest* was read from a copy. *published* names
    the profiles it registered.
    """

    def __init__(self, manifest: "PluginManifest", installed: Path | None = None,
                 published: Collection[str] = ()) -> None:
        self._manifest = manifest
        self._installed = installed or Path(manifest.path or "")
        # Resolved now: a profile link renamed later still leads to the same package.
        self._package = ModelPackage(manifest, self._installed.resolve(), published)

    def login_dir(self) -> Path:
        from hermes_constants import get_hermes_home

        return self._login_dir_in(get_hermes_home())

    def inherited_login_dir(self) -> Path | None:
        from hermes_cli.auth import _global_auth_file_path

        self._package.require_reviewed()
        lender = _global_auth_file_path()  # None in the default profile, or with auth.inherit_default_logins off
        return None if lender is None else self._login_dir_in(lender.parent)

    def _login_dir_in(self, home: Path) -> Path:
        from hermes_cli.plugins_state import _plugin_data_namespace

        key = self._manifest.key  # the package's own name, unless scoped to the plugin that ships it
        folder = _plugin_data_namespace(key, "") if "/" in key or "\\" in key else key
        return home / CLI_LOGIN_DIRS / folder

    def cli_prefix(self) -> str:
        from hermes_constants import profile_cli_selector

        return f"hermes {profile_cli_selector()}".rstrip()

    def owner_setting(self, key: str) -> tuple[object, ...]:
        return owner_setting(self._manifest.key, key)

    def plugin_setting(self, key: str) -> tuple[object, ...]:
        return plugin_setting(self._manifest.companion_of or self._manifest.key, key)

    def process_env(self, keep: tuple[str, ...]) -> dict[str, str]:
        return process_env(keep, self._manifest)

    def env_present(self, names: tuple[str, ...]) -> frozenset[str]:
        return env_present(names, self._manifest)

    def logins(self, provider: str, operation: str, arguments: Mapping[str, object]) -> object:
        return self._package.logins(provider, operation, arguments)

    def serves_other_profile(self) -> bool:
        return owner_login.serves_other_profile()

    def owner_secret(self, name: str) -> str | None:
        return owner_login.owner_secret(self._manifest, self._installed, name)

    def is_owner_path(self, name: str, path: str) -> bool | None:
        return owner_login.is_owner_path(self._manifest, self._installed, name, path)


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


def plugin_setting(plugin: str, key: str) -> tuple[object, ...]:
    """*plugin*'s setting *key* in the serving profile's config as a one-item tuple, empty where it is not set."""
    from hermes_cli.config import load_config_readonly
    from hermes_cli.plugins_state import _nested_plugin_value, _plugin_relative_segments, _plugin_settings_entry

    segments = _plugin_relative_segments(key)
    entry = _plugin_settings_entry(load_config_readonly(), plugin) or {}
    unset = object()
    value = _nested_plugin_value(entry.get("settings"), segments, unset)
    return () if value is unset else (_plain_setting(value),)


def _plain_setting(value: object) -> object:
    """A copy of a YAML value holding what the plugin host's wire carries, so both loaders return the same."""
    if isinstance(value, (date, time)):  # a datetime is a date
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(_plain_setting(name)): _plain_setting(item) for name, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain_setting(item) for item in value]
    return value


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
    own = _own_values(base)
    # A profile's own HTTPS_PROXY also replaces an inherited https_proxy, which many clients read first.
    inherited = base.keys() - {spelling for key in own for spelling in (key.upper(), key.lower())}
    for name in NETWORK_ENV:
        if name in own:
            env[name] = own[name]
        elif name in inherited:
            env[name] = base[name]
    for name in names:
        value = get_secret(name)
        if value is not None:
            env[name] = value
    return env


def _own_values(base: Mapping[str, str]) -> dict[str, str]:
    """What the serving profile sets itself. The launch profile's secret scope also holds the environment Hermes was
    started with, so there only a name its files set, or a value bound over that environment, is its own."""
    import os

    from agent.secret_scope import current_secret_scope
    from hermes_cli.profile_env import is_global_env
    from hermes_cli.secret_snapshot import current_profile_secret_snapshot

    bound = current_secret_scope() or {}
    if owner_login.serves_other_profile():
        own = dict(bound)
    else:
        own = {key: bound.get(key, base.get(key, value)) for key, value in current_profile_secret_snapshot().values.items()}
        own |= {key: value for key, value in bound.items() if value != os.environ.get(key)}
    return {key: value for key, value in own.items() if not is_global_env(key)}


def env_present(names: Sequence[str], manifest: "PluginManifest") -> frozenset[str]:
    """Which of *names* have a non-empty value for the serving profile, before the scrub removes any.

    A value from the ``.env`` or secret source of another profile does not count.
    """
    from agent.secret_scope import get_secret
    from hermes_cli.plugins_manifest import require_declared_env
    from terminal_backends.local import build_subprocess_env

    for name in names:
        require_declared_env(manifest, name)
    env = build_subprocess_env(scrub_secrets=False, inherit_profile_home=False, strip_launch_profile=True)
    return frozenset(name for name in names if get_secret(name) or env.get(name))
