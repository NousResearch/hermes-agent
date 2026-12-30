"""Host facts for model-provider packages: manifest, declared secrets, owner settings and child environment."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from hermes_cli.plugins_manifest import PluginManifest

CLI_LOGIN_DIRS = "cli-logins"


def model_manifest(directory: Path, installed: Path | None = None, *,
                   frozen: Mapping[Path, bytes] | None = None) -> "PluginManifest":
    """*directory*'s manifest. A package its parent plugin lists under ``provides_model_providers`` is keyed
    ``<plugin>/<dir>``, as provider discovery labels it: its own ``name`` may be another plugin's.
    *installed*: where the package is installed, when *directory* is a copy of it."""
    from hermes_cli.plugins_manifest import companion_providers, parse_manifest_file
    from pm.plugin_declarations import native_manifest_file, read_native_manifest
    from .manifest import _manifest

    parent = (installed or directory).parent
    owner = native_manifest_file(parent)
    declared = read_native_manifest(owner).get("provides_model_providers") if owner else None
    prefix = parent.name if directory.name in companion_providers(declared, parent) else ""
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

    def cli_prefix(self) -> str: ...

    def owner_setting(self, key: str) -> tuple[object, ...]: ...

    def process_env(self, keep: tuple[str, ...]) -> dict[str, str]: ...


class ProfileModelHost:
    """Answers for one model package from the profile scope bound to the calling thread."""

    def __init__(self, manifest: "PluginManifest") -> None:
        self._manifest = manifest

    def login_dir(self) -> Path:
        from hermes_cli.plugins_state import _plugin_data_namespace
        from hermes_constants import get_hermes_home

        key = self._manifest.key  # the package's own name, unless scoped to the plugin that ships it
        folder = _plugin_data_namespace(key, "") if "/" in key or "\\" in key else key
        return get_hermes_home() / CLI_LOGIN_DIRS / folder

    def cli_prefix(self) -> str:
        from hermes_constants import profile_cli_selector

        return f"hermes {profile_cli_selector()}".rstrip()

    def owner_setting(self, key: str) -> tuple[object, ...]:
        return owner_setting(self._manifest.key, key)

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
