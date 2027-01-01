"""What the rest of Hermes says about a feature that left core: install hints for a platform, provider,
terminal backend, host, moved command or plugin name, and the env names and legacy plugin keys the rows
reserve.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from hermes_cli.memory_provider_migration import _install_command
from hermes_cli.left_core_migration import rows as table
from hermes_cli.left_core_migration.homes import (
    _host_isolated, _installed_for_good, adapter_isolation_notice, _isolation_remedy, _plugin_lists, plugin_present,
)
from hermes_cli.left_core_migration.provider_use import _at_host
from hermes_cli.left_core_migration.rows import LeftCoreFeature


def _install_sentence(feature: LeftCoreFeature, home: Optional[Path] = None) -> str:
    from hermes_constants import get_hermes_home
    return (f"{feature.label} moved out of core into the '{feature.plugin}' plugin: install it with "
            f"`{_install_command(feature.plugin, Path(home or get_hermes_home()))}`")


def _platform_feature(platform: str) -> Optional[LeftCoreFeature]:
    return next((f for f in table.LEFT_CORE if f.platform and f.platform == platform), None)


def _install_in_flight() -> bool:
    """Another live process holds the installer lock now (the detached default-plugin child an upgrade starts)."""
    from hermes_cli.default_plugins import _pass_in_flight
    from pm.environments import dependency_home_root
    return _pass_in_flight(Path(dependency_home_root()))


def platform_install_hint(platform: str, home: Optional[Path] = None) -> str:
    """For an unknown platform name that left core: the sentence that names its install command for
    *home* (default: the active home; its enable command when installed but off; while another process is
    installing plugins and the plugin is not there yet, that it is being installed and to retry), else ``""``.
    Appended to "unknown platform" errors (``send_message``, cron delivery). Reads *home*'s files only, never
    its secrets, so a caller on the event loop passes the routed profile's home instead of entering its
    runtime scope."""
    from hermes_constants import get_hermes_home
    feature = _platform_feature(platform)
    if feature is None:
        return ""
    home = Path(home or get_hermes_home())
    # Before the installed-but-off branch: a tree an install still running placed is not yet enabled.
    if _install_in_flight() and not _installed_for_good(home, feature.plugin):
        return (f". {feature.label} moved out of core into the '{feature.plugin}' plugin; another Hermes "
                "process is installing plugins right now: retry in a minute, once it finishes")
    if not plugin_present(feature.plugin, home):
        return f". {_install_sentence(feature, home)}"
    install = _install_command(feature.plugin, home)
    enabled, disabled = _plugin_lists(home, feature.plugin)
    if enabled and not disabled and (off := adapter_isolation_notice(home, feature.label)):
        return f". {off.rstrip('.')}"
    if enabled and not disabled:
        return (f". {feature.label} moved out of core into the '{feature.plugin}' plugin, which is enabled but "
                f"did not load: see `{install.replace(f' plugins install {feature.plugin}', ' logs')}` for the cause")
    enable = install.replace(" install ", " enable ")
    return (f". {feature.label} moved out of core into the '{feature.plugin}' plugin, which is installed but "
            f"off: run `{enable}`")


def platform_install_command(platform: str) -> str:
    """For a platform that left core: its bare install command for the active home, else ``""``. For a
    length-bounded message (a refusal detail) that must lead with the command, never cut it."""
    from hermes_constants import get_hermes_home
    feature = next((f for f in table.LEFT_CORE if f.platform and f.platform == platform), None)
    return _install_command(feature.plugin, Path(get_hermes_home())) if feature else ""


def platform_home_env_var(platform: str) -> str:
    """Cron home-channel env var (``<PLATFORM>_HOME_CHANNEL``) core read for a platform that left core, when its
    ``private_env`` keeps it, else ``""``: a process with no registration for the platform (a profile without the
    plugin, a managed cron worker) still reads the saved home address."""
    feature = next((f for f in table.LEFT_CORE if f.platform and f.platform == platform), None)
    name = f"{platform.upper()}_HOME_CHANNEL"
    return name if feature is not None and name in feature.private_env else ""


def terminal_backend_install_hint(backend: str) -> str:
    """For a ``terminal.backend`` value that left core: the sentence that names its install command for
    the active home, else ``""``. Appended to "unknown terminal backend" errors."""
    feature = next((f for f in table.LEFT_CORE if f.terminal_backend and f.terminal_backend == backend), None)
    return f". {_install_sentence(feature)}" if feature else ""


def _provider_feature(name: str) -> Optional[LeftCoreFeature]:
    key = str(name or "").strip().lower()
    return next((f for f in table.LEFT_CORE if key and key in f.providers), None)


def provider_install_hint(name: str) -> str:
    """For a provider name nothing resolves to that a left-core plugin supplies: the sentence naming its
    install command for the active home (its enable command when installed but disabled; its load error and
    update command when installed but it failed to load), else ``""``.
    Appended to every "unknown provider" error (runtime resolution, ``/model``, ``hermes model``, ``hermes
    auth add``)."""
    feature = _provider_feature(name)
    if feature is None:
        return ""
    from hermes_constants import get_hermes_home
    home = Path(get_hermes_home())
    if not plugin_present(feature.plugin, home):
        return f"{_install_sentence(feature)}."
    command = _install_command(feature.plugin, home)
    if _plugin_lists(home, feature.plugin)[1]:
        return (f"{feature.label} moved out of core into the '{feature.plugin}' plugin, which is installed but "
                f"disabled: run `{command.replace(' install ', ' enable ')}`.")
    # A model-provider plugin loads without plugins.enabled: present, not disabled and no profile = its load failed.
    error = _load_error(feature)
    return (f"{feature.label} moved out of core into the '{feature.plugin}' plugin, which is installed but failed "
            f"to load{f' ({error})' if error else ''}: run `{command.replace(' install ', ' update ')}`, or "
            f"see `hermes logs` for the cause.")


def _load_error(feature: LeftCoreFeature) -> str:
    """The error *feature*'s provider plugin raised on import in the active home, else ``""``."""
    from providers import plugin_load_error
    return plugin_load_error(feature.plugin)


def provider_left_core(name: str) -> bool:
    """*name* is a provider a left-core plugin supplies and no registered profile serves it now: no other
    resolution rung (the models.dev catalog) may stand in for it (it would send the user's token to the
    vendor's endpoint through a generic client)."""
    if _provider_feature(name) is None:
        return False
    from providers import get_provider_profile
    return get_provider_profile(str(name).strip().lower()) is None


def host_install_hint(base_url: str) -> str:
    """For a request rejected by an endpoint at a host a left-core plugin serves while none of that plugin's
    providers is registered (core attached the host's wire quirks itself): the install (or enable) sentence
    for the active home, else ``""``. Printed with non-retryable request errors."""
    feature = next((f for f in table.LEFT_CORE if any(_at_host(str(base_url or ""), h) for h in f.hosts)), None)
    if feature is None or not all(provider_left_core(name) for name in feature.providers):
        return ""
    return provider_install_hint(feature.providers[0])


def profile_env_names() -> frozenset[str]:
    """Every row's :attr:`LeftCoreFeature.profile_env` (static: no discovery)."""
    return frozenset(name for feature in table.LEFT_CORE for name in feature.profile_env)


def launch_env_names() -> frozenset[str]:
    """Every row's :attr:`LeftCoreFeature.launch_env` (static): the generic env writers refuse them."""
    return frozenset(name for feature in table.LEFT_CORE for name in feature.launch_env)


def legacy_plugin_alias(name: str) -> str:
    """The catalog plugin a bundled key that left core now names (``observability/langfuse`` ->
    ``langfuse``), else ``""``."""
    return next((f.plugin for f in table.LEFT_CORE if f.plugin_key and name in (f.plugin_key, *f.plugin_names)), "")


def retired_platform_keys() -> dict[str, str]:
    """``platforms`` map keys a platform that left core was configured under as a bundled plugin: its
    manifest ``name:`` (``weixin-platform``) -> its directory (``weixin``), the platform its catalog plugin
    registers. ``Platform._missing_`` resolved those keys while the bundled plugin shipped."""
    return {name: f.plugin_key.split("/", 1)[1] for f in table.LEFT_CORE
            if f.platform and f.plugin_key.startswith("platforms/") for name in f.plugin_names}


def legacy_plugin_keys(plugin: str) -> set[str]:
    """Bundled keys that now name catalog *plugin* (inverse of :func:`legacy_plugin_alias`)."""
    return {key for f in table.LEFT_CORE if f.plugin_key and f.plugin == plugin for key in (f.plugin_key, *f.plugin_names)}


def moved_command_hint(prog: str, value: str, action: str = "") -> str:
    """For a command a left-core plugin took over: ``hermes auth [<action>] <cli>`` (core's old login
    spelling), core's old nested spelling (``hermes mcp serve``), or the plugin's own ``hermes <cli>`` /
    ``hermes <command>`` / ``hermes <old_cli>`` while the plugin is not loaded, the line saying where it
    went and how to get it for the active home, else ``""``."""
    from hermes_constants import get_hermes_home
    home = Path(get_hermes_home())
    moved = next((f for f in table.LEFT_CORE if f.old_command and f.old_command == f"{prog} {value}"), None)
    if moved is not None:
        present = plugin_present(moved.plugin, home)
        get = "" if present else f" Install it with: `{_install_command(moved.plugin, home)}`."
        return (f"{moved.label} moved out of core into the '{moved.plugin}' plugin: `{moved.old_command}` is now "
                f"`hermes {moved.command}`.{get}")
    if prog == "hermes auth":
        feature = next((f for f in table.LEFT_CORE if f.cli and f.cli == value), None)
    elif prog == "hermes":
        feature = next((f for f in table.LEFT_CORE if value and value in (f.cli, f.command, *f.old_cli)), None)
    else:
        feature = None
    if feature is None:
        return ""
    install = _install_command(feature.plugin, home)
    if not plugin_present(feature.plugin, home):
        get = f" Install it with: `{install}`."
    else:
        get = f" Enable it with: `{install.replace(' install ', ' enable ')}`." if prog == "hermes" else ""
    if prog == "hermes auth":
        old = " ".join(p for p in ("hermes auth", action, value) if p)
        return (f"{feature.label} moved out of core into the '{feature.plugin}' plugin: `{old}` is now "
                f"`hermes {value} {action or 'login'}`.{get}")
    label = f"`hermes {value}`" if value in feature.old_cli else feature.label
    if plugin_present(feature.plugin, home) and _host_isolated(home):
        # The plugin loads in the plugin host, which registers no CLI commands: enabling changes nothing.
        return (f"{label} moved out of core into the '{feature.plugin}' plugin, whose commands are not available "
                f"with plugins.isolation: host; {_isolation_remedy()}.")
    return f"{label} moved out of core into the '{feature.plugin}' plugin, which is not loaded.{get}"


def moved_plugin_hint(name: str) -> str:
    """For a plugin name nothing resolves to (so the plugin is not installed): the bundled key of a
    plugin that left core (``observability/langfuse``) or its catalog name, the line naming the install
    command for the active home, else ``""``. Appended to "No plugin named ..." errors."""
    feature = next((f for f in table.LEFT_CORE if f.plugin_key and name in (f.plugin_key, f.plugin)), None)
    return f"{_install_sentence(feature)}." if feature else ""
