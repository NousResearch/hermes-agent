"""Read-only reads of one home: its config.yaml (managed overlay applied), merged ``platforms.<name>``
blocks, ``.env`` values, ``auth.json``, plugin lists and plugin trees on disk, and the host's plugin-isolation
mode. The predicates and the migrator read a home only through these.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)


def _host_isolated(home: Path) -> bool:
    """*home*'s effective ``plugins.isolation`` (managed overlay applied, as the loader reads it) is ``host``."""
    from gateway import config_loader
    from hermes_cli.plugin_isolation import ISOLATION_HOST, isolation_mode
    try:
        config = config_loader.read_yaml_layers(home)
    except Exception:  # malformed config.yaml: the loader still applies the administrator's overlay
        logger.debug("left-core: unreadable config for %s", home, exc_info=True)
        from hermes_cli.managed_scope import apply_managed_overlay
        config = apply_managed_overlay({})
    return isolation_mode(config) == ISOLATION_HOST


def _isolation_remedy() -> str:
    """What restores in-process loading: the user's own setting, or the administrator's when it is pinned."""
    from hermes_cli.managed_scope import is_key_managed
    if is_key_managed("plugins.isolation"):
        return "your administrator pins plugins.isolation: host (managed config), so ask them to allow in_process"
    return "set plugins.isolation: in_process to keep it"


def adapter_isolation_notice(home: Path, label: str) -> str:
    """For a platform plugin in *home*: that its adapter cannot run there and what turns it on, else ``""``. Core's
    bundled adapters were exempt from ``plugins.isolation: host``; a plugin's cannot run in the plugin host. The
    setting covers every plugin of the profile, so Hermes only names it."""
    if not _host_isolated(home):
        return ""
    from hermes_cli.managed_scope import is_key_managed
    from hermes_cli.memory_provider_migration import _profile_command
    remedy = ("Your administrator pins that setting (managed config), so ask them to allow in_process."
              if is_key_managed("plugins.isolation") else
              f"To turn it on, run `{_profile_command('config set plugins.isolation in_process', home)}` and restart the "
              "gateway; every plugin of this profile then runs inside Hermes.")
    return (f"This profile sets plugins.isolation: host, where platform adapters cannot load: {label} "
            f"stays off until the profile loads plugins in-process. {remedy}")


def _isolation_notice(lost: str) -> Callable[..., str]:
    """Core ran its bundled plugins in-process under ``plugins.isolation: host``; a catalog plugin runs in the
    profile's plugin host, where *lost* is not available. Said on every migration outcome, never weakened
    away: the profile chose to keep non-bundled code out of the Hermes process."""
    def notice(home: Path, *, process_env: bool = False) -> str:
        if not _host_isolated(home):
            return ""
        return f"This profile runs with plugins.isolation: host, where {lost}; {_isolation_remedy()}."
    return notice


def _read_config(home: Path) -> dict:
    from hermes_cli.config_backend import read_config_doc
    try:
        data = read_config_doc(home / "config.yaml")
    except Exception:  # missing/unreadable/invalid YAML: nothing we can see is in use
        return {}
    return data if isinstance(data, dict) else {}


def _layered_config(home: Path) -> dict:
    """*home*'s config.yaml with the managed overlay applied, as the plugin loader reads it; ``{}`` when the
    user file is malformed (the loader's own read then fails open too)."""
    from gateway import config_loader
    try:
        return config_loader.read_yaml_layers(home)
    except Exception:  # health: allow BLE001 -- malformed config.yaml: nothing the loader honours either
        logger.debug("left-core: unreadable config for %s", home, exc_info=True)
        return {}


def _merged_platform_block(home: Path, name: str) -> Optional[dict]:
    """Platform *name*'s block as the gateway loader builds it for *home* (``config_loader.platform_blocks``,
    the one normalized view: key case and aliases, every layer, the malformed-layer fallback); ``None`` when no
    layer names it. Its ``gateway.<name>`` shorthand counts before the platform's plugin registers."""
    from gateway import config_loader
    return config_loader.platform_blocks(home, also=frozenset({name})).get(name)


def platform_configured_on(home: Path, name: str) -> bool:
    """Platform *name* is on in *home*'s config files as the gateway loader reads them
    (:func:`_merged_platform_block`), so the last explicit ``enabled`` wins. A stored token with no
    ``enabled`` anywhere counts too. Env credentials are the caller's to check. Read-only; works before
    the platform's plugin loads."""
    return _block_on(_merged_platform_block(home, name))


def _block_on(block: Optional[dict]) -> bool:
    """A merged block (:func:`_merged_platform_block`) turns its platform on: ``enabled``, or a stored token
    with no ``enabled`` anywhere."""
    if block is None:
        return False
    platform = _platform_config(block)
    return platform.enabled or ("enabled" not in block and bool(str(platform.token or "").strip()))


def _platform_config(block: dict):
    """``PlatformConfig`` of a merged block, read for its ``enabled``, token and ``extra``. A saved
    ``home_channel`` (``/sethome``) is left out: it names a ``Platform`` a left-core platform has only once
    its plugin loads, so parsing it before the install raised and stopped the home's whole migration."""
    from gateway.config import PlatformConfig
    return PlatformConfig.from_dict({**block, "home_channel": None})


def _toolset_listed(config: dict, names: frozenset[str], *, own_platform: str = "") -> bool:
    """A toolset in *names* is selected in ``platform_toolsets`` or the top-level ``toolsets`` list.

    *own_platform*'s row is skipped: it scopes that platform's own sessions, which only exist once the
    platform is on (:func:`platform_configured_on`). The installers copy cli-config.yaml.example into
    config.yaml, and it carried ``homeassistant: [hermes-homeassistant]`` until Home Assistant left core,
    so that row alone is not use."""
    rows = config.get("platform_toolsets")
    # Only platform rows were string-saved by older builds (the runtime parses those); the top level is list-only.
    from hermes_cli.toolset_validation import parse_platform_toolsets_value
    selections = [parse_platform_toolsets_value(sel) for platform, sel in rows.items()
                  if platform != own_platform] if isinstance(rows, dict) else []
    selections.append(config.get("toolsets"))
    return any(isinstance(sel, list) and any(str(item) in names for item in sel) for sel in selections)


def _auth_store(home: Path) -> dict:
    """*home*'s ``auth.json``; ``{}`` when missing, unreadable or invalid (no login we can see)."""
    from utils import read_json_or_empty
    return read_json_or_empty(home / "auth.json")


def _plugins_listed(home: Path, identity) -> tuple[bool, bool]:
    """Whether *home*'s ``plugins.enabled`` / ``plugins.disabled`` name the plugin with *identity*
    (``plugin_identity.plugin_listed``, the loader's rule), read with the managed overlay applied like the
    loader's config, so an administrator's pinned list counts."""
    from hermes_cli.plugin_identity import plugin_listed
    from gateway import config_loader
    try:
        plugins = config_loader.read_yaml_layers(home).get("plugins")
    except Exception:  # malformed config.yaml: the loader enables nothing from it either
        logger.debug("left-core: unreadable config for %s", home, exc_info=True)
        return False, False
    plugins = plugins if isinstance(plugins, dict) else {}

    identity = frozenset(identity)
    return plugin_listed(identity, plugins.get("enabled")), plugin_listed(identity, plugins.get("disabled"))


def _plugin_lists(home: Path, plugin: str, *, also: tuple[str, ...] = ()) -> tuple[bool, bool]:
    """Whether catalog *plugin* (by its catalog name or a core-era key, ``plugin_identity``) or a name in
    *also* is in *home*'s ``plugins.enabled`` / ``plugins.disabled`` (:func:`_plugins_listed`)."""
    from hermes_cli.plugin_identity import plugin_identity
    return _plugins_listed(home, plugin_identity(plugin) | set(also))


def _tree_lists(home: Path, plugin: str) -> tuple[bool, bool]:
    """:func:`_plugins_listed` for the tree *home* has for *plugin*, by the names the loader gives that tree."""
    from hermes_cli.plugin_identity import tree_identity
    return _plugins_listed(home, tree_identity(home / "plugins", home / "plugins" / plugin, default=plugin))


def _bundled_plugin_selected(home: Path, plugin: str) -> bool:
    """*plugin*'s bundled copy was on for *home*: in ``plugins.enabled`` and not in ``plugins.disabled``
    (which wins, as in the loader)."""
    enabled, disabled = _plugin_lists(home, plugin)
    return enabled and not disabled


def _home_env(home: Path, name: str, *, process_env: bool) -> str:
    """*name* as *home*'s dotenv layers resolve it (:func:`~hermes_cli.env_loader.resolve_home_dotenv`), else
    from the secret scope bound for *home* (a multiplexed secondary's external secret sources live only there),
    else, with *process_env* and for the launch home only, the process environment."""
    from agent.secret_scope import current_secret_scope, current_secret_scope_home
    from hermes_cli.env_loader import resolve_home_dotenv
    from hermes_constants import get_routing_process_hermes_home, hermes_home_key
    value = resolve_home_dotenv(home).get(name, "").strip()
    scope_home = current_secret_scope_home()
    if not value and scope_home and hermes_home_key(scope_home) == hermes_home_key(home):
        value = str((current_secret_scope() or {}).get(name) or "").strip()
    if not value and process_env and hermes_home_key(home) == hermes_home_key(get_routing_process_hermes_home()):
        value = os.environ.get(name, "").strip()
    return value


def _gateway_entries(home: Path, platform: str) -> list:
    """What the gateways serving *home* recorded about *platform*: the record every gateway keeps of the platforms it started
    (``gateway_state.json``: *home*'s own, or the multiplexer's ``<profile>:<platform>`` entry in the root home,
    or in *home* itself when its profile launched the multiplexer; the bare names there are the default's).
    It sees what this process cannot: credentials only the gateway service's environment holds. Profile clones
    and backup imports leave the file out, so an entry is this home's own."""
    from gateway.status import profile_platforms_from_multiplexer, read_runtime_status
    from hermes_constants import get_default_hermes_root, profile_name_for_home
    profile = profile_name_for_home(home) or ""
    own = read_runtime_status(home / "gateway_state.json") or {}
    host = read_runtime_status(get_default_hermes_root(home=home) / "gateway_state.json")
    ran = profile_platforms_from_multiplexer(own, profile) if own.get("served_profiles") else own.get("platforms") or {}
    return [entries[platform] for entries in (ran, profile_platforms_from_multiplexer(host, profile)) if platform in entries]


def gateway_ran_platform(home: Path, platform: str) -> bool:
    """A gateway serving *home* ran *platform* (:func:`_gateway_entries`), bundled adapter or plugin."""
    return bool(_gateway_entries(home, platform))


def core_ran_platform(home: Path, plugin: str, platform: str, left_at: int) -> bool:
    """*home*, whose config.yaml is missing or unstamped, ran *platform* while core shipped it (config schema
    below *left_at*). The gateway's record says so, unless it is about the plugin instead:

    * an entry names the schema of the core that wrote it; one at *left_at* or later is the plugin's;
    * an entry without one is from a core before that field. Every `hermes plugins` install, enable, disable and
      removal stamps config.yaml, so in this home no plugin ran and nobody removed one. ``adapter_unavailable``
      there only says the platform was asked for;
    * a tree in the home, or its bare name in ``plugins.enabled`` / ``plugins.disabled``, is the person's own choice."""
    if plugin_present(plugin, home) or any(_plugins_listed(home, (plugin,))):
        return False

    def cores(entry: object) -> bool:
        if not isinstance(entry, dict):
            return False
        written_at = entry.get("config_version")
        if written_at is None:
            return entry.get("error_code") != "adapter_unavailable"
        return isinstance(written_at, int) and written_at < left_at
    return any(cores(entry) for entry in _gateway_entries(home, platform))


def plugin_present(plugin: str, home: Path) -> bool:
    """Installed in *home* (enabled or not: a user who disabled it chose to). Read-only."""
    return (home / "plugins" / plugin).is_dir()


def _placed(home: Path, plugin: str) -> Path:
    """Written when a failed automatic install left *plugin*'s tree in *home* (a refused enable)."""
    return home / "cache" / f"left-core.placed-{plugin}"


def _placed_copy_removed(home: Path, plugin: str) -> bool:
    """An automatic install (this migrator's or ``default_plugins``') left *plugin*'s tree with its enable refused
    (its placed marker), and the tree is gone: the user removed it, which sticks as it does after a finished install.
    ``default_plugins`` clears both markers before it discards such a tree itself."""
    from hermes_cli.default_plugins import placed_marker
    return not plugin_present(plugin, home) and (_placed(home, plugin).exists() or placed_marker(home, plugin).exists())


def _installing(home: Path, plugin: str) -> Path:
    """Present while this migrator's install of *plugin* runs: written before it starts, removed once its outcome
    is handled. One left behind marks an interrupted install (the tree may be on disk, never enabled)."""
    return home / "cache" / f"left-core.installing-{plugin}"


def left_core_unfinished(home: Path, plugin: str) -> bool:
    """This migrator's automatic install of *plugin* in *home* did not finish: its enable was refused (placed
    marker) or it was interrupted (installing marker). Its tree is owed, not the home's."""
    return _placed(home, plugin).exists() or _installing(home, plugin).exists()


def _installed_for_good(home: Path, plugin: str) -> bool:
    """*plugin* is in *home* to stay: on disk, and not just the tree a refused or interrupted automatic install
    (this migrator's or ``default_plugins``') left that nobody enabled or disabled since (that one is owed, and
    the next attempt enables it in place)."""
    from hermes_cli.default_plugins import left_unfinished
    if not plugin_present(plugin, home):
        return False
    owed = left_core_unfinished(home, plugin) or left_unfinished(home, plugin)
    return not owed or any(_tree_lists(home, plugin))
