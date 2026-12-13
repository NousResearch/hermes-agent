"""Predicates for features that left core other than platforms and providers: bundled plugins
(Spotify, Langfuse, Google Meet, the Teams pipeline), the Singularity terminal backend, agent imports and
Camofox.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from hermes_cli.left_core_migration.homes import (
    _auth_store, _bundled_plugin_selected, _home_env, _plugin_lists, _plugins_listed, _read_config, _toolset_listed,
)

logger = logging.getLogger(__name__)


def spotify_in_use(home: Path, *, process_env: bool = False) -> bool:
    """What made core's Spotify tools usable for *home*: a login stored in its ``auth.json``
    (``providers.spotify``, written by ``hermes auth spotify``) or the ``spotify`` toolset selected
    for a platform. The tools were opt-in and login-gated, so a client id alone is not use."""
    providers = _auth_store(home).get("providers")
    state = providers.get("spotify") if isinstance(providers, dict) else None
    if isinstance(state, dict) and (state.get("access_token") or state.get("refresh_token")):
        return True
    return _toolset_listed(_read_config(home), frozenset({"spotify"}))


def langfuse_in_use(home: Path, *, process_env: bool = False) -> bool:
    """What made core trace to Langfuse for *home*: the bundled ``observability/langfuse`` selected
    (:func:`_bundled_plugin_selected`). The plugin was opt-in, so keys in ``.env`` alone are not use."""
    return _bundled_plugin_selected(home, "langfuse")


def google_meet_in_use(home: Path, *, process_env: bool = False) -> bool:
    """What made core run Google Meet for *home*: ``google_meet`` (the bundled key and manifest name, the
    only spellings core's loader matched) in ``plugins.enabled``, with no spelling of it in
    ``plugins.disabled``. The plugin was opt-in, so its keys or a saved login alone are not use."""
    return _plugins_listed(home, ("google_meet",))[0] and not _plugin_lists(home, "google-meet")[1]


def teams_pipeline_selected(home: Path) -> Optional[bool]:
    """Whether *home* enables the Teams meeting pipeline (:func:`teams_pipeline_in_use`), or ``None`` when its
    config does not read cleanly right now (a half-saved edit): the caller keeps its last answer, as the
    gateway keeps its last good config."""
    from gateway import config_loader
    try:
        config_loader.read_yaml_layers_readonly(home)
    except Exception:  # whatever the reader raises on a bad file: this answer is "unknown", not "off"
        logger.debug("left-core: unreadable config for %s; keeping the last pipeline decision", home, exc_info=True)
        return None
    return teams_pipeline_in_use(home)


def teams_pipeline_in_use(home: Path, *, process_env: bool = False) -> bool:
    """What made core run the Teams meeting pipeline for *home*: the bundled ``teams_pipeline`` selected
    (:func:`_bundled_plugin_selected`; core's gateway wiring also accepted ``teams-pipeline``). The plugin was
    opt-in, so ``MSGRAPH_*`` credentials or a ``meeting_pipeline`` block alone are not use."""
    return _bundled_plugin_selected(home, "teams-pipeline")


def singularity_in_use(home: Path, *, process_env: bool = False) -> bool:
    """What made core run its Singularity backend for *home*: ``terminal.backend`` (or the legacy
    ``terminal.env_type``) set to ``singularity`` in its config (managed overlay applied, as the bridge
    reads it), else ``TERMINAL_ENV=singularity`` from its dotenv layers as ``load_hermes_dotenv`` resolves
    them (the home's ``.env``, then the administrator-managed ``.env`` with override, ``${VAR}``
    references expanded: :func:`~hermes_cli.env_loader.resolve_home_dotenv`). config.yaml wins over
    both, as in the bridge. *process_env* (startup) also counts a ``TERMINAL_ENV`` the process received
    from its environment (systemd unit, Docker, shell export), for the launch home only: ``TERMINAL_*``
    is process-global (``get_secret`` never scopes it), so for any other served home it is the launch
    profile's backend, not this one's."""
    from gateway import config_loader
    try:
        terminal = config_loader.read_yaml_layers_readonly(home).get("terminal")
    except Exception:  # malformed config.yaml: the bridge reads nothing from it either
        logger.debug("left-core: unreadable config for %s", home, exc_info=True)
        terminal = None
    terminal = terminal if isinstance(terminal, dict) else {}
    configured = str(terminal.get("backend") or terminal.get("env_type") or "").strip()
    if not configured:
        from hermes_cli.env_loader import resolve_home_dotenv
        configured = resolve_home_dotenv(home).get("TERMINAL_ENV", "").strip()
    if not configured and process_env:
        from hermes_constants import get_routing_process_hermes_home, hermes_home_key
        if hermes_home_key(home) == hermes_home_key(get_routing_process_hermes_home()):
            configured = os.environ.get("TERMINAL_ENV", "").strip()
    return configured.lower() == "singularity"


def agent_imports_in_use(home: Path, *, process_env: bool = False) -> bool:
    """*home* registered a ``hermes import-agent`` source for ``--sync`` (its ``import-sync.json``,
    which scheduled syncs read). A one-shot import leaves no other trace, and installing the plugin
    for every home would add a command nobody asked for; the old spelling names the install."""
    return (home / "import-sync.json").is_file()


def camofox_in_use(home: Path, *, process_env: bool = False) -> bool:
    """What made core run its Camofox backend for *home*, read the way core selected it
    (``tools/browser_camofox.is_camofox_mode``): a CDP endpoint (``browser.cdp_url`` or
    ``BROWSER_CDP_URL``) won over Camofox; a stored selection (``browser.cloud_provider``, or
    ``use_gateway`` = the managed row) decided alone, Camofox only when it names ``camofox``; with
    none stored, ``CAMOFOX_URL`` in its dotenv layers (the process env too for the launch home with
    *process_env*). ``browser.camofox`` settings never selected it: a leftover block without an
    address ran browser_exec. Config is the raw config.yaml, as core read it; read-only."""
    from utils import is_truthy_value
    browser = _read_config(home).get("browser")
    browser = browser if isinstance(browser, dict) else {}
    if str(browser.get("cdp_url") or "").strip() or _home_env(home, "BROWSER_CDP_URL", process_env=process_env):
        return False
    if is_truthy_value(browser.get("use_gateway")):
        return False
    provider = browser.get("cloud_provider")
    selected = str(provider).strip().lower() if provider is not None else ""
    if selected:
        return selected == "camofox"
    return bool(_home_env(home, "CAMOFOX_URL", process_env=process_env))
