"""What a model package may learn about the profile its Hermes process was started for, and who allows it."""

import logging
import os
import sys
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hermes_cli.plugins_manifest import PluginManifest

logger = logging.getLogger(__name__)

OWNER_SECRET_RULE = ("reading a value of the profile Hermes was started for is offered only to plugins bundled with "
                     "Hermes or installed from the Hermes plugin catalog at tier verified or official")


def _in_detached_cron_worker() -> bool:
    """Whether this process is a gateway's separate cron worker. It starts with the fired profile's home and
    environment, so nothing in it shows which profile the gateway was started for."""
    if os.environ.get("_HERMES_CRON_EXTERNAL_WORKER"):  # set while the job runs; plugins load before that
        return True
    spec = sys.modules["__main__"].__spec__
    return spec is not None and spec.name == "cron.scheduler"


def serves_other_profile() -> bool:
    from agent.secret_scope import is_multiplex_active, serves_other_profile as scope_serves_other_profile

    return scope_serves_other_profile() or (is_multiplex_active() and _in_detached_cron_worker())


def _require_reviewed(manifest: "PluginManifest", installed: Path) -> None:
    """Refuse a package that is neither bundled nor a reviewed catalog install in the serving profile.

    *installed* is where the package lives, not a copy its code was imported from. A package shipped inside
    a plugin answers with that plugin's install record."""
    from hermes_cli.plugin_identity import bundled_plugins_dir
    from hermes_cli.plugins_cmd_catalog import login_backend_provenance_error

    bundled = Path(os.path.realpath(installed)).is_relative_to(os.path.realpath(bundled_plugins_dir()))
    owner = installed.parent if "/" in manifest.key else installed
    error = login_backend_provenance_error(
        replace(manifest, source="bundled" if bundled else "user", path=str(owner)), rule=OWNER_SECRET_RULE)
    if error:
        raise PermissionError(error)


def _sharing_is_off(manifest: "PluginManifest") -> bool:
    """Whether an owner config turns sharing off. One that cannot be read, or holds no recognizable boolean, does.

    A package shipped inside a plugin is also turned off in that plugin's settings, where `plugin_setting` reads."""
    from hermes_cli.plugin_sdk.model_host import owner_setting
    from utils.booleans import parse_bool

    key = manifest.owner_secret_opt_out
    if not key:
        raise ValueError("Declare owner_secret_opt_out, the bool setting an install owner turns sharing off with")
    try:
        values = [value for section in (manifest.key, manifest.companion_of) if section
                  for value in owner_setting(section, key)]
    except PermissionError as error:
        logger.warning("%s: %s; not sharing the owner's values", manifest.key, error)
        return True
    chosen = [value for value in values if value is not None and value != ""]
    if not chosen:
        spec = manifest.config_schema.get(key)
        chosen = [spec.get("default") or False] if isinstance(spec, Mapping) else [True]
    return any(parse_bool(value, default=True) for value in chosen)


def _launch_value(name: str) -> str | None:
    from agent.secret_scope import is_multiplex_active
    from hermes_constants import get_routing_process_hermes_home
    from tui_gateway.launch_profile_policy import launch_secret_scope, launch_template_env

    templates = launch_template_env() if is_multiplex_active() else None
    return launch_secret_scope(get_routing_process_hermes_home(), template_env=templates).get(name) or None


def owner_secret(manifest: "PluginManifest", installed: Path, name: str) -> str | None:
    from hermes_cli.plugins_manifest import require_declared_env

    require_declared_env(manifest, name)
    _require_reviewed(manifest, installed)
    if _sharing_is_off(manifest) or _in_detached_cron_worker():
        return None
    return _launch_value(name)


def is_owner_path(manifest: "PluginManifest", installed: Path, name: str, path: str) -> bool | None:
    from hermes_cli.plugins_manifest import require_declared_env

    require_declared_env(manifest, name)
    _require_reviewed(manifest, installed)
    if not os.path.isabs(path):
        raise ValueError("Compare an absolute path")
    if _in_detached_cron_worker():
        return None
    value = (_launch_value(name) or "").strip()
    if not value:
        return False
    owner = os.path.expanduser(value)
    if not os.path.isabs(owner):  # it leads wherever the process reading it runs
        return None
    if os.path.normcase(os.path.realpath(owner)) == os.path.normcase(os.path.realpath(path)):
        return True
    try:
        return os.path.samefile(owner, path)
    except OSError:
        return False
