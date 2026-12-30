"""The env names only the LAUNCH profile's config.yaml makes a credential, for ``strip_launch_profile_env``.

A credential that config names (``api_key: ${VAR}``, ``api_key_env: VAR``) and the launch environment
itself (a unit file, a container, the shell) supplied is in no .env, and the scrub only knows the names
the BOUND profile's config declares. So a child built for another profile kept it.

A module of its own, using only names older releases of its imports have too: a process started before an
update may hold the previous ``local_env_policy`` and import this one afterwards.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from pathlib import Path

from agent.secret_scope import build_profile_secret_scope
from hermes_cli.config import _ENV_REF_RE, FailedConfigRead, _env_ref_var_name
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_cli.config_backups import load_newest_good_backup
from hermes_cli.config_store import ConfigLayer, ConfigStore, OnReadError
from hermes_cli.home_layout import HomeLayout
from hermes_cli.kanban_worker_env import _HOST_NAMES
from hermes_cli.profile_env import is_global_env, is_process_home
from terminal_backends.local_env_policy import (
    _NUMBERED_SIBLING_RE, _config_credential_env_refs, _config_declared_key_envs, _is_provider_env_blocklisted,
    _managed_declared_key_env)


def launch_config_residue(names: Iterable[str], launch_home: Path, target_home: Path) -> set[str]:
    """Which of *names* (upper-folded env names) a child for *target_home* must not get.

    Not residue: a name the target's own (or the managed) config declares too, a standard provider name
    (the scrub takes both from a child that is scrubbed), and process-wide or host names (a key path
    under ``${HOME}`` or ``${USERPROFILE}``)."""
    launch = {name for name in _declared(launch_home) if name not in _HOST_NAMES and not is_global_env(name)
              and not _is_provider_env_blocklisted(name, frozenset())}
    # ``<NAME>_2``.. is the same credential, as in the scrub.
    found = {name: both for name in names if (both := {name, _NUMBERED_SIBLING_RE.sub("", name)}) & launch}
    target = _declared(target_home) if found else set()
    return {name for name, both in found.items() if not both & target}


def _declared(home: Path) -> set[str]:
    """``local_env_policy._home_declared_key_env`` for *home*, which need not be the bound profile."""
    path = HomeLayout.for_home(home).config_file
    try:
        source = ConfigStore.for_path(path).read(ConfigLayer.RAW, on_error=OnReadError.EMPTY, readonly=True)
    except ConfigBackendUnavailable:  # a SystemExit: whoever needs that config reports it, a strip ends no process
        source = {}
    if isinstance(source, FailedConfigRead):
        source = load_newest_good_backup(path) or {}
    pointers = _config_declared_key_envs({k: v for k, v in source.items() if k != "mcp_servers"})
    managed_names, managed_templates = _managed_declared_key_env()
    names = {name.upper() for name in pointers | _config_credential_env_refs(source)}
    return names | managed_names | _expanded({p for p in pointers if "${" in p} | managed_templates, home)


def _expanded(templates: set[str], home: Path) -> set[str]:
    """The names ``key_env: "${KEY_SLOT}"``-style pointers name for *home*: read from that profile's own
    values as its own process would, never from those of the profile bound now."""
    if not templates:
        return set()
    own, launch = build_profile_secret_scope(home), is_process_home(home)

    def value(ref: re.Match) -> str:
        name = _env_ref_var_name(ref.group(1)) or ""
        found = None if is_global_env(name) else own.get(name)
        if found is None and (launch or is_global_env(name)):
            found = os.environ.get(name)
        return ref.group(0) if found is None else found

    expanded = (_ENV_REF_RE.sub(value, template).strip() for template in templates)
    return {name.upper() for name in expanded if name and "${" not in name}
