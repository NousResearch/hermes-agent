"""The env names only the LAUNCH profile's config.yaml makes a credential, for ``strip_launch_profile_env``.

A credential that config names (``api_key: ${VAR}``, ``api_key_env: VAR``) and the launch environment
itself (a unit file, a container, the shell) supplied is in no .env, and the scrub only knows the names
the BOUND profile's config declares. So a child built for another profile kept it.

A module of its own: a process started before an update may hold the previous ``local_env_policy`` and
import this one afterwards, so what the rule adds must not go into that module. Such a process may also
lack what this module imports or calls: ``local`` then builds the child without the rule.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from itertools import chain
from pathlib import Path

from agent.secret_scope import build_profile_secret_scope
from hermes_cli.config import _ENV_REF_RE, FailedConfigRead, _env_ref_var_name, _raw_config_cache_last
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_cli.config_backups import load_newest_good_backup
from hermes_cli.config_effective import _LAST_GOOD_USER_RAW
from hermes_cli.config_env_refs import process_env_key
from hermes_cli.config_store import ConfigLayer, ConfigStore, OnReadError
from hermes_cli.home_layout import HomeLayout
from hermes_cli.kanban_worker_env import _HOST_NAMES
from hermes_cli.profile_env import is_global_env
from hermes_constants import hermes_home_key
from home_retirement import per_home
from terminal_backends.local_env_policy import (
    _NUMBERED_SIBLING_RE, _config_credential_env_refs, _config_declared_key_envs, _is_provider_env_blocklisted,
    _managed_declared_key_env)

# Per home, what its config declared when it was last readable.
_LAST_DECLARED: dict[str, tuple[set[str], set[str]]] = per_home({})


def launch_config_residue(env: Mapping[str, str], managed: set[str], launch_home: Path, target_home: Path) -> set[str]:
    """Which names of *env* (what a child for *target_home* would otherwise get; the answer is upper-folded)
    it must not get. *managed*: the administrator's names, which stay.

    Not residue: a name the target's own (or the managed) config declares too, a standard provider name
    (the scrub takes both from a child that is scrubbed, but for a name only an inherited slot gives the
    target), and process-wide or host names (a key path under ``${HOME}`` or ``${USERPROFILE}``)."""
    names = {key.upper() for key in env} - managed
    declared, launch_templates = _declared(launch_home)
    launch = {name for name in declared | _expanded(launch_templates, launch_home, os.environ)
              if name not in _HOST_NAMES and not is_global_env(name)
              and not _is_provider_env_blocklisted(name, frozenset())}
    # ``<NAME>_2``.. is the same credential, as in the scrub.
    found = {name: both for name in names if (both := {name, _NUMBERED_SIBLING_RE.sub("", name)}) & launch}
    if not found:
        return set()
    declared, templates = _declared(target_home)
    # A pointer both configs hold (or the managed one) reads a slot the child inherits; any other pointer of the
    # target only the process-wide names. Both as the child will see them, not as this process does.
    child = {process_env_key(key): value for key, value in env.items() if key.upper() not in found}
    target = (declared | _expanded(templates & launch_templates, target_home, child)
              | _expanded(templates - launch_templates, target_home, {k: v for k, v in child.items() if is_global_env(k)}))
    return {name for name, both in found.items() if not both & target}


def _declared(home: Path) -> tuple[set[str], set[str]]:
    """``(names, pointer templates)`` of *home*'s config and the managed one, read as
    ``local_env_policy._home_declared_key_env`` does; *home* need not be the bound profile. A config that
    cannot be read declares what any earlier read in this process, or its good backup, found in it."""
    path = HomeLayout.for_home(home).config_file
    try:
        source = ConfigStore.for_path(path).read(ConfigLayer.RAW, on_error=OnReadError.EMPTY, readonly=True)
    except ConfigBackendUnavailable as exc:  # a SystemExit: whoever needs that config reports it, a strip ends no process
        source = FailedConfigRead(error=exc)
    key = hermes_home_key(home)
    if isinstance(source, FailedConfigRead):
        try:
            backup = load_newest_good_backup(path)
        except OSError:  # the backup directory cannot be read either
            backup = None
        reads = (backup, _LAST_GOOD_USER_RAW.get(str(path)), _raw_config_cache_last(str(path)))
        known = [_LAST_DECLARED.get(key, (set(), set())), *(_named_in(read) for read in reads if read)]
    else:
        known = [_named_in(source)]
        _LAST_DECLARED[key] = known[0]
    names, templates = zip(*known, _managed_declared_key_env())
    return set().union(*names), {_ENV_REF_RE.sub(_plain_ref, template) for template in chain(*templates)}


def _named_in(source: dict) -> tuple[set[str], set[str]]:
    pointers = _config_declared_key_envs({k: v for k, v in source.items() if k != "mcp_servers"})
    return ({name.upper() for name in pointers | _config_credential_env_refs(source)},
            {pointer for pointer in pointers if "${" in pointer})


def _plain_ref(ref: re.Match) -> str:
    """``${VAR}`` for each spelling of it (``${env:VAR}``, ``${ VAR }``), so two configs' pointers compare equal."""
    name = _env_ref_var_name(ref.group(1))
    return f"${{{name}}}" if name else ref.group(0)


def _expanded(templates: set[str], home: Path, inherited: Mapping[str, str]) -> set[str]:
    """The names ``key_env: "${KEY_SLOT}"``-style pointers name for *home*: read from that profile's own
    values as its own process would, never from those of the profile bound now, else from *inherited*."""
    if not templates:
        return set()
    own = build_profile_secret_scope(home)

    def value(ref: re.Match) -> str:
        name = _env_ref_var_name(ref.group(1)) or ""
        found = None if is_global_env(name) else own.get(name)
        if found is None:
            found = inherited.get(process_env_key(name))
        return ref.group(0) if found is None else found

    expanded = (_ENV_REF_RE.sub(value, template).strip() for template in templates)
    return {name.upper() for name in expanded if name and "${" not in name}
