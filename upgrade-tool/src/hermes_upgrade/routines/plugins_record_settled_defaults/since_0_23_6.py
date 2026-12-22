"""Offline defaults. No tree, receipt, success, failure or installer marker writes."""

from pathlib import PurePosixPath

from hermes_upgrade.lib.effective_config import NOT_REPRODUCIBLE, UNRESOLVED, lookup
from hermes_upgrade.passes.plugin_defaults_memory import KEY, State, record

from .identity import directory, identity, installed, sidecar
from .stamp import first_stamp

ROUTINE = "plugins-record-settled-defaults"
SINCE = "0.23.6"

# git grep -n '^default:' <tag> -- 'plugin-catalog/*.yaml', checked against
# hermes_cli/plugin_catalog.py:85-95,224-279,327-342 and default_plugins.py:68-107 (v1.0.2).
# v0.23.6 qqbot/weixin require >=0.24.0 for default; all other defaults absent or false.
# v1.0.0-2 google.yaml:8-15, hermes-mobile-app-connector.yaml:8-15, qqbot.yaml:7-14,
# weixin.yaml:7-14: official, platforms [], requires_hermes met, none still bundled.
# v1.0.2 default_plugins.py:420-435 processes non-platforms then platforms in separate saves.
PHASES = (("google",), ("hermes-mobile-app-connector", "qqbot", "weixin"))


# Copied from hermes-agent v1.0.2 hermes_cli/default_plugins.py:127-134; changes: one raw list at a time.
def recorded(work: dict, key: str) -> set[str]:
    value = work.get(key)
    return set(map(str, value)) if isinstance(value, list) else set()


# hermes_cli/left_core_migration/homes.py:123-137 and plugin_identity.py:71-75.
# Original: preserve unresolved selection facts instead of treating them as empty lists.
def listed(state: State, key: str, names: set[str]) -> bool | None:
    entries = lookup(state.extra.settings, "plugins." + key)
    if entries is UNRESOLVED or entries is NOT_REPRODUCIBLE:
        return None
    if not isinstance(entries, (list, tuple, set, frozenset)):
        return False
    if any(isinstance(item, str) and item in names for item in entries):
        return True
    return None if any(item is UNRESOLVED for item in entries) else False


# plugin_identity.py:281-291; memory_provider_migration.py:63-65; left_core_migration/homes.py:181-203;
# default_plugins.py:225-249 (marker paths). Unknown selections cannot establish a positive choice.
# Copied from hermes-agent v1.0.2 hermes_cli/default_plugins.py:197-222; changes: inline path helpers.
def settled(state: State, name: str, tree: str | None, trees: dict) -> bool:
    exists = state.home.exists
    names = identity(name)
    if tree:
        names = trees.get(tree, names | identity(PurePosixPath(tree).name))
    if listed(state, "disabled", names):
        return True
    if exists(f"cache/default-plugins.installing-{name}"):
        return False
    placed = exists(f"cache/left-core.placed-{name}")
    if tree is None:
        return placed or exists(f"cache/default-plugins.placed-{name}")
    if not (
        exists(f"cache/left-core-default-{name}.failed")
        or placed
        or exists(f"cache/left-core.installing-{name}")
    ):
        return True
    return listed(state, "enabled", names) is True


# v1.0.2 default_plugins.py:388-455 (phase order); no install or cache cleanup for unsettled trees.
# A first stamp that cannot be decided offline is yielded as its report (str) instead of a stamp.
# Copied from hermes-agent v1.0.2 hermes_cli/default_plugins.py:324-384; changes: yield settled sets only.
def additions(work: dict, state: State):
    if state.target == SINCE or state.extra.settings is None:
        return
    stamp = None
    rows = sidecar(state)
    trees = None
    for phase in PHASES:
        own = recorded(work, KEY)
        done = own | recorded(work, "_left_core_installed")
        have = set()
        for name in phase:
            if name in done:
                continue
            try:
                tree = directory(state, rows, name)
            except OSError, ValueError:
                continue  # no in-home directory verdict for this row
            if tree and trees is None:
                trees = installed(state)
            if settled(state, name, tree, trees or {}):
                have.add(name)
        if have:
            stamp = first_stamp(state) if stamp is None else stamp
            yield sorted(own | have), stamp


# Original: probe the first positive phase without staging anything; an owed home is reported.
def pending(work: dict, state: State) -> bool:
    return state.extra.error is not None or next(additions(work, state), None) is not None


# A withheld first stamp is reported with this home (C55/C52), never an implicit success. A failed
# write is caught per home inside its phase (v1.0.2 hermes_cli/default_plugins.py:442-455,
# `_install_phase`): reported once, and the next phase still runs from the unchanged marker, as the
# release re-reads the home's (unwritten) config for it (:329,383-384; SK03).
# Original: each phase sees the previous one's updated marker and bytes.
def run(work: dict, state: State) -> None:
    if state.extra.error is not None:
        state.hold("plugin-defaults", state.extra.error)
        return
    for marker, stamp in additions(work, state):
        if isinstance(stamp, str):
            ident, _, text = stamp.partition(": ")
            state.hold(ident, text)
            return
        record(work, state, marker, stamp)
