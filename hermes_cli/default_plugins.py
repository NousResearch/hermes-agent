"""Catalog plugins every home gets: entries marked ``default: true`` (official or verified tier).

Each home gets each default plugin installed at its catalog pin and enabled exactly once. The home
records it under ``_default_plugins_installed`` in its config.yaml (the left-core migrator records its
one-time install the same way), so a user who removes or disables a default plugin keeps that choice
through every later update. A default the home already has, enabled or disabled by the user, is
recorded without reinstalling; one left on disk but never enabled (a refused enable leaves the tree)
is enabled on the next attempt.

When it runs:
- At the end of every source install and ``hermes update`` (``update_cmd_maint``'s maintenance tail,
  in the foreground, for every profile home).
- As a bounded foreground preflight (:func:`ensure_defaults` / ``python -m hermes_cli.default_plugins
  ensure``) before the first backend/gateway start in Docker, Desktop, and ``hermes profile create``
  (the install runs in a detached child that survives a timeout so a deadline never cuts an install
  short). The preflight holds only for the defaults a start needs (:func:`start_waits_for`); gateway
  platform defaults install after them in the same child while the start goes on.
- On CLI starts (including Nix/Termux and already-maintained revisions), the boot-bootstrap step
  (:func:`step_install_default_plugins`) checks local state only (zero network) and spawns the detached
  child (:func:`spawn_install`) whenever the revision, live catalog cache, or default set needs a pass.

Nothing is fetched where ``security.allow_lazy_installs`` is off, and a failed attempt backs the next
one off (an hour, doubling to a week). The start preflight honours that too: when every pending default just
failed for this revision and default set, a start goes on instead of waiting on the same installs again.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import logging
import math
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Optional

from hermes_cli.default_plugins_ensure import (
    DEFAULT_ENSURE_TIMEOUT, ENSURE_EXIT_OK, ENSURE_EXIT_OWED, ENSURE_EXIT_SKIPPED, ENSURE_EXIT_TIMEOUT,
    PROFILE_CREATE_ENSURE_TIMEOUT, _CHILD_LOCK_WAIT, _RESULT_MAX_AGE, _check_ensure_fast_path,
    _cleanup_stale_results, _ensure_child_work, _ensure_payload, _install_subset_and_record,
    _launch_ensure_child, _pending_names, _read_child_result, _record_settled_only, _result_path,
    _run_child, _write_child_result, ensure_defaults, main,
)

logger = logging.getLogger(__name__)

_INSTALLED_KEY = "_default_plugins_installed"
_BACKOFF = "default-plugins"  # memory_provider_migration failure-stamp name, in the default home


def _is_remote_config_backend(home: Optional[Path] = None) -> bool:
    """Whether the configured config backend is remote, checked without network I/O."""
    from hermes_cli.env_loader import selected_config_backend_name
    return selected_config_backend_name(home) == "remote"


def _live_catalog_unreachable() -> bool:
    """True when the live catalog fetch failed (empty/None OR fell back to an expired stale cache)."""
    from hermes_cli.plugin_catalog import fetch_live_catalog, live_fetch_recently_failed
    return not (fetch_live_catalog() or {}).get("entries") or live_fetch_recently_failed()


def _runs_here(entry) -> bool:
    from hermes_cli.plugins_cmd import PluginOperationError
    from hermes_cli.plugins_cmd_catalog import refuse_incompatible_catalog_entry
    try:
        refuse_incompatible_catalog_entry(entry)  # the install gate's own platform/version verdict
    except PluginOperationError:
        return False
    return True


def _core_still_ships(entry) -> bool:
    """A platform plugin taking over a platform this core still bundles stands down on it: its
    ``register()`` returns early while ``plugins/platforms/<name>`` is a package here (the check below
    is that same test), so installing it by default only costs a clone and a dependency generation.
    It becomes a default on the core that drops the platform."""
    from hermes_cli.plugins import get_bundled_plugins_dir
    return entry.category == "platform" and (
        get_bundled_plugins_dir() / "platforms" / entry.name / "__init__.py").is_file()


def start_waits_for(entry) -> bool:
    """Whether a start (Docker, Desktop, ``profile create``) holds for *entry*: every kind but a gateway
    platform. A platform plugin that lands after the gateway booted is served by that gateway at once: the
    install's ``reload-plugins`` nudge re-discovers plugins and the platform reconcile starts the adapter it
    registers (its dependencies are adopted in place, ``pm.environments_adopt``). A model or memory provider,
    tools, hooks, skills and commands are read when a process or a session starts, so they are installed first."""
    return entry.category != "platform"


def _filter_defaults(entries: list) -> list:
    from hermes_cli.plugin_catalog import DEFAULT_TIERS
    return [entry for entry in entries
            if entry.default and entry.tier in DEFAULT_TIERS and _runs_here(entry) and not _core_still_ships(entry)]


def default_entries() -> list:
    """Catalog entries marked default that this OS and this Hermes can run (live catalog, else in-tree).
    The tier is checked here too: the live/in-tree merge can carry ``default`` onto a community entry."""
    from hermes_cli.plugin_catalog import load_catalog_live
    return _filter_defaults(load_catalog_live())


_UNPATCHED_DEFAULT_ENTRIES = default_entries


def _cached_default_entries(max_age: Optional[float] = None) -> Optional[list]:
    """Default entries readable without network I/O, or ``None`` when the live cache is missing or older
    than *max_age* (default: the catalog TTL).

    Honours a monkeypatched :func:`default_entries` in tests; otherwise reads ``cache/plugin-catalog.json``
    via :func:`hermes_cli.plugin_catalog.load_catalog_cached` so startup never blocks on HTTP.
    """
    if default_entries is not _UNPATCHED_DEFAULT_ENTRIES:
        return default_entries()
    from hermes_cli.plugin_catalog import load_catalog_cached
    merged = load_catalog_cached() if max_age is None else load_catalog_cached(max_age)
    return None if merged is None else _filter_defaults(merged)


def _recorded(home: Path, *, own_only: bool = False) -> set[str]:
    """Plugins *home* already got automatically: this installer's marker, plus (unless *own_only*)
    the left-core migrator's, so a plugin either one installed and the user removed stays removed."""
    from hermes_cli.left_core_migration.migrate import _INSTALLED_KEY as _LEFT_CORE_KEY
    from hermes_cli.left_core_migration.homes import _read_config
    config = _read_config(home)
    keys = (_INSTALLED_KEY,) if own_only else (_INSTALLED_KEY, _LEFT_CORE_KEY)
    return {str(n) for key in keys if isinstance(config.get(key), list) for n in config[key]}


def _all_recorded(homes: list[Path], entries: list) -> bool:
    """True when every home in *homes* has recorded every entry in *entries*."""
    if not entries:
        return True
    for home in homes:
        done = _recorded(home)
        if any(entry.name not in done for entry in entries):
            return False
    return True


def _record(home: Path, names: set[str]) -> None:
    """Set only the marker key: a one-key write re-reads the file as it writes, so another process's
    edit to the rest of *home*'s config (a running gateway, the user) is never overwritten."""
    from hermes_cli.config import atomic_config_write, read_user_config_raw
    from hermes_cli.config_backend import config_exists, write_config_key
    from hermes_cli.left_core_migration.migrate import _stamp_created
    path = home / "config.yaml"
    done = _recorded(home, own_only=True)
    marker = sorted(done | names)
    if config_exists(path):
        write_config_key(path, _INSTALLED_KEY, marker)
        return
    config = read_user_config_raw(path)
    config[_INSTALLED_KEY] = marker
    _stamp_created(home, config)
    atomic_config_write(path, config)


def _recorded_dir(home: Path, entry) -> Optional[Path]:
    """The dir *home*'s install record ties to *entry*'s catalog name, in either record shape
    (``catalog.name``, or the older top-level ``catalog_name``), else None. Read by path, not by binding
    *home* (the installer's lookup reads the bound home only, and a bind at boot would freeze the launch
    environment)."""
    from hermes_cli.plugins_provenance import read_sidecar_rows
    plugins = home / "plugins"
    for name, row in read_sidecar_rows(plugins).items():
        block = row.get("catalog") if isinstance(row, dict) else None
        named = block.get("name") if isinstance(block, dict) else (row.get("catalog_name") if isinstance(row, dict) else None)
        if named == entry.name and (plugins / name).is_dir():
            return plugins / name
    return None


def _installed_dir(home: Path, entry) -> Optional[Path]:
    """*home*'s install of *entry*: :func:`_recorded_dir`, else the dir of that name."""
    plugins = home / "plugins"
    return _recorded_dir(home, entry) or (plugins / entry.name if (plugins / entry.name).is_dir() else None)


def _resumable(home: Path, entry, leftover: Optional[Path]) -> bool:
    """*leftover* is the tree the left-core migrator placed whose enable was refused (its ``left-core.placed``
    marker), and its install record names *entry*: the retry resumes that install in place (the installer
    enables a recorded, not enabled catalog tree as it is) instead of discarding it, so the copy and anything
    local in it survive a failed refetch. A tree without that record is discarded and fetched again."""
    from hermes_cli.left_core_migration.homes import _placed as _left_core_placed
    return (leftover is not None and _left_core_placed(home, entry.name).exists()
            and _recorded_dir(home, entry) == leftover)


def _settled(home: Path, entry) -> bool:
    """*home* already has *entry*: a plugin the user explicitly disabled, a tree the user put there
    (enabled or not, it is theirs), or one an earlier automatic attempt left (this installer's failed
    attempt, or the left-core migrator's refused enable) that someone has since enabled or disabled.
    Explicit ``plugins.disabled`` is checked before any stale ``installing`` marker so a crashed
    automatic attempt never deletes or re-enables a plugin the user disabled."""
    from hermes_cli.left_core_migration.homes import _placed as _left_core_placed
    from hermes_cli.left_core_migration import left_core_unfinished
    from hermes_cli.left_core_migration.homes import _plugins_listed
    from hermes_cli.memory_provider_migration import _failure_stamp
    from hermes_cli.plugin_identity import plugin_identity, tree_identity
    target = _installed_dir(home, entry)
    # Judged by the names the loader gives the tree (its core-era keys too), else the catalog name's.
    identity = plugin_identity(entry.name) if target is None else tree_identity(home / "plugins", target,
                                                                                 default=entry.name)
    enabled, disabled = _plugins_listed(home, identity)
    if disabled:
        return True
    if _installing(home, entry).exists():
        return False
    if target is None:
        # The tree an automatic attempt left (either installer's refused enable) is gone: the user removed it.
        return _placed(home, entry).exists() or _left_core_placed(home, entry.name).exists()
    if not _failure_stamp(home, _attempt(entry.name)).exists() and not left_core_unfinished(home, entry.name):
        return True  # neither installer left it unfinished: the user's tree
    return enabled


def _attempt(name: str) -> str:
    """Failure-stamp name of this home's automatic install of the default *name*."""
    return f"default-{name}"


def _note_failed_pass(root: Path, names: set[str], entries: list) -> None:
    """Back the next pass off and remember what failed, for which revision and default set."""
    from hermes_cli.memory_provider_migration import _note_failure
    from utils import atomic_write_text
    _note_failure(root, _BACKOFF)
    record = {"identity": _identity(), "defaults_hash": _defaults_hash(entries), "names": sorted(names)}
    try:
        atomic_write_text(_state(root, "failed"), json.dumps(record), tmp_prefix="default-plugins.failed.tmp-")
    except OSError as exc:  # without the record a start repeats the pass, as it did before
        logger.debug("default plugins: failure record not written: %s", exc)


def _just_failed(root: Path, homes: list[Path], entries: list) -> list[str]:
    """The pending defaults, when a pass now would only repeat installs that just failed; else ``[]``.

    Every pending (home, plugin) must have its own live attempt stamp and be named by the failure record of
    this revision and default set: a new profile, a new or re-pinned default, an app update, or an enable that
    only lost a write race (never recorded as failed) is installed at once."""
    from hermes_cli.memory_provider_migration import _failed_recently
    if not _failed_recently(root, _BACKOFF):
        return []
    try:
        record = json.loads(_state(root, "failed").read_text(encoding="utf-8-sig"))
        same = record["identity"] == _identity() and record["defaults_hash"] == _defaults_hash(entries)
        failed = set(record["names"])
    except (OSError, ValueError, TypeError, KeyError):
        return []
    if not same:
        return []
    pending = [(home, name) for home in homes for name in _pending_names([home], entries)]
    # Only platform defaults left: a start never waits on those, and their pass retries them as before.
    waited = {entry.name for entry in entries if start_waits_for(entry)}
    if not any(name in waited for _, name in pending):
        return []
    if not all(name in failed and _failed_recently(home, _attempt(name)) for home, name in pending):
        return []
    return list(dict.fromkeys(name for _, name in pending))


def _placed(home: Path, entry) -> Path:
    """Written when a failed automatic attempt left *entry*'s tree on disk (a refused enable)."""
    return placed_marker(home, entry.name)


def placed_marker(home: Path, name: str) -> Path:
    """:func:`_placed` by catalog name."""
    return home / "cache" / f"default-plugins.placed-{name}"


def _installing(home: Path, entry) -> Path:
    """Present while an automatic install of *entry* runs: written before the install starts, removed once
    it reported (ok, or a handled failure that stamped it). One left behind marks an interrupted install
    (the tree may be on disk without its dependencies admitted), which the next pass redoes."""
    return installing_marker(home, entry.name)


def installing_marker(home: Path, name: str) -> Path:
    """:func:`_installing` by catalog name."""
    return home / "cache" / f"default-plugins.installing-{name}"


def left_unfinished(home: Path, name: str) -> bool:
    """An automatic install of *name* in *home* did not finish: its ``installing`` marker outlived it (killed),
    or its ``placed`` marker says the tree is on disk but the enable was refused. Either tree is owed."""
    return installing_marker(home, name).exists() or placed_marker(home, name).exists()


def forget_unfinished(home: Path, name: str) -> None:
    """Another installer finished *name* in *home* under :func:`installer_lock`: the markers this installer
    left (:func:`left_unfinished`) describe an install nobody runs now (the lock is held by the caller), so
    they come off; left behind, the next pass would discard the finished tree and a send would wait on them."""
    installing_marker(home, name).unlink(missing_ok=True)
    placed_marker(home, name).unlink(missing_ok=True)


def _phase_timer() -> tuple[Callable[[object], None], Callable[[], str]]:
    """An ``on_step`` hook and a formatter for one install's phases: fetch+place runs until the Python
    packages phase (or, without Python dependencies, the load phase: enabling is folded into placing),
    enable+deps until the load phase, load until the install returned."""
    started = time.monotonic()
    marks: dict[str, float] = {}

    def on_step(phase: object) -> None:
        marks.setdefault(str(getattr(phase, "value", phase)), time.monotonic())

    def report() -> str:
        end = time.monotonic()
        load = marks.get("loading_tools", end)
        deps = min(marks.get("python_packages", load), load)
        return (f"fetch+place {deps - started:.1f}s, enable+deps {load - deps:.1f}s, "
                f"load {end - load:.1f}s, total {end - started:.1f}s")
    return on_step, report


def _invoke_install(install: Callable, name: str, *, discard: Optional[Path],
                    on_step: Callable[[object], None]) -> dict:
    """Call *install*, passing ``on_step`` when the callable accepts it (keeps older test doubles working)."""
    params = inspect.signature(install).parameters
    if "on_step" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return install(name, discard=discard, on_step=on_step)
    return install(name, discard=discard)


def fetch_policy(home: Path) -> str:
    """``"allowed"``, ``"denied"`` (``security.allow_lazy_installs`` off, or the env opt-out) or
    ``"unreadable"`` for *home* (managed overlay applied). Nothing is fetched unless allowed, but an
    unreadable config keeps the home owed, so a repaired file is picked up. Read without binding the
    profile: a whole-profile bind at boot would freeze the launch environment before boot sets it up."""
    if os.environ.get("HERMES_DISABLE_LAZY_INSTALLS", "").strip().lower() in ("1", "true", "yes"):
        return "denied"
    from hermes_cli.config_layers import read_yaml_layers
    try:
        security = read_yaml_layers(home).get("security")
    except Exception:  # health: allow BLE001 -- a malformed or unreadable config never grants a fetch
        logger.debug("default plugins: unreadable config for %s", home, exc_info=True)
        return "unreadable"
    allowed = (security if isinstance(security, dict) else {}).get("allow_lazy_installs", True) is True
    return "allowed" if allowed else "denied"


def fetch_allowed(home: Path) -> bool:
    return fetch_policy(home) == "allowed"


def install_defaults(home: Path, *, say: Callable[[str], None] = logger.info,
                     entries: Optional[list] = None) -> dict:
    """Install and enable every default plugin *home* never had. ``installed`` lists what this call
    installed, ``owed`` what is still to fetch (a failed install), ``raced`` the owed ones whose enable only
    lost to other writers of the plugin selection (only when there are any). One plugin's failure never raises."""
    from hermes_cli.left_core_migration.migrate import _first_cause, _install_into
    from hermes_cli.observability.shared_metrics.install_origin import install_origin
    from hermes_cli.left_core_migration.homes import _placed as _left_core_placed
    from hermes_cli.memory_provider_migration import _home_label, _note_failure, _note_success, kept_off_sentence
    result: dict = {"installed": [], "owed": []}
    policy = fetch_policy(home)
    if policy == "unreadable":
        return {**result, "owed": [str(home)]}
    if policy == "denied":
        return {**result, "skipped": "lazy-installs-disabled"}
    done = _recorded(home)
    pending = [entry for entry in (default_entries() if entries is None else entries) if entry.name not in done]
    have = {entry.name for entry in pending if _settled(home, entry)}
    install = _install_into(home, consent=True)  # a reviewed default: its dependencies come with it
    for entry in pending:
        if entry.name in have:
            _installing(home, entry).unlink(missing_ok=True)
            continue
        on_step, timing = _phase_timer()
        try:
            # A tree still on disk here is one an earlier automatic attempt left and nobody chose since
            # (_settled): discarded first, so a re-pin cannot wedge the retry at "already exists". Its
            # placed marker goes with it, since a tree missing because WE removed it is not the user's
            # removal. The install runs at this home's catalog pin, never an explicit ref (a ref off that
            # pin is recorded as a user's ``--ref`` hold that unattended updates never move), and
            # unforced, so it never overwrites another plugin already at the destination.
            # The installing marker goes down first and comes off only once the install reported, so
            # a kill between placing the tree and admitting its dependencies is redone next pass.
            # The left-core migrator's refused-enable tree is resumed in place instead (_resumable).
            leftover = _installed_dir(home, entry)
            if _resumable(home, entry, leftover):
                leftover = None
            marker = _installing(home, entry)
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch()
            if leftover is not None:
                _placed(home, entry).unlink(missing_ok=True)
                _left_core_placed(home, entry.name).unlink(missing_ok=True)
            with install_origin("default"):  # outermost: the migrator's installer below says migration
                outcome = _invoke_install(install, entry.name, discard=leftover, on_step=on_step)
        except Exception as exc:  # health: allow BLE001 -- network, uv or kill list: reported per plugin, never raised
            outcome = {"ok": False, "error": str(exc)}
        say(f"  · timing {entry.name}: {timing()} ({'ok' if outcome.get('ok') else 'failed'})")
        if outcome.get("ok"):
            _note_success(home, _attempt(entry.name))
            _placed(home, entry).unlink(missing_ok=True)
            _left_core_placed(home, entry.name).unlink(missing_ok=True)  # the migrator's unfinished tree is done
            _installing(home, entry).unlink(missing_ok=True)
            have.add(entry.name)
            result["installed"].append(entry.name)
            say(f"  ⚠ Installed default plugin '{entry.name}' for {_home_label(home)}, but "
                f"{kept_off_sentence(entry.name, home)}" if outcome.get("kept_disabled") else
                f"  ✓ Installed default plugin '{entry.name}' for {_home_label(home)}")
            continue
        result["owed"].append(entry.name)
        if outcome.get("raced"):
            result.setdefault("raced", []).append(entry.name)
        _note_failure(home, _attempt(entry.name))  # marks a tree it left as ours to retry, not the user's
        if _installed_dir(home, entry) is not None:
            _placed(home, entry).parent.mkdir(parents=True, exist_ok=True)
            _placed(home, entry).touch()
        _installing(home, entry).unlink(missing_ok=True)  # a handled failure: the stamp above now governs
        say(f"  ⚠ Default plugin '{entry.name}' could not be installed for {_home_label(home)}: "
            f"{_first_cause(str(outcome.get('error') or ''))}. Hermes retries at a later start; "
            f"`hermes plugins install {entry.name}` installs it now.")
    if have:
        _record(home, have)
    return result


def _install_defaults_for_homes(
    target_homes: list[Path],
    *,
    say: Callable[[str], None] = print,
    wait: float = 900.0,
    lock: Optional[Callable] = None,
    entries: Optional[list] = None,
    on_start_ready: Optional[Callable[[dict, list[str]], None]] = None,
    _entries_out: Optional[list] = None,
    _allowed_out: Optional[list] = None,
) -> dict:
    """Install defaults for *target_homes*. Catalog is read once; one home's failure never stops the next.

    The defaults a start waits for (:func:`start_waits_for`) go first in every home; *on_start_ready* is then
    called with the outcome so far and the platform defaults still pending, before those install."""
    summary: dict = {"installed": [], "owed": []}
    policies = {home: fetch_policy(home) for home in target_homes}
    summary["owed"] += [str(home) for home, policy in policies.items() if policy == "unreadable"]
    homes = [home for home, policy in policies.items() if policy == "allowed"]
    if _allowed_out is not None:
        _allowed_out[:] = homes
    resolved_entries = (default_entries() if entries is None else list(entries)) if homes else []
    if _entries_out is not None:
        _entries_out[:] = resolved_entries
    if homes and _live_catalog_unreachable():  # an expired offline cache has none or just failed HTTP
        # Offline: the in-tree defaults still install, but one the live catalog added since this release
        # is unknown, so the pass is owed until the live catalog is read.
        summary["owed"].append("live catalog")
    if not resolved_entries:
        return summary
    from contextlib import nullcontext
    from hermes_cli.plugins_cmd_install import shared_clones
    from pm.client import one_worker
    acquire_lock = lock if lock is not None else (lambda: installer_lock(wait))
    asked = time.monotonic()
    # The lock: never two installers in one home (an update tail beside a detached child). Every home
    # installs each entry at the same catalog pin, so one clone serves them all, and one PM worker
    # serves every home's publish and enable requests in turn; each home's install still runs whole
    # (kill list, scan, record, publish, enable) from its own copy, as its own PM requests.
    first = [entry for entry in resolved_entries if start_waits_for(entry)]
    later = [entry for entry in resolved_entries if not start_waits_for(entry)]
    with acquire_lock(), (shared_clones() if len(homes) > 1 else nullcontext()), one_worker(), \
            _pass_record(homes, resolved_entries):
        locked = time.monotonic()
        _install_phase(homes, first, summary, say)
        if on_start_ready is not None:
            on_start_ready({key: list(value) for key, value in summary.items()}, _pending_names(homes, later))
        _install_phase(homes, later, summary, say)
    if summary["installed"] or summary["owed"]:  # a pass that installed nothing stays quiet (update tail)
        say(f"default plugins pass: lock wait {locked - asked:.1f}s, installs {time.monotonic() - locked:.1f}s, "
            f"{len(homes)} home(s), installed {summary['installed'] or 'none'}, owed {summary['owed'] or 'none'}")
    return summary


def _install_phase(homes: list[Path], entries: list, summary: dict, say: Callable[[str], None]) -> None:
    """Install *entries* in every one of *homes*, adding each home's outcome to *summary*."""
    if not entries:
        return
    for home in homes:
        try:
            outcome = install_defaults(home, say=say, entries=entries)
        except Exception:  # health: allow BLE001 -- one home (unreadable config.yaml) never stops the rest; retried next run
            logger.warning("default plugins skipped for %s", home, exc_info=True)
            outcome = {"installed": [], "owed": [str(home)]}
        summary["installed"] += outcome["installed"]
        summary["owed"] += outcome["owed"]
        if outcome.get("raced"):
            summary.setdefault("raced", []).extend(outcome["raced"])


def install_defaults_all_homes(*, say: Callable[[str], None] = print, wait: float = 900.0) -> dict:
    """Every profile home sharing this install (the default home plus each live profile). The catalog is
    read once; one home's failure never stops the next. Waits up to *wait* seconds for another installer
    to finish (``TimeoutError`` past that)."""
    from pm.plugins_state import dependency_homes
    return _install_defaults_for_homes(list(dependency_homes()), say=say, wait=wait)


_LOCAL_LOCK_GUARD = threading.Lock()
_LOCAL_LOCK_DEPTH: dict[Path, int] = {}


@contextmanager
def installer_lock(wait: float):
    """The OS-held lock every unattended plugin installer holds: this default set, the left-core migrator
    and the gateway-start catalog platform install (the kernel frees it when its holder dies). Raises
    ``TimeoutError`` when another holder keeps it past *wait* seconds. Not reentrant: hold it around one
    pass, never around a call that takes it again."""
    from hermes_cli.auth import _file_lock
    from pm.environments import dependency_home_root
    lock_path = _state(Path(dependency_home_root()), "lock").resolve()
    with _file_lock(lock_path, threading.local(), wait, "another default plugin install is running"):
        with _LOCAL_LOCK_GUARD:
            _LOCAL_LOCK_DEPTH[lock_path] = _LOCAL_LOCK_DEPTH.get(lock_path, 0) + 1
        try:
            yield
        finally:
            with _LOCAL_LOCK_GUARD:
                remaining = _LOCAL_LOCK_DEPTH.get(lock_path, 1) - 1
                if remaining <= 0:
                    _LOCAL_LOCK_DEPTH.pop(lock_path, None)
                else:
                    _LOCAL_LOCK_DEPTH[lock_path] = remaining


def wait_out_other_pass(wait: float, *, on_wait: Callable[[], object] = lambda: None) -> bool:
    """Wait up to *wait* seconds for an unattended installer pass another process runs (it holds
    :func:`installer_lock`) to end, calling *on_wait* first when one does. A pass enables what it installs,
    so a user's selection write read before one of those enables is refused as raced; the write waits here
    before reading instead. This process's own pass is never waited on (an installer's own enable runs
    under it). True once none runs."""
    from pm.environments import dependency_home_root
    if not _pass_in_flight(Path(dependency_home_root())):
        return True
    on_wait()
    try:
        with installer_lock(wait):
            return True
    except TimeoutError:
        return False


@contextmanager
def _pass_record(homes: list[Path], entries: list):
    """While a pass holds :func:`installer_lock`: which defaults it owes in which home, so a start that timed
    out on the lock can tell this pass (whose platforms the running gateway serves as they land) from an
    installer that will not install them (:func:`installing_in_background`)."""
    from hermes_constants import hermes_home_key
    from pm.environments import dependency_home_root
    from utils import atomic_write_text
    path = _state(Path(dependency_home_root()), "pass")
    owed = {hermes_home_key(home): _pending_names([home], entries) for home in homes}
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps({"pid": os.getpid(), "started": time.time(), "owed": owed}),
                      tmp_prefix=f"{path.name}.tmp-")
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def installing_in_background(home: Path, name: str) -> bool:
    """A default-plugins pass running now (its process alive) owes *name* in *home* and has not failed it yet:
    the plugin lands without this caller, and a running gateway starts its platform then (no restart)."""
    from hermes_cli._subprocess_compat import pid_exists_stdlib
    from hermes_cli.memory_provider_migration import _failure_stamp
    from hermes_constants import hermes_home_key
    from pm.environments import dependency_home_root
    try:
        record = json.loads(_state(Path(dependency_home_root()), "pass").read_text(encoding="utf-8-sig"))
        pid, started, owed = int(record["pid"]), float(record["started"]), record["owed"][hermes_home_key(home)]
    except (OSError, ValueError, TypeError, KeyError):
        return False
    if name not in owed or pid <= 0 or not pid_exists_stdlib(pid):
        return False
    try:  # a failure this pass stamped: nothing lands, the start's own retry wording holds
        return _failure_stamp(home, _attempt(name)).stat().st_mtime < started
    except OSError:
        return True


# ── settled marker (identity + default-set hash) ─────────────────────────────

def _pass_in_flight(root: Path) -> bool:
    """Another live process holds :func:`installer_lock` (a holder stamps its pid into the lock file
    while it holds it). Read, never acquired: a boot must not wait on it."""
    from hermes_cli._subprocess_compat import pid_exists_stdlib
    lock_path = _state(root, "lock")
    with _LOCAL_LOCK_GUARD:
        if _LOCAL_LOCK_DEPTH.get(lock_path.resolve(), 0) > 0:
            return False
    try:
        pid = int(lock_path.read_text(encoding="utf-8-sig").split()[0])
    except OSError as exc:
        # Windows msvcrt byte-0 locks are mandatory for other readers: the CRT read fails with EACCES
        # (a PermissionError carrying no winerror). This process does not hold the lock, so another does.
        return os.name == "nt" and isinstance(exc, PermissionError)
    except (ValueError, IndexError):
        return False
    return pid > 0 and pid != os.getpid() and pid_exists_stdlib(pid)


def _state(root: Path, name: str) -> Path:
    return root / "cache" / f"default-plugins.{name}"


def _identity() -> str:
    from hermes_cli.boot_bootstrap import current_install_identity
    from pm.paths import install_root
    return current_install_identity(install_root()) or ""


def _defaults_hash(entries: list) -> str:
    """Stable digest of the sorted default plugin names and pinned SHAs."""
    spec = "\n".join(sorted(f"{e.name}:{getattr(e, 'sha', '')}" for e in entries))
    return hashlib.sha256(spec.encode("utf-8")).hexdigest()


def _live_cache_signature(max_age: Optional[float] = None) -> Optional[str]:
    """Fast freshness + file-stat signature of ``cache/plugin-catalog.json`` when present and younger than
    *max_age* (default: the catalog TTL)."""
    from hermes_cli.plugin_catalog import live_cache_signature
    return live_cache_signature() if max_age is None else live_cache_signature(max_age)


def _read_settled_record(path: Path) -> dict:
    """Read ``cache/default-plugins.settled``; legacy plain-text identity files return ``defaults_hash=None``."""
    empty: dict = {"identity": "", "defaults_hash": None, "defaults": None, "live_cache_sig": {}}
    try:
        raw = path.read_text(encoding="utf-8-sig").strip() if path.is_file() else ""
    except OSError:
        return empty
    if not raw:
        return empty
    if not raw.startswith("{"):
        return {**empty, "identity": raw}
    try:
        data = json.loads(raw)
    except ValueError:
        return empty
    if not isinstance(data, dict):
        return empty
    dhash, live_sig, defaults = data.get("defaults_hash"), data.get("live_cache_sig"), data.get("defaults")
    return {
        "identity": data["identity"] if isinstance(data.get("identity"), str) else "",
        "defaults_hash": dhash if isinstance(dhash, str) and dhash else None,
        "defaults": [str(n) for n in defaults] if isinstance(defaults, list) else None,
        # One catalog-copy signature per home (each profile has its own copy); a legacy single string proves none.
        "live_cache_sig": {str(k): v for k, v in live_sig.items() if isinstance(v, str) and v}
        if isinstance(live_sig, dict) else {},
    }


def _read_settled(path: Path) -> tuple[str, Optional[str]]:
    """Read ``(identity, defaults_hash)`` from ``cache/default-plugins.settled``."""
    rec = _read_settled_record(path)
    return rec["identity"], rec["defaults_hash"]


def _write_settled(path: Path, identity: str, defaults_hash: str, *,
                   default_names: Optional[list[str]] = None, live_cache_sig: Optional[str] = None,
                   other_sigs: Optional[dict] = None) -> None:
    from hermes_cli.plugin_catalog import _live_cache_path
    from utils import atomic_write_text
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {"identity": identity, "defaults_hash": defaults_hash}
    if default_names is not None:
        payload["defaults"] = sorted(default_names)
    if live_cache_sig is not None:
        payload["live_cache_sig"] = {**(other_sigs or {}), str(_live_cache_path()): live_cache_sig}
    atomic_write_text(path, json.dumps(payload), tmp_prefix=f"{path.name}.tmp-")


def _is_settled_for(root: Path, entries: list) -> bool:
    saved_id, saved_hash = _read_settled(_state(root, "settled"))
    return saved_hash is not None and saved_id == _identity() and saved_hash == _defaults_hash(entries)


def _fast_settled_hit(root: Path, allowed_homes: list[Path], max_age: Optional[float] = None) -> bool:
    """True when the settled marker proves the install identity, the live catalog cache (younger than
    *max_age*, default the TTL), and every allowed home's recorded defaults are unchanged — avoiding
    parsing all in-tree catalog YAML files."""
    if default_entries is not _UNPATCHED_DEFAULT_ENTRIES:
        return False
    rec = _read_settled_record(_state(root, "settled"))
    if rec["defaults_hash"] is None or rec["defaults"] is None:
        return False
    from hermes_cli.plugin_catalog import _live_cache_path
    live_sig = _live_cache_signature(max_age)
    if live_sig is None or live_sig != rec["live_cache_sig"].get(str(_live_cache_path())) or rec["identity"] != _identity():
        return False
    expected = rec["defaults"]
    return not expected or all(all(name in _recorded(home) for name in expected) for home in allowed_homes)


def _note_home_settled(root: Path, entries: list, live_sig: Optional[str]) -> None:
    """The parse proved this home's catalog copy (*live_sig*, taken before the parse) names the settled
    default set: add its signature beside the other homes', so this home's next start skips the parse."""
    if live_sig is None:
        return
    try:
        with installer_lock(0):
            rec = _read_settled_record(_state(root, "settled"))
            if rec["defaults_hash"] == _defaults_hash(entries) and rec["identity"] == _identity():
                _write_settled(_state(root, "settled"), rec["identity"], rec["defaults_hash"],
                               default_names=[e.name for e in entries], live_cache_sig=live_sig,
                               other_sigs=rec["live_cache_sig"])
    except (TimeoutError, OSError):
        return  # optional fast-path hint: never block on another pass or fail a settled read


def _pending_without_live_catalog(root: Path, allowed_homes: list[Path]) -> Optional[list[str]]:
    """With the live catalog copy missing or past its TTL: the platform defaults still pending, when every home
    in *allowed_homes* got its defaults before and nothing a start waits for (:func:`start_waits_for`) is
    pending by the catalogs already on this machine; None when a start must wait for the installer.

    Zero network I/O. Those catalogs are the last download, whatever its age (names only: its pins are never
    installed from here), and the one this release ships, which names a default the update itself added. A
    default promoted since is unknown to both, so nothing this home uses needs it yet: the background pass
    (:func:`refresh_in_background`) installs it. A home that never got its defaults waits for the live list."""
    from hermes_cli.plugin_catalog import load_catalog
    if _fast_settled_hit(root, allowed_homes, math.inf):
        return []
    if not all(_recorded(home, own_only=True) for home in allowed_homes):
        return None
    downloaded = _cached_default_entries(math.inf)
    known = {entry.name for entry in downloaded or ()}
    entries = [*(downloaded or ()), *(e for e in _filter_defaults(load_catalog()) if e.name not in known)]
    pending = _pending_names(allowed_homes, entries)
    if any(start_waits_for(entry) for entry in entries if entry.name in pending):
        return None
    return pending


def refresh_in_background() -> bool:
    """Start the detached all-homes pass (re-fetches the live catalog, installs any default it newly names,
    re-marks the revision settled) without unsettling it first, so a start meanwhile still answers from the
    stale copy rather than waiting on this pass's lock. Skipped while a pass runs or after a recent failure
    (the backoff). Never waits."""
    from hermes_cli.memory_provider_migration import _failed_recently
    from pm.environments import dependency_home_root
    root = Path(dependency_home_root())
    if _failed_recently(root, _BACKOFF):
        return False
    return _spawn_unwaited_pass(root)


def _spawn_unwaited_pass(root: Path) -> bool:
    """Start the detached all-homes pass unless one already runs. Never waits."""
    if _pass_in_flight(root):
        return False
    reap = getattr(importlib.import_module("hermes_cli._subprocess_compat"), "reap_in_background", None)
    proc = _popen_detached(_child_argv())
    if reap is not None:
        reap(proc)
    return True


# ── detached child & boot-bootstrap step ─────────────────────────────────────

def _child_argv(args: tuple[str, ...] = ()) -> list[str]:
    """The installer child's command: this installation's runtime running this module."""
    from hermes_cli._launchers import runtime_command
    from pm.paths import install_root
    return runtime_command(install_root(), args, module="hermes_cli.default_plugins")


def _popen_detached(argv: list[str]) -> subprocess.Popen:
    """Start *argv* in its own session (Windows: own process group, out of the parent's job), with no
    stdio shared with this process, so neither killing this process nor its parent (Desktop kills only
    its direct child) stops it, and no pipe of the caller is held open past this process."""
    from hermes_cli._subprocess_compat import popen_detached
    # detached-spawn: ok — git and dependency installs must neither delay a boot or a create nor die with it; one installer at a time (OS lock)
    return popen_detached(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                          close_fds=True)


def spawn_install(home: Optional[Path] = None) -> bool:
    """Start the detached child that installs the defaults for every home, unless the last attempt failed
    recently or an install pass is running now (it reports for this revision; a boot only asks that one
    runs). *home* (a profile just created; it must allow fetching) is a rescan request: a running pass
    scans again when it finishes cleanly. Never waits."""
    from hermes_cli.memory_provider_migration import _failed_recently
    from pm.environments import dependency_home_root
    # v0.23.6 processes cache hermes_cli._subprocess_compat at boot before reap_in_background existed.
    reap = getattr(importlib.import_module("hermes_cli._subprocess_compat"), "reap_in_background", None)
    root = Path(dependency_home_root())
    if home is not None and fetch_policy(home) == "denied":
        return False
    in_flight = _pass_in_flight(root)
    if not in_flight:
        # Unsettled until a pass installs it, so every boot re-checks. A running pass re-marks (or
        # unsettles) the revision itself when it finishes; unlinking under it (a stale-cache refresh,
        # :func:`refresh_in_background`) only made every start meanwhile wait on its lock.
        _state(root, "settled").unlink(missing_ok=True)
    if _failed_recently(root, _BACKOFF):
        return False
    if home is not None:
        rerun = _state(root, "rerun")
        rerun.parent.mkdir(parents=True, exist_ok=True)
        rerun.touch()
    if in_flight:
        return False
    proc = _popen_detached(_child_argv())
    if reap is not None:
        reap(proc)
    return True


def install_and_record(*, say: Callable[[str], None] = print, wait: float = 900.0,
                       on_start_ready: Optional[Callable[[dict, list[str]], None]] = None) -> dict:
    """The one coordinator (update tail, foreground ensure, and detached child): installs defaults across
    every home again until no rescan was requested meanwhile (a profile created during the pass), then
    records the outcome: a failure begins the backoff, a clean pass marks this revision + default set
    settled. Both are written before the installer lock is released, so no boot in between starts another
    attempt; a failed pass is never repeated here (the backoff decides when the next one runs).
    *on_start_ready*: see :func:`_install_defaults_for_homes` (first pass only)."""
    from contextlib import nullcontext
    from hermes_cli.memory_provider_migration import _note_success
    from pm.environments import dependency_home_root
    from pm.plugins_state import dependency_homes
    root = Path(dependency_home_root())
    rerun = _state(root, "rerun")
    used_entries: list = []
    allowed_homes: list = []
    installed: list[str] = []
    with installer_lock(wait):
        while True:
            started = time.time()
            outcome = _install_defaults_for_homes(
                list(dependency_homes()),
                say=say,
                lock=nullcontext,
                on_start_ready=on_start_ready,
                _entries_out=used_entries,
                _allowed_out=allowed_homes,
            )
            on_start_ready = None
            # A rescan pass (requested while this one ran) usually finds nothing left: keep what the earlier
            # passes installed, so the reported outcome is this run's, not only its last pass's.
            installed += [name for name in outcome.get("installed", []) if name not in installed]
            # An enable that only lost to other selection writers is owed without a backoff: the next start retries.
            failed = set(outcome["owed"]) - set(outcome.get("raced", ()))
            if failed or not (rerun.exists() and rerun.stat().st_mtime >= started):
                break
        outcome = {**outcome, "installed": installed}
        if outcome["owed"]:
            if failed:
                _note_failed_pass(root, failed, used_entries)
            else:  # only lost write races are left: an older record must not make a start skip them
                _state(root, "failed").unlink(missing_ok=True)
            # A later pass (a profile created after this revision settled) can fail too: owed again.
            _state(root, "settled").unlink(missing_ok=True)
            return outcome
        _note_success(root, _BACKOFF)
        if allowed_homes:
            _write_settled(
                _state(root, "settled"),
                _identity(),
                _defaults_hash(used_entries),
                default_names=[e.name for e in used_entries],
                live_cache_sig=_live_cache_signature(),
            )
        return outcome


def _home_policies() -> Optional[dict[Path, str]]:
    """Every home's :func:`fetch_policy`, or None when any of them uses a remote config backend."""
    from pm.plugins_state import dependency_homes
    if _is_remote_config_backend():
        return None
    homes = list(dependency_homes())
    return None if any(_is_remote_config_backend(home) for home in homes) else {home: fetch_policy(home) for home in homes}


def recheck_settled() -> bool:
    """Whether :func:`step_install_default_plugins` would find nothing to install, by the settled marker alone:
    no catalog is parsed and nothing is written. False when that cannot tell (a missing or expired catalog
    copy, a remote config backend, an unreadable config): the step decides."""
    from pm.environments import dependency_home_root
    policies = _home_policies()
    if not policies or "unreadable" in policies.values():
        return False
    allowed_homes = [home for home, policy in policies.items() if policy == "allowed"]
    return not allowed_homes or _fast_settled_hit(Path(dependency_home_root()), allowed_homes)


def step_install_default_plugins() -> dict:
    """Boot-bootstrap step, never blocking startup on the network: owed until a pass reports every default
    settled for this revision AND recorded in every allowed home for the cached catalog's default set;
    when local files cannot prove settled (e.g. cache missing/expired), spawns the detached child."""
    from pm.environments import dependency_home_root
    try:
        policies = _home_policies()
        if policies is None:
            return {"ok": True, "skipped": "remote-config-backend"}
        if policies and all(policy == "denied" for policy in policies.values()):
            return {"ok": True, "skipped": "lazy-installs-disabled"}
        root = Path(dependency_home_root())
        allowed_homes = [home for home, policy in policies.items() if policy == "allowed"]
        if all(policy != "unreadable" for policy in policies.values()):
            if _fast_settled_hit(root, allowed_homes):
                return {"ok": True}
            saved_id, saved_hash = _read_settled(_state(root, "settled"))
            if saved_hash is not None and saved_id == _identity():
                live_sig = _live_cache_signature()
                cached_entries = _cached_default_entries()
                if (
                    cached_entries is not None
                    and saved_hash == _defaults_hash(cached_entries)
                    and _all_recorded(allowed_homes, cached_entries)
                ):
                    _note_home_settled(root, cached_entries, live_sig)
                    return {"ok": True}
        return {"ok": True, "spawned": spawn_install(), "owed": True}
    except (OSError, ValueError) as exc:  # unreadable profiles dir, failed spawn: still owed, retried next boot
        return {"ok": False, "error": str(exc), "owed": True}


__all__ = [
    "DEFAULT_ENSURE_TIMEOUT", "ENSURE_EXIT_OK", "ENSURE_EXIT_OWED", "ENSURE_EXIT_SKIPPED",
    "ENSURE_EXIT_TIMEOUT", "PROFILE_CREATE_ENSURE_TIMEOUT", "default_entries", "ensure_defaults",
    "fetch_allowed", "fetch_policy", "install_and_record", "install_defaults",
    "install_defaults_all_homes", "installer_lock", "installing_in_background", "main", "refresh_in_background",
    "spawn_install", "start_waits_for",
    "step_install_default_plugins", "wait_out_other_pass",
]


if __name__ == "__main__":
    sys.exit(main())
