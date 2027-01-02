"""Unattended plugin updates shared by every surface: the ``plugins.auto_apply`` switch (default on), the
one-click "update all" (Desktop, dashboard, ``/plugins update``), the one-updater-per-plugin lock,
and the notice ``hermes update`` prints when it moved catalog pins.

Sibling of :mod:`hermes_cli.plugins_cmd` (the facade is imported late, never at module level).
"""

from __future__ import annotations

import logging
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import copy_context
from functools import cache
from pathlib import Path
from typing import Any, Callable, Iterator

from hermes_cli.plugin_catalog import PluginCatalogEntry, refresh_catalog_once

logger = logging.getLogger(__name__)

# A second updater of the same plugin is refused rather than queued: the first one's result already
# answers the second's question, and a queued pull would run against a tree the first just replaced.
_LOCK_WAIT_SECONDS = 1.0
_UPDATES_AT_ONCE = 4
_lock_holders: dict[str, threading.local] = {}
_lock_holders_guard = threading.Lock()


def _pc():
    from hermes_cli import plugins_cmd
    return plugins_cmd


def _holder(key: str) -> threading.local:
    with _lock_holders_guard:
        return _lock_holders.setdefault(key, threading.local())


@contextmanager
def plugin_update_lock(target: Path) -> Iterator[None]:
    """Hold the one-updater lock for the plugin at *target*, across threads and processes (the
    gateway's auto-apply tick, a terminal ``hermes plugins update``, Desktop and the dashboard).
    A busy lock raises ``PluginOperationError`` after a short wait, so every caller reports it like
    any other refusal (nothing changed); reentrant per thread."""
    from hermes_cli.auth import _file_lock
    from hermes_constants import get_hermes_home

    lock = get_hermes_home() / "cache" / "plugin-update-locks" / f"{target.name}.lock"
    stack = ExitStack()
    try:
        stack.enter_context(_file_lock(lock, _holder(str(lock)), _LOCK_WAIT_SECONDS, "plugin update busy"))
    except TimeoutError as exc:
        raise _pc().PluginOperationError(
            f"Plugin '{target.name}' is already being updated by another Hermes process; "
            "nothing was changed. Try again when that update finishes.") from exc
    with stack:
        yield


# ── installs the user held ────────────────────────────────────────────────────────────────────

HELD_WITH_REF = "held with --ref (installed off the catalog pin); `hermes plugins update {name}` moves it"


class HeldWithRef(Exception):
    """An unattended update found the plugin held with ``--ref`` once it owned the plugin's update lock
    (the hold was recorded after the check that offered the update). Nothing was changed."""


def held_with_ref(record: Any) -> bool:
    """A catalog install the user put on a commit of their choosing (``install <name> --ref <sha>``:
    ``pinned`` with an empty ``catalog.pin``). Only an explicit ``hermes plugins update <name>`` moves
    it: unattended paths would otherwise silently undo a deliberate rollback. A pinned clone of a catalog
    entry's own repo + subdirectory that predates installs recording the link (``install <repo>#<subdir>
    --ref <sha>``) is judged by the block adoption will give it: held unless it is at the reviewed sha."""
    if not isinstance(record, dict) or record.get("pinned") is not True:
        return False
    block = record.get("catalog")
    if isinstance(block, dict):
        return not block.get("pin")
    from hermes_cli.plugins_cmd_catalog import same_source_link
    link = None if record.get("catalog_name") else same_source_link(None, record)
    return link is not None and not link["pin"]


def local_git_work(target: Path, installed_sha: str) -> str:
    """What the user did with git in the catalog install at *target*, or "" for an untouched one. A re-pin
    replaces the whole tree, ``.git`` included, so a branch, commit or stash made there goes with it."""
    if not (target / ".git").exists():  # a subdirectory install carries no repository
        return ""
    pc = _pc()
    git = pc._resolve_git_executable()
    try:
        if not git:
            raise pc.PluginOperationError("git is not installed or not in PATH.")
        head = pc._git_head_revision(target, git)
        if head != installed_sha.lower():
            return f"its git checkout was moved to commit {head[:8]}"
        # The pin itself is excluded by name: a shallow clone fetches it apart from origin's branches.
        # The glob (not ``refs/stash``) matches nothing, instead of failing, when there is no stash.
        # The reflog holds a commit made on the detached pin that no branch kept once the pin was checked out again.
        local = pc._git_or_raise(git, target, "rev-list", "--max-count=1", "--branches", "--reflog",
                                 "--glob=refs/stas[h]", "--not", head, "--remotes=origin", "--",
                                 failure_prefix="", timeout=30)
    except (pc.PluginOperationError, OSError, subprocess.TimeoutExpired):
        logger.debug("cannot read the git checkout of plugin %s", target.name, exc_info=True)
        return "its git checkout could not be read, so it may hold local commits"
    return "its git checkout has local commits or a stash" if local.stdout.strip() else ""


def older_version(installed: Any, offered: Any) -> str:
    """"" unless both version labels compare and *offered* is the older one."""
    from hermes_cli.plugins_updates import _version_is_newer
    if not (isinstance(installed, str) and isinstance(offered, str) and _version_is_newer(installed, offered)):
        return ""
    return f"version {offered} is older than the installed {installed}"


def kept_reason(target: Path, record: dict, offered_version: str) -> str:
    """Why only naming the catalog install at *target* may move it to *offered_version*, or ""."""
    block = record.get("catalog")
    sha = str((block.get("sha") if isinstance(block, dict) else "") or record.get("revision") or "")
    return local_git_work(target, sha) or older_version(_pc()._read_manifest(target).get("version"), offered_version)


def batch_gate(name: str, target: Path):
    """What every update that does not name the plugin respects (the tick, Update all), checked under the
    plugin's update lock: raise :class:`HeldWithRef` when the CURRENT install record is held (an
    ``install --ref`` that finished during the check) or ``InstalledCopyKept`` over the user's own git
    work, else return the ``gate(manifest, tree)`` that refuses an older candidate before publication."""
    from hermes_cli.plugins_cmd_catalog import catalog_install_record
    pc = _pc()
    if held_with_ref(pc._read_install_metadata().get(target.name)):
        raise HeldWithRef(HELD_WITH_REF.format(name=name))
    sidecar = catalog_install_record(target, linked=True)  # a tracked Git install pulls and keeps its .git
    work = local_git_work(target, str(sidecar.get("sha") or "")) if sidecar else ""
    if work:
        raise pc.InstalledCopyKept(work)
    installed = pc._read_manifest(target).get("version")

    def gate(manifest: dict, _tree: Path) -> None:
        older = older_version(installed, manifest.get("version"))
        if older:
            raise pc.InstalledCopyKept(older)
    return gate


def unattended_gate(name: str, target: Path):
    """:func:`batch_gate` with nobody to ask: for a Git update the gate also raises
    ``RepinConsentRequired`` when the candidate adds tools, hooks, capabilities or other surface the
    installed plugin lacks (a catalog re-pin does that review itself)."""
    from hermes_cli.plugins_cmd_catalog import (
        RepinConsentRequired, catalog_install_record, plugin_surface, surface_delta)
    keep = batch_gate(name, target)
    if catalog_install_record(target, linked=True):
        return keep
    installed = plugin_surface(_pc()._read_manifest(target), target)

    def gate(manifest: dict, tree: Path) -> None:
        keep(manifest, tree)
        delta = surface_delta(installed, plugin_surface(manifest, tree))
        if delta:
            raise RepinConsentRequired(name, "", delta)
    return gate


def apply_unattended(name: str) -> bool:
    """The gateway auto-apply tick's update of one plugin: ``update_one`` with no terminal; True when it
    moved. Refusals raise (``RepinConsentRequired`` for a widened pin, ``PluginOperationError``) so the
    tick can tell a pending review from a failure; ``cmd_update`` would turn both into an exit.
    :class:`HeldWithRef` when the install was held after the check."""
    from hermes_cli.plugins_cmd_update import update_one
    pc = _pc()
    target = pc._user_installed_plugin_dir(name)
    if target is None:
        raise pc.PluginOperationError(f"Plugin '{name}' is no longer installed.")
    if not update_one(name, target, pc._console(), interactive=False, unattended=True):
        return False
    # The tick runs in the gateway: reload the plugin here, or the gateway keeps serving the old
    # version and a lazily imported file of the new one mixes in (#153300). Unless the checkout moved
    # under this gateway while the update ran (`hermes update --no-gateway-restart`): new plugin code
    # must not load into the pre-update process; the restart that update owes loads it (#168534).
    from gateway.code_skew import detect_code_skew
    if detect_code_skew() is not None:
        return True
    from hermes_cli.plugins_activation import load_and_go_live
    load_and_go_live(target.name)
    return True


# ── the auto-update switch ────────────────────────────────────────────────────────────────────

def auto_update_state() -> dict[str, Any]:
    """``{"auto_apply", "check_hours"}`` for the active profile."""
    from hermes_cli.plugins_cadence import auto_apply_enabled, check_interval_hours
    return {"auto_apply": auto_apply_enabled(), "check_hours": check_interval_hours()}


def set_auto_update(enabled: bool) -> dict[str, Any]:
    """Write ``plugins.auto_apply`` for the active profile and return the new state. Turning it on also
    clears the check marker, so the gateway's next housekeeping tick checks and applies instead of
    waiting out the rest of the interval."""
    from hermes_cli.config import get_config_path, is_managed
    from hermes_cli.config_backend import write_config_key
    from hermes_constants import get_hermes_home

    if is_managed():
        raise _pc().PluginOperationError(
            "This Hermes install's configuration is managed by a package manager; set plugins.auto_apply there.")
    write_config_key(get_config_path(), "plugins.auto_apply", bool(enabled))
    if enabled:
        _clear_check_marker(get_hermes_home())
    return auto_update_state()


def _clear_check_marker(home: Path) -> None:
    from hermes_cli.plugins_cadence import _MARKERS_DIR
    (home / _MARKERS_DIR / "last-run").unlink(missing_ok=True)


# ── update all, unattended ────────────────────────────────────────────────────────────────────

def _apply_one(name: str) -> dict[str, str]:
    """One plan row through the dashboard's non-interactive update. A widened plugin (catalog pin or
    Git update) or a caution scan of a git update is NOT accepted on the user's behalf: the row comes
    back ``needs_review`` (a catalog re-pin accepts caution: a reviewer read that pin at admission).
    An install held with ``--ref`` after the check comes back ``held``."""
    from hermes_cli.plugins_cmd_update import dashboard_update_user_plugin
    try:
        res = dashboard_update_user_plugin(name, unattended=True)
    except Exception as exc:  # per-plugin batch boundary: one crash must not stop the rest
        logger.warning("update of plugin %s failed", name, exc_info=True)
        return {"name": name, "status": "failed", "detail": f"{type(exc).__name__}: {exc}"}
    if res.get("held"):
        return {"name": name, "status": "held", "detail": str(res.get("error") or "")}
    if res.get("consent_required") or res.get("scan_blocked") or res.get("kept"):
        return {"name": name, "status": "needs_review", "detail": str(res.get("error") or "")}
    if not res.get("ok"):
        return {"name": name, "status": "failed", "detail": str(res.get("error") or "")}
    return {"name": str(res.get("name") or name), "status": "current" if res.get("unchanged") else "updated",
            "detail": ""}


def _apply_together(names: list[str]) -> list[dict[str, str]]:
    """:func:`_apply_one` for each name, several at a time, answers in the order asked. Downloading and
    checking take most of an update; PM's install lock still publishes one plugin at a time."""
    if len(names) < 2:
        return [_apply_one(name) for name in names]
    with ThreadPoolExecutor(max_workers=_UPDATES_AT_ONCE, thread_name_prefix="plugin-update") as pool:
        # Each task keeps the request's profile and the batch's one catalog snapshot.
        return list(pool.map(lambda name, context: context.run(_apply_one, name),
                             names, [copy_context() for _ in names]))


@refresh_catalog_once()
def update_all_unattended() -> dict[str, Any]:
    """Check every installed plugin, then update each one ``hermes plugins update`` would move (same
    plan: catalog re-pins and tracked Git pulls; pinned, held and pip rows are skipped with why).

    Returns ``{"results": [{name, status, detail}], "skipped": [{name, reason}], "current": n}``;
    status is ``updated`` / ``current`` / ``failed`` / ``needs_review`` (nothing changed; the
    plugin's own Update action walks the consent or scan review)."""
    from hermes_cli.plugins_cadence import clear_update_notices, record_check_results, snapshot_installs
    from hermes_cli.plugins_cmd_update_all import plan_update_all
    from hermes_cli.plugins_updates import run_checks

    plugins_dir = _pc()._plugins_dir()
    checked = snapshot_installs(plugins_dir)
    results = run_checks(plugins_dir)
    record_check_results(results, checked)
    plan = plan_update_all(results, checked)
    for name in plan.current_names:  # already at its target: a pending review asked for an update that ran
        clear_update_notices(name)
    applied = _apply_together([row.name for row in plan.movable])
    return {"results": [r for r in applied if r["status"] != "held"],
            "skipped": [{"name": row.name, "reason": reason} for row, reason in plan.skipped]
                       + [{"name": r["name"], "reason": r["detail"]} for r in applied if r["status"] == "held"],
            "current": plan.current}


_STATUS_MARKS = {"updated": "✓ updated", "current": "= already current", "failed": "✗ failed",
                 "needs_review": "! needs review"}


def summary_lines(outcome: dict[str, Any]) -> list[str]:
    """Plain-text lines for an :func:`update_all_unattended` result (``/plugins update``)."""
    lines = [f"  {_STATUS_MARKS[r['status']]}  {r['name']}" + (f"  ({r['detail']})" if r["detail"] else "")
             for r in outcome["results"]]
    lines += [f"  - skipped {s['name']}: {s['reason']}" for s in outcome["skipped"]]
    if not outcome["results"]:
        lines.append("  No plugin updates to apply.")
    if any(r["status"] == "needs_review" for r in outcome["results"]):
        lines.append("  Review those with `hermes plugins update <name>` in a terminal.")
    if any(r["status"] == "updated" for r in outcome["results"]):
        lines.append("  Updated plugins were reloaded: MCP servers and skills are live now, Python tools load in new sessions.")
    return lines


def plugins_slash_action(parts: list[str]) -> list[str]:
    """``/plugins update`` (update every plugin with an update, unattended) and ``/plugins auto-update
    [on|off]`` for the classic CLI, and ``auto-update`` for the TUI's slash worker. The TUI sends
    ``/plugins update`` to ``plugins.manage update_all`` instead: the batch outlives the worker's 45 s."""
    if parts[0] == "update":
        if len(parts) > 1:  # not `hermes plugins update <name>`: this form updates every plugin
            return ["Usage: /plugins update (updates every plugin that has an update; "
                    "update one with `hermes plugins update <name>` in a terminal)"]
        return ["Plugin updates:", *summary_lines(update_all_unattended())]
    arg = parts[1].lower() if len(parts) > 1 else ""
    if arg not in ("", "on", "off"):
        return ["Usage: /plugins auto-update [on|off]"]
    try:
        state = auto_update_state() if not arg else set_auto_update(arg == "on")
    except _pc().PluginOperationError as exc:
        return [f"  {exc}"]
    word = "on" if state["auto_apply"] else "off"
    return [f"Plugin auto-update: {word} (gateway check every {state['check_hours']:g}h; "
            "updates load in new sessions)"]


# ── after `hermes update` ─────────────────────────────────────────────────────────────────────

def catalog_pins_behind(home: Path, newest: Callable[[], dict[str, PluginCatalogEntry]]) -> list[str]:
    """Catalog installs under *home* that the next plugin check would move. An install off the shipped
    pin may come from the newer live catalog, so *newest* (entries by name, live or shipped) decides;
    it is only called for such an install. An install held with ``--ref``, or kept for
    :func:`kept_reason`, is not behind: only naming it moves it."""
    from hermes_cli.plugin_catalog import get_catalog_entry
    from hermes_cli.plugins_cmd_catalog import at_catalog_pin, stale_catalog_pin
    from hermes_cli.plugins_provenance import read_sidecar_rows

    behind = []
    for name, row in read_sidecar_rows(home / "plugins").items():
        block = row.get("catalog") if isinstance(row, dict) else None
        if not isinstance(block, dict) or not block.get("name") or held_with_ref(row):
            continue
        entry = get_catalog_entry(str(block["name"]))
        if entry is None or at_catalog_pin(block, entry.sha):
            continue
        entry = newest().get(entry.name)
        if entry is not None and not at_catalog_pin(block, entry.sha) \
                and not stale_catalog_pin(home / "plugins" / str(name), entry) \
                and not kept_reason(home / "plugins" / str(name), row, entry.version):
            behind.append(str(name))
    return sorted(behind)


def report_catalog_updates_after_hermes_update(home: Path, sibling_homes: list[tuple[str, Path]]) -> None:
    """An update can move catalog pins; installed plugins stay on their old pin until updated. Name
    them per profile, and clear that profile's check marker so its gateway re-checks on the next tick
    (which applies them unless that profile turned ``plugins.auto_apply`` off)."""
    from hermes_cli.plugin_catalog import load_catalog_live

    newest = cache(lambda: {entry.name: entry for entry in load_catalog_live()})  # one read for all profiles
    for label, profile_home in [("this profile", home), *sibling_homes]:
        behind = catalog_pins_behind(profile_home, newest)
        if not behind:
            continue
        _clear_check_marker(profile_home)
        print(f"  → {len(behind)} plugin update(s) from the new catalog in {label}: {', '.join(behind)}")
        print("    the gateway applies them on its next plugin check unless auto-update is off; "
              "now: hermes plugins update")
