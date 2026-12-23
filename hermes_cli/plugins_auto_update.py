"""Unattended plugin updates shared by every surface: the ``plugins.auto_apply`` switch (default on) and
its per-source rules (``plugins.auto_apply_sources``), the one-click "update all" (Desktop, dashboard,
``/plugins update``), the one-updater-per-plugin lock, and the notice ``hermes update`` prints when it
moved catalog pins.

Sibling of :mod:`hermes_cli.plugins_cmd` (the facade is imported late, never at module level).
"""

from __future__ import annotations

import fnmatch
import logging
import threading
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import urlsplit

from hermes_cli.plugin_catalog import refresh_catalog_once

logger = logging.getLogger(__name__)

# A second updater of the same plugin is refused rather than queued: the first one's result already
# answers the second's question, and a queued pull would run against a tree the first just replaced.
_LOCK_WAIT_SECONDS = 1.0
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


# ── auto-apply by source ──────────────────────────────────────────────────────────────────────

class ManualBySource(HeldWithRef):
    """An unattended update of a plugin whose source a ``plugins.auto_apply_sources`` rule (or, for the
    scheduled check, ``plugins.auto_apply``) keeps manual. Nothing was changed."""


@dataclass(frozen=True)
class SourcePolicy:
    """Whether unattended updates may move one install, and the setting that decided it: the first
    ``plugins.auto_apply_sources`` rule matching its source, else the profile-wide ``plugins.auto_apply``."""
    auto_apply: bool
    rule: str
    by_source: bool


def install_source(record: Any) -> str:
    """The source a rule matches: ``catalog:<name>`` for a catalog install, else the recorded install
    source as ``host/path`` (scheme, user, port and a ``.git`` suffix dropped, host lower-cased)."""
    if not isinstance(record, dict):
        return ""
    block = record.get("catalog")
    if isinstance(block, dict) and block.get("name"):
        return f"catalog:{block['name']}"
    raw = str(record.get("source") or "").strip()
    if "://" in raw:
        parts = urlsplit(raw)
        raw = f"{(parts.hostname or '').lower()}{parts.path}"
    elif "@" in raw.split("/", 1)[0] and ":" in raw:  # scp-like git@host:org/repo
        host, _, path = raw.split("@", 1)[1].partition(":")
        raw = f"{host.lower()}/{path}"
    return raw.rstrip("/").removesuffix(".git")


def source_policy(record: Any, config_get: Callable | None = None) -> SourcePolicy:
    """The unattended-update policy for one install record. A config that cannot be read applies
    nothing: the opt-out may be in it."""
    from hermes_cli.plugins_cadence import _read_config_value, auto_apply_enabled
    from utils import is_truthy_value
    try:
        rules = (config_get or _read_config_value)("plugins", "auto_apply_sources")
    except (Exception, SystemExit):  # SystemExit: ConfigBackendUnavailable
        logger.debug("plugins.auto_apply_sources unreadable; not applying", exc_info=True)
        return SourcePolicy(False, "plugins.auto_apply_sources (unreadable)", True)
    source = install_source(record)
    for index, rule in enumerate(rules if isinstance(rules, list) else []):
        pattern = rule.get("match") if isinstance(rule, dict) else None
        if isinstance(pattern, str) and source and fnmatch.fnmatchcase(source, pattern):
            return SourcePolicy(is_truthy_value(rule.get("auto_apply"), default=False),
                                f"plugins.auto_apply_sources[{index}] ({pattern})", True)
    return SourcePolicy(auto_apply_enabled(config_get), "plugins.auto_apply", False)


def manual_by_source(name: str, record: Any, policy: SourcePolicy) -> str:
    return (f"{policy.rule} keeps {install_source(record) or name} manual; "
            f"`hermes plugins update {name}` applies it")


def unattended_gate(name: str, target: Path, *, scheduled: bool = False):
    """The unattended-update policy, checked under the plugin's update lock: raise :class:`HeldWithRef`
    when the CURRENT install record is held (an ``install --ref`` that finished during the check), and
    :class:`ManualBySource` when its source policy keeps it manual (a matching ``auto_apply_sources``
    rule; for the *scheduled* check, ``plugins.auto_apply`` too), else return the
    ``surface_gate(manifest, tree)`` a Git update runs on its candidate before publication.
    The gate raises ``RepinConsentRequired`` when the candidate adds tools, hooks, capabilities or
    other surface the installed plugin lacks, the same review a widened catalog pin gets."""
    from hermes_cli.plugins_cmd_catalog import RepinConsentRequired, plugin_surface, surface_delta
    pc = _pc()
    record = pc._read_install_metadata().get(target.name)
    if held_with_ref(record):
        raise HeldWithRef(HELD_WITH_REF.format(name=name))
    policy = source_policy(record)
    if not policy.auto_apply and (scheduled or policy.by_source):
        raise ManualBySource(manual_by_source(name, record, policy))
    installed = plugin_surface(pc._read_manifest(target), target)

    def gate(manifest: dict, tree: Path) -> None:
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
    if res.get("consent_required") or res.get("scan_blocked"):
        return {"name": name, "status": "needs_review", "detail": str(res.get("error") or "")}
    if not res.get("ok"):
        return {"name": name, "status": "failed", "detail": str(res.get("error") or "")}
    return {"name": str(res.get("name") or name), "status": "current" if res.get("unchanged") else "updated",
            "detail": ""}


@refresh_catalog_once()
def update_all_unattended() -> dict[str, Any]:
    """Check every installed plugin, then update each one ``hermes plugins update`` would move (same
    plan: catalog re-pins and tracked Git pulls; pinned, held and pip rows are skipped with why).

    Returns ``{"results": [{name, status, detail}], "skipped": [{name, reason}], "current": n}``;
    status is ``updated`` / ``current`` / ``failed`` / ``needs_review`` (nothing changed; the
    plugin's own Update action walks the consent or scan review)."""
    from hermes_cli.plugins_cadence import record_check_results, snapshot_installs
    from hermes_cli.plugins_cmd_update_all import plan_update_all
    from hermes_cli.plugins_updates import run_checks

    plugins_dir = _pc()._plugins_dir()
    checked = snapshot_installs(plugins_dir)
    results = run_checks(plugins_dir)
    record_check_results(results, checked)
    plan = plan_update_all(results, checked)
    applied = [_apply_one(row.name) for row in plan.movable]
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

def catalog_pins_behind(home: Path) -> list[str]:
    """Catalog installs under *home* whose installed pin is not the in-tree catalog's pin. Offline:
    reads the install records and the catalog shipped with this checkout. An install held with
    ``--ref`` is not behind: the user chose that commit."""
    from hermes_cli.plugin_catalog import get_catalog_entry
    from hermes_cli.plugins_cmd_catalog import at_catalog_pin
    from hermes_cli.plugins_provenance import read_sidecar_rows

    behind = []
    for name, row in read_sidecar_rows(home / "plugins").items():
        block = row.get("catalog") if isinstance(row, dict) else None
        if not isinstance(block, dict) or not block.get("name") or held_with_ref(row):
            continue
        entry = get_catalog_entry(str(block["name"]))
        if entry is not None and not at_catalog_pin(block, entry.sha):
            behind.append(str(name))
    return sorted(behind)


def report_catalog_updates_after_hermes_update(home: Path, sibling_homes: list[tuple[str, Path]]) -> None:
    """An update can move catalog pins; installed plugins stay on their old pin until updated. Name
    them per profile, and clear that profile's check marker so its gateway re-checks on the next tick
    (which applies them unless that profile turned ``plugins.auto_apply`` off)."""
    for label, profile_home in [("this profile", home), *sibling_homes]:
        behind = catalog_pins_behind(profile_home)
        if not behind:
            continue
        _clear_check_marker(profile_home)
        print(f"  → {len(behind)} plugin update(s) from the new catalog in {label}: {', '.join(behind)}")
        print("    the gateway applies them on its next plugin check unless auto-update is off; "
              "now: hermes plugins update")
