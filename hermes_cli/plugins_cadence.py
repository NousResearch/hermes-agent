"""The plugin update-check cadence: read-only, receipt-surfaced.

Runs at gateway start + the periodic tick when
``plugins.auto_update_check_hours`` (default 24, 0 disables) says it's
due, writes a plugin-check receipt (pm.receipt, kind 'plugin-check'),
and logs ONE actionable line when updates exist. ``plugins.auto_apply``
(default on; ``hermes plugins auto-update off`` opts out) then applies
catalog and tracked git updates through cmd_update's scan/consent
pipeline; anything that needs a decision is skipped and surfaced, and
the user is told once what was updated or needs review.

Pure, injectable clock/check/update seams for hermetic tests.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Optional

from utils import is_truthy_value

_MARKERS_DIR = "plugin-update-checks"
_DEFAULT_INTERVAL_HOURS = 24

#: A flaky git fetch (GnuTLS / connect timeout) must not cost a whole interval: retry the
#: unattended apply in-tick, and if every attempt still fails, backdate the marker so the
#: next check is due in _FAILED_RETRY_HOURS instead of the full interval.
_AUTO_APPLY_ATTEMPTS = 3
_AUTO_APPLY_BACKOFF_SECONDS = 15.0
_FAILED_RETRY_HOURS = 1.0


def _marker_path() -> Path:
    """The last-run marker, resolved per call (tests monkeypatch
    get_hermes_home). Derivation only — NO mkdir: a due-check or any
    read path must not create user state."""
    from hermes_constants import get_hermes_home

    return get_hermes_home() / _MARKERS_DIR / "last-run"


def _results_path() -> Path:
    """The last check's per-plugin results, next to the marker (derivation only)."""
    return _marker_path().parent / "results.json"


def snapshot_installs(plugins_dir: Path) -> dict:
    """The install records an update check is about to compare against. Take it BEFORE the check runs:
    a record read afterwards may already include an update that finished during the check."""
    from hermes_cli.plugins_provenance import read_sidecar_rows

    return read_sidecar_rows(plugins_dir)


def record_check_results(results: list, checked_installs: dict) -> None:
    """Persist a completed check so surfaces that list plugins (the Desktop Plugins tab) can show an
    update without a network call per listing. Each row carries the install record it was checked
    against (*checked_installs*, from :func:`snapshot_installs` before the check), so a later reader
    can tell whether the result still applies. Never raises."""
    import json

    from utils import atomic_write_text

    try:
        rows = []
        for r in results:
            row = r.to_json() if hasattr(r, "to_json") else dict(r)
            rows.append({**row, "checked_install": _install_fingerprint(checked_installs.get(row.get("name")))})
        atomic_write_text(_markers_dir() / "results.json", json.dumps(rows, indent=2) + "\n")
    except (OSError, TypeError, ValueError):
        pass


def _install_fingerprint(record) -> dict | None:
    """The parts of an install record an update check depends on."""
    if not isinstance(record, dict):
        return None
    return {"source": record.get("source"), "revision": record.get("revision"), "pinned": record.get("pinned") is True}


def cached_git_updates(install_metadata: dict) -> dict[str, str]:
    """``{plugin name: what the update moves to}`` (a commit or a feed version) for git installs the last
    check found behind. A result is dropped once the install it was checked against changed (updated,
    reinstalled from another source, or pinned with ``--ref``), so Desktop never offers an update that
    already landed or one ``update`` would refuse."""
    import json

    try:
        rows = json.loads(_results_path().read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    out: dict[str, str] = {}
    for row in rows if isinstance(rows, list) else ():
        if not isinstance(row, dict) or row.get("class") != "git" or row.get("update_available") is not True:
            continue
        current = _install_fingerprint(install_metadata.get(row.get("name")))
        if current and not current["pinned"] and current == row.get("checked_install") and row.get("latest"):
            out[str(row["name"])] = str(row["latest"])
    return out


def _markers_dir() -> Path:
    """The markers dir, created on demand — WRITE paths only."""
    from hermes_constants import mkdir_under_hermes_home

    return mkdir_under_hermes_home(_marker_path().parent)


_NOTICE_HISTORY_LOCAL = threading.local()


@contextmanager
def _notice_history():
    """The home's told-once history (``auto-apply.json``) under its own cross-process lock: a withdrawal and a
    reporting pass both read-modify-write it, so neither can resurrect a row the other removed."""
    from hermes_cli.auth import _file_lock
    from utils import atomic_write_text

    path = _markers_dir() / "auto-apply.json"
    with _file_lock(path.with_suffix(".lock"), _NOTICE_HISTORY_LOCAL, 5.0, "Plugin notice history busy"):
        try:
            told = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            told = {}
        told = told if isinstance(told, dict) else {}
        yield told
        atomic_write_text(path, json.dumps(told, indent=2) + "\n")


def check_interval_hours(config_get: Callable | None = None) -> float:
    """plugins.auto_update_check_hours; 0 disables; default 24."""
    if config_get is None:
        config_get = _default_config_get
    try:
        value = config_get("plugins", "auto_update_check_hours")
    except Exception:
        return _DEFAULT_INTERVAL_HOURS
    if value is None:
        return _DEFAULT_INTERVAL_HOURS
    try:
        hours = float(value)
    except (TypeError, ValueError):
        return _DEFAULT_INTERVAL_HOURS
    return max(0.0, hours)


def auto_apply_enabled(config_get: Callable | None = None) -> bool:
    """``plugins.auto_apply``; unset means on. A config that cannot be read applies nothing: the
    user's opt-out may be in it."""
    try:
        value = (config_get or _read_config_value)("plugins", "auto_apply")
    except (Exception, SystemExit):  # SystemExit: ConfigBackendUnavailable
        logging.getLogger(__name__).debug("plugins.auto_apply unreadable; not applying", exc_info=True)
        return False
    return is_truthy_value(value, default=True)


def _read_config_value(section: str, key: str):
    from hermes_cli.config import cfg_get, load_config_readonly
    from hermes_cli.config_read_errors import FailedConfigRead

    config = load_config_readonly()
    if isinstance(config, FailedConfigRead):  # its defaults stand in for the file holding the user's choice
        raise RuntimeError("config.yaml could not be read")
    return cfg_get(config, section, key, default=None)


def _default_config_get(section: str, key: str):
    try:
        return _read_config_value(section, key)
    except Exception:
        return None


def check_due(now: Optional[float] = None, interval_hours: Optional[float] = None,
              config_get: Callable | None = None) -> bool:
    """The clock gate: last-run marker vs the interval."""
    if interval_hours is None:
        interval_hours = check_interval_hours(config_get)
    if interval_hours <= 0:
        return False
    now = time.time() if now is None else now
    marker = _marker_path()
    try:
        last = marker.stat().st_mtime
    except OSError:
        return True
    return (now - last) >= interval_hours * 3600


#: Minimal singleflight for one home: two gateway ticks overlapping in
#: this process (boot pass + periodic tick) must not double-fetch or
#: double-write receipts. A plain non-blocking lock — not a manager.
_tick_lock = threading.Lock()


def run_scheduled_check(
    *,
    run_checks_fn: Callable[..., list],
    plugins_dir: Path,
    apply_updates_fn: Optional[Callable[[str], Optional[bool]]] = None,
    log=None,
    config_get: Callable | None = None,
    now: Optional[float] = None,
) -> Optional[list]:
    """One cadence tick: gate → check → receipt → apply (``plugins.auto_apply``) → notice.

    Returns the check results, or None when not due / disabled / another
    tick is already in flight. NEVER raises — a cadence failure is
    logged, never fatal.
    """
    import logging

    if log is None:
        log = logging.getLogger(__name__)
    if not check_due(now=now, config_get=config_get):
        return None
    if not _tick_lock.acquire(blocking=False):
        log.debug("plugin update check already in flight — skipping tick")
        return None
    try:
        return _run_check_locked(
            run_checks_fn=run_checks_fn,
            plugins_dir=plugins_dir,
            apply_updates_fn=apply_updates_fn,
            log=log,
            config_get=config_get,
        )
    finally:
        _tick_lock.release()


def _auto_apply(updates: list, checked_installs: dict, apply_updates_fn: Callable[[str], Optional[bool]], log,
                plugins_dir: Optional[Path] = None) -> list[dict]:
    """Apply each update row the tick may move; one ``{name, status, detail, current, latest}`` per row.
    ``status`` is ``updated`` / ``current`` / ``held`` (left where the user or the running Hermes keeps it)
    / ``needs_review`` (a widened plugin, new dependencies or a caution scan: never decided on the
    user's behalf) / ``failed``. A pending review is one line naming the command that walks it, no
    traceback every tick; other refusals are one line too."""
    from hermes_cli.plugins_auto_update import HELD_WITH_REF, HeldWithRef, held_with_ref
    from hermes_cli.plugins_cmd import PluginOperationError
    from hermes_cli.plugins_cmd_catalog import RepinConsentRequired
    from hermes_cli.plugins_updates import held_for_newer_hermes

    outcomes = []
    for r in updates:
        if getattr(r, "klass", "") not in ("git", "catalog"):
            continue
        row = {"name": r.name, "detail": "", "current": str(r.current or ""), "latest": str(r.latest or "")}
        held = (HELD_WITH_REF.format(name=r.name) if held_with_ref(checked_installs.get(r.name))
                else held_for_newer_hermes(r))
        if held:
            log.info("plugin %s not auto-updated: %s", r.name, held)
            # a --ref hold is the user's own choice; a too-new requires_hermes is news they can act on
            outcomes.append({**row, "status": "held" if held_with_ref(checked_installs.get(r.name))
                             else "needs_hermes", "detail": held})
            continue
        retryable_exc = None
        for attempt in range(1, _AUTO_APPLY_ATTEMPTS + 1):
            try:
                changed = apply_updates_fn(r.name)
                if changed is False:
                    outcomes.append({**row, "status": "current"})
                else:  # name what landed: the remote may have moved past the checked revision
                    installed = (snapshot_installs(plugins_dir).get(r.name) or {}) if plugins_dir else {}
                    outcomes.append({**row, "status": "updated",
                                     "latest": str(installed.get("revision") or row["latest"])})
                break
            except HeldWithRef as exc:  # held with --ref while the check ran: deterministic, no retry
                log.info("plugin %s not auto-updated: %s", r.name, exc)
                outcomes.append({**row, "status": "held", "detail": str(exc)})
                break
            except RepinConsentRequired as exc:  # needs a terminal decision, no retry
                log.info("plugin %s has an update that needs your review: run `hermes plugins update %s`",
                         r.name, r.name)
                outcomes.append({**row, "status": "needs_review", "detail": str(exc)})
                break
            except PluginOperationError as exc:
                if _needs_review(exc):  # consent / scan verdict: a person resolves it, no retry
                    log.warning("auto-apply of %s not applied: %s", r.name, exc)
                    outcomes.append({**row, "status": "needs_review", "detail": str(exc)})
                    break
                retryable_exc = exc
            except (Exception, SystemExit) as exc:
                retryable_exc = exc
            if attempt < _AUTO_APPLY_ATTEMPTS:  # transient (flaky git fetch): back off and retry
                log.warning("auto-apply of %s attempt %d/%d failed (%s); retrying in %gs",
                            r.name, attempt, _AUTO_APPLY_ATTEMPTS, retryable_exc,
                            _AUTO_APPLY_BACKOFF_SECONDS)
                time.sleep(_AUTO_APPLY_BACKOFF_SECONDS)
        else:
            outcomes.append({**row, "status": "failed",
                             "detail": str(retryable_exc) if retryable_exc is not None
                                       else f"{type(retryable_exc).__name__}: {retryable_exc}",
                             "failed_revision": _installed_revision(plugins_dir, r.name)})
    return outcomes


def _installed_revision(plugins_dir: Optional[Path], name: str) -> str | None:
    """The revision recorded for *name* right now (None when there is no plugins dir to read): what a failed
    apply left behind, so its retry notice survives a publication that already moved the tree."""
    if not plugins_dir:
        return None
    record = snapshot_installs(plugins_dir).get(name)
    return str(record.get("revision") or "") if isinstance(record, dict) else ""


def _needs_review(exc: Exception) -> bool:
    """A refusal a person resolves by running the update in a terminal (new dependencies to consent to,
    a scan verdict to read), as opposed to a failure to retry."""
    return getattr(exc, "failure_class", "") in ("deps_declined", "scan_blocked")


def _short(rev: str) -> str:
    return rev[:8] if len(rev) >= 40 else rev


def _notice_lines(outcomes: list[dict], already_told: dict) -> list[tuple[Optional[dict], str]]:
    """What the user is told about one auto-apply pass, as ``(outcome told once or None, line)``: every
    update applied, and each review or failure not already reported for that same target revision (a
    pending review is not repeated every day)."""
    updated = [o for o in outcomes if o["status"] == "updated"]
    pending = [o for o in outcomes if o["status"] in _TOLD_ONCE
               and already_told.get(o["name"]) != [o["status"], o["latest"]]]
    lines: list[tuple[Optional[dict], str]] = []
    if updated:
        names = ", ".join(f"{o['name']} ({_short(o['current'])} → {_short(o['latest'])})"
                          if o["current"] and o["latest"] else o["name"] for o in updated)
        lines.append((None, f"✓ Plugins updated automatically: {names}. "
                            "Turn this off with `hermes plugins auto-update off`."))
    for o in pending:
        lines.append((o, _TOLD_ONCE[o["status"]].format(name=o["name"], detail=_clip(o["detail"]))))
    return lines


# Outcomes told once per target revision. "nothing was changed" only where the refusal comes before the
# new tree is published (consent, scan, requires_hermes); a failure may have stopped after it.
_TOLD_ONCE = {
    "needs_review": ("Plugin update for {name} needs your review; nothing was changed. "
                     "Run `hermes plugins update {name}` in a terminal. ({detail})"),
    "needs_hermes": ("Plugin update for {name} needs a newer Hermes; nothing was changed. "
                     "Run `hermes update`, and it applies on the next check. ({detail})"),
    "failed": ("Plugin update for {name} could not be applied automatically. "
               "Run `hermes plugins update {name}` in a terminal to see why. ({detail})"),
}


def is_auto_update_notice(message: str, name: str) -> bool:
    """Whether a kept notice is one of this cadence's auto-apply lines about the plugin *name* (all
    three differ only in their trailing detail, so the part before it identifies the plugin)."""
    for template in _TOLD_ONCE.values():
        head = template.format(name=name, detail="").removesuffix(" ()")
        if message == head or message.startswith(head + " ("):
            return True
    return False


def clear_update_notices(name: str) -> None:
    """The update for *name* landed (or it is already at its target): drop the kept auto-update notices
    about it, so the next turn does not send the user back to the command that just ran. A reinstall can
    surface the same review again, so its told-once row goes with the withdrawn notice. Never raises;
    notices about every other plugin stay kept."""
    from hermes_cli.left_core_migration import withdraw_kept_notices

    if not withdraw_kept_notices(lambda message: is_auto_update_notice(message, name)):
        return  # nothing withdrawn (a missing notices file included): do not create a history either
    try:
        with _notice_history() as told:
            told.pop(name, None)
    except OSError:  # unreadable/unwritable home: the notice is already gone
        return


def _clip(detail: str, limit: int = 200) -> str:
    return detail if len(detail) <= limit else detail[: limit - 1] + "…"


def _review_still_applies(outcome: dict, installs: dict, checked_installs: dict | None) -> bool:
    """Whether *outcome*'s kept line still describes the install: the plugin's record is still there at the
    revision the tick snapshotted before checking. A failed outcome is judged against the revision it left on
    disk (publication may have happened before the failure); an update from another surface after that, or a
    removal, makes the line stale. A plugin the snapshot did not carry has no revision to compare."""
    name = outcome["name"]
    record = installs.get(name)
    failed_revision = outcome.get("failed_revision")
    if outcome.get("status") == "failed" and failed_revision is not None:
        return isinstance(record, dict) and str(record.get("revision") or "") == failed_revision
    if checked_installs is None or name not in checked_installs:
        return True
    return isinstance(record, dict) and (str(record.get("revision") or "")
                                         == str((checked_installs.get(name) or {}).get("revision") or ""))


def _report_auto_apply(outcomes: list[dict], log, *, plugins_dir: Path | None = None,
                       checked_installs: dict | None = None) -> None:
    """Tell the user, once, on the next turn someone sees (CLI, TUI, Desktop or chat): the gateway's log
    is the only other trace of an unattended update. Never raises."""
    try:
        installs = snapshot_installs(plugins_dir) if plugins_dir else {}
        from hermes_cli.left_core_migration import keep_startup_notice

        with _notice_history() as told:  # the same lock a withdrawal takes: no row survives as a stale replay
            kept = set()
            for outcome, line in _notice_lines(outcomes, told):
                if outcome is not None and not _review_still_applies(outcome, installs, checked_installs):
                    continue
                if keep_startup_notice(line) and outcome is not None:
                    kept.add(outcome["name"])
            for o in outcomes:  # a review whose notice could not be queued is not marked told: next pass retries
                if o["name"] in kept:
                    told[o["name"]] = [o["status"], o["latest"]]
                elif o["status"] not in _TOLD_ONCE:
                    told.pop(o["name"], None)
    except Exception:
        log.debug("plugin auto-update notice not kept", exc_info=True)


def _run_check_locked(
    *,
    run_checks_fn: Callable[..., list],
    plugins_dir: Path,
    apply_updates_fn: Optional[Callable[[str], Optional[bool]]],
    log,
    config_get: Callable | None = None,
) -> list:
    check_ok = True
    warning = ""
    checked_installs: dict = {}
    try:
        checked_installs = snapshot_installs(plugins_dir)
        results = run_checks_fn(plugins_dir)
    except Exception:
        warning = "plugin update check failed"
        log.warning(warning, exc_info=True)
        results = []
        check_ok = False

    if check_ok:
        record_check_results(results, checked_installs)

    try:
        from pm import receipt
        token = receipt.begin("plugin-check")
        receipt.record_plugin_checks(results)
        if warning:
            receipt.record_warning(warning)
        updates = [r for r in results if getattr(r, "update_available", None) is True]
        receipt.finalize("failed" if not check_ok else "updates-available" if updates else "ok",
                         exit_code=0 if check_ok else 1, token=token)
    except Exception:
        log.debug("plugin-check receipt write failed", exc_info=True)

    # ONE actionable line (a log, not a system-prompt mutation — cache safe)
    updates = [r for r in results if getattr(r, "update_available", None) is True]
    needs_fixing = [r for r in results if getattr(r, "needs_fixing", None)]
    if updates:
        names = ", ".join(r.name for r in updates)
        log.info(
            "plugin updates available: %s — run `hermes plugins check-updates` "
            "and `hermes plugins update <name>`",
            names,
        )
    if needs_fixing:
        names = ", ".join(r.name for r in needs_fixing)
        log.warning(
            "plugin update_url mismatches need attention: %s — run "
            "`hermes plugins trust-update-url <name>` after review",
            names,
        )

    # Unattended apply (default on): the classes `hermes plugins update` can move (catalog re-pins to
    # the reviewed sha, tracked git pulls), scan-gated by the update path itself, which also refuses a
    # widened plugin, new dependencies or a too-new requires_hermes without a terminal. Pinned/manual/
    # drift/pip are never auto-applied (their update_available is False/None or their class excludes it).
    if apply_updates_fn and updates and auto_apply_enabled(config_get):
        outcomes = _auto_apply(updates, checked_installs, apply_updates_fn, log, plugins_dir)
        _report_auto_apply(outcomes, log, plugins_dir=plugins_dir, checked_installs=checked_installs)
        failed_apply = any(o.get("status") == "failed" for o in outcomes)
    else:
        failed_apply = False

    # stamp the marker AFTER a completed run (even a failed one — a
    # failing check retrying every tick would hammer the network).
    # A check that succeeded but whose applies failed on a transient fetch
    # is different: backdate so the retry is due in _FAILED_RETRY_HOURS,
    # not the full interval — the next tick then re-checks and retries.
    try:
        marker = _markers_dir() / "last-run"
        stamp = int(time.time())
        if failed_apply:
            interval = check_interval_hours(config_get)
            if interval > _FAILED_RETRY_HOURS:
                stamp -= int((interval - _FAILED_RETRY_HOURS) * 3600)
                log.info("plugin update check: apply failed on a transient error; "
                         "next check in %.1fh instead of %.1fh", _FAILED_RETRY_HOURS, interval)
        marker.write_text(str(stamp), encoding="utf-8")
        os.utime(marker, (stamp, stamp))  # check_due reads st_mtime, not the content
    except OSError:
        pass
    return results


# ---------------------------------------------------------------------------
# the production caller: real seams for the gateway boot/housekeeping tick
# ---------------------------------------------------------------------------

def maybe_run_gateway_check(
    *,
    run_checks_fn: Optional[Callable[..., list]] = None,
    apply_updates_fn: Optional[Callable[[str], Optional[bool]]] = None,
    plugins_dir: Optional[Path] = None,
    log=None,
    now: Optional[float] = None,
) -> Optional[list]:
    """The tick every gateway boot / housekeeping pass calls.

    Fills in the REAL seams ``run_scheduled_check`` leaves injectable:
    the same read-only ``plugins_updates.run_checks`` the manual
    ``hermes plugins check-updates`` uses (urllib feed fetch, git
    ls-remote, PyPI latest), the real plugins dir, and the manual
    ``hermes plugins update <name>`` flow as the apply path —
    auto-apply rides the identical security/consent/scan pipeline.

    Returns the check results, or None when not due / disabled. Due-gated
    by ``plugins.auto_update_check_hours`` (0 disables); a network error
    costs one warning and a stamped marker — never an apply.
    """
    if plugins_dir is None:
        from hermes_cli import plugins_cmd

        plugins_dir = plugins_cmd._plugins_dir()
    if run_checks_fn is None:
        # ONE shared network-default implementation — plugins_updates
        # owns default_fetch / default_ls_remote / _default_pypi_latest;
        # the manual `hermes plugins check-updates` passes the same
        # defaults. No boilerplate re-derivation here.
        from hermes_cli.plugins_updates import run_checks

        run_checks_fn = run_checks
    if apply_updates_fn is None:
        # update_one with no terminal, refusals raised (cmd_update would turn them into an exit)
        from hermes_cli import plugins_auto_update

        apply_updates_fn = plugins_auto_update.apply_unattended
    from hermes_cli.plugin_catalog import refresh_catalog_once

    # One catalog snapshot (fetched only once a lookup needs it) for the check and every apply: a
    # fetch that fails between them must not hand the apply other pins than the check compared.
    with refresh_catalog_once():
        return run_scheduled_check(
            run_checks_fn=run_checks_fn,
            plugins_dir=plugins_dir,
            apply_updates_fn=apply_updates_fn,
            log=log,
            now=now,
        )
