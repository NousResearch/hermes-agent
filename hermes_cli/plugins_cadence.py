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

import logging
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from utils import is_truthy_value

_MARKERS_DIR = "plugin-update-checks"
_DEFAULT_INTERVAL_HOURS = 24


def _marker_path() -> Path:
    """The last-run marker, resolved per call (tests monkeypatch
    get_hermes_home). Derivation only — NO mkdir: a due-check or any
    read path must not create user state."""
    from hermes_constants import get_hermes_home

    return get_hermes_home() / _MARKERS_DIR / "last-run"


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


def _read_state(filename: str):
    """One file of the markers dir, parsed; ``None`` when absent or unreadable."""
    import json

    try:
        return json.loads((_marker_path().parent / filename).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def _checked_rows() -> list[dict]:
    """The last check's rows; one without a usable name (a damaged file) is skipped, never raised on."""
    rows = _read_state("results.json")
    return [r for r in rows if isinstance(r, dict) and isinstance(r.get("name"), str)] if isinstance(rows, list) else []


def cached_git_updates(install_metadata: dict) -> dict[str, str]:
    """``{plugin name: what the update moves to}`` (a commit or a feed version) for git installs the last
    check found behind. A result is dropped once the install it was checked against changed (updated,
    reinstalled from another source, or pinned with ``--ref``), so Desktop never offers an update that
    already landed or one ``update`` would refuse."""
    out: dict[str, str] = {}
    for row in _checked_rows():
        if row.get("class") != "git" or row.get("update_available") is not True:
            continue
        current = _install_fingerprint(install_metadata.get(row["name"]))
        if current and not current["pinned"] and current == row.get("checked_install") and row.get("latest"):
            out[row["name"]] = str(row["latest"])
    return out


def record_apply_outcomes(outcomes: list[dict], checked_installs: dict) -> None:
    """Persist what the last auto-apply pass could not move and why, each with the install it was about,
    for :func:`with_update_review`. Unlike ``auto-apply.json`` (which notices were already delivered) this
    holds only that pass, whether or not anyone was told. Never raises."""
    import json

    from utils import atomic_write_text

    try:
        rows = {o["name"]: {"status": o["status"], "detail": _clip(o["detail"], 500), "latest": o["latest"],
                            "checked_install": _install_fingerprint(checked_installs.get(o["name"]))}
                for o in outcomes if o["status"] in ("needs_review", "failed")}
        atomic_write_text(_markers_dir() / "outcomes.json", json.dumps(rows, indent=2) + "\n")
    except (OSError, TypeError, ValueError):
        logging.getLogger(__name__).debug("plugin auto-apply outcomes not kept", exc_info=True)


def _listed_requirements() -> dict[tuple[str, str], str]:
    """``{(catalog name, pinned sha): requires_hermes}`` from the catalog read this listing already made (its
    ``same_source_snapshot``), so a pin newer than the last check is judged at once; ``{}`` outside a listing."""
    from hermes_cli.plugins_cmd_catalog import _same_source_scope

    entries = (_same_source_scope.get() or {}).get("entries") or ()
    return {(e.name, e.sha.lower()): e.requires_hermes for e in entries}


def with_update_review(plugins: list[dict], install_metadata: dict) -> list[dict]:
    """Say on every ``plugins.manage list`` row with an update why it has not landed: ``update_review_status``
    is ``held`` (``--ref``), ``needs_hermes``, ``needs_review`` / ``failed`` (the last auto-apply pass refused
    exactly this update of exactly this install) or ``available`` (nothing refuses it: what an earlier pass
    refused stops counting while auto-apply is off). Local files only. A record about another install or another target says nothing about this row, so
    an update, a reinstall, a hold or a newer target clears it without anyone pruning the files."""
    from hermes_cli.plugins_auto_update import HELD_WITH_REF, held_with_ref
    from hermes_cli.plugins_updates import CheckResult, held_for_newer_hermes

    checks, requirements = {r["name"]: r for r in _checked_rows()}, _listed_requirements()
    outcomes = _read_state("outcomes.json")
    outcomes = outcomes if isinstance(outcomes, dict) and outcomes and auto_apply_enabled() else {}
    for plugin in plugins:
        if plugin.get("update_available") is not True:
            continue
        name = Path(plugin["install_dir"]).name  # install records and checks are keyed by folder
        record = install_metadata.get(name)
        target = str(plugin.get("update_target") or plugin.get("catalog_sha") or "").lower()
        current = _install_fingerprint(record)
        check, outcome = (
            row if isinstance(row, dict) and current is not None and row.get("checked_install") == current
            and str(row.get("latest") or "").lower() == target else {}
            for row in (checks.get(name), outcomes.get(name)))
        min_hermes = requirements.get((str(plugin.get("catalog_name")), target), check.get("min_hermes"))
        status, detail = "available", ""
        if held_with_ref(record):
            status, detail = "held", HELD_WITH_REF.format(name=name)
        # asked again of the running Hermes: `hermes update` resolves this one without another check
        elif isinstance(min_hermes, str) and (too_new := held_for_newer_hermes(
                CheckResult(name=name, klass=str(check.get("class")), min_hermes=min_hermes))):
            status, detail = "needs_hermes", too_new
        elif outcome.get("status") in ("needs_review", "failed"):
            status, detail = outcome["status"], str(outcome.get("detail") or "")
        plugin.update({"update_review_status": status, **({"update_review_detail": detail} if detail else {})})
    return plugins


def _markers_dir() -> Path:
    """The markers dir, created on demand — WRITE paths only."""
    from hermes_constants import mkdir_under_hermes_home

    return mkdir_under_hermes_home(_marker_path().parent)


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
        try:
            changed = apply_updates_fn(r.name)
            if changed is False:
                outcomes.append({**row, "status": "current"})
            else:  # name what landed: the remote may have moved past the checked revision
                installed = (snapshot_installs(plugins_dir).get(r.name) or {}) if plugins_dir else {}
                outcomes.append({**row, "status": "updated",
                                 "latest": str(installed.get("revision") or row["latest"])})
        except HeldWithRef as exc:  # held with --ref while the check ran
            log.info("plugin %s not auto-updated: %s", r.name, exc)
            outcomes.append({**row, "status": "held", "detail": str(exc)})
        except RepinConsentRequired as exc:
            log.info("plugin %s has an update that needs your review: run `hermes plugins update %s`",
                     r.name, r.name)
            outcomes.append({**row, "status": "needs_review", "detail": str(exc)})
        except PluginOperationError as exc:
            log.warning("auto-apply of %s not applied: %s", r.name, exc)
            outcomes.append({**row, "status": "needs_review" if _needs_review(exc) else "failed",
                             "detail": str(exc)})
        except (Exception, SystemExit) as exc:
            log.warning("auto-apply of %s failed", r.name, exc_info=True)
            outcomes.append({**row, "status": "failed", "detail": f"{type(exc).__name__}: {exc}"})
    record_apply_outcomes(outcomes, checked_installs)
    return outcomes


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


def _clip(detail: str, limit: int = 200) -> str:
    return detail if len(detail) <= limit else detail[: limit - 1] + "…"


def _report_auto_apply(outcomes: list[dict], log) -> None:
    """Tell the user, once, on the next turn someone sees (CLI, TUI, Desktop or chat): the gateway's log
    is the only other trace of an unattended update. Never raises."""
    import json

    from utils import atomic_write_text

    try:
        path = _markers_dir() / "auto-apply.json"
        try:
            told = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            told = {}
        told = told if isinstance(told, dict) else {}
        from hermes_cli.left_core_migration import keep_startup_notice

        kept = set()
        for outcome, line in _notice_lines(outcomes, told):
            if keep_startup_notice(line) and outcome is not None:
                kept.add(outcome["name"])
        for o in outcomes:  # a review whose notice could not be queued is not marked told: next pass retries
            if o["name"] in kept:
                told[o["name"]] = [o["status"], o["latest"]]
            elif o["status"] not in _TOLD_ONCE:
                told.pop(o["name"], None)
        atomic_write_text(path, json.dumps(told, indent=2) + "\n")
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
        _report_auto_apply(_auto_apply(updates, checked_installs, apply_updates_fn, log, plugins_dir), log)

    # stamp the marker AFTER a completed run (even a failed one — a
    # failing check retrying every tick would hammer the network)
    try:
        marker = _markers_dir() / "last-run"
        marker.write_text(str(int(time.time())), encoding="utf-8")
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
