"""Post-update maintenance for ``hermes update``: pre-update backup snapshot, state-db verify/restore, curator/FTS notices, FHS path guard, completion summary.

Split out of ``update_cmd.py``, which re-imports every name so ``hermes_cli.update_cmd.<name>``
still resolves/monkeypatches. Origin helpers are imported lazily per function (no cycle;
test patches on ``update_cmd`` stay effective).
"""

import logging
from contextlib import contextmanager, suppress
import os
import select
import shutil
import subprocess
import sys
import threading
import time as _time
from pathlib import Path
from typing import Optional

from hermes_cli.update_cmd_common import _best_effort
from datetime import UTC

# Log-record parity with the origin module.
logger = logging.getLogger("hermes_cli.update_cmd")


def _prepare_updated_checkout(project_root: Path, *, desktop: bool) -> None:
    """Historical updater hook: never complete inside the pre-swap interpreter."""
    from hermes_cli._old_updater import stop_for_relaunch
    stop_for_relaunch(incomplete=True)


_PRE_UPDATE_SNAPSHOT_KEEP = 1

# Per-file cap for the quick snapshot (larger files skipped with a warning): it protects
# small hard-to-regenerate state, not a multi-GB state.db (24 GB cost ~60s + 24 GB/update).
_PRE_UPDATE_SNAPSHOT_MAX_FILE_SIZE = 1 << 30  # 1 GiB

#: Reinstalling through the official installer swaps in a Python whose SQLite is safe; the
#: one-liner differs per OS (mirrors ``uninstall._REINSTALL_HINT``). windows -> command
_REINSTALL_ONE_LINER = {
    True: "iex (irm https://hermes-agent.nousresearch.com/install.ps1)",
    False: "curl -fsSL https://hermes-agent.nousresearch.com/install.sh | bash",
}


def _sqlite_partial_completion_lines(sqlite_version: str) -> list[str]:
    """Shared ``⚠ Update partially complete`` wording for a vulnerable post-update SQLite, so the
    two completion banners cannot drift. The lead names the consequence, the second line the
    exact fix command."""
    from hermes_cli.update_cmd import _m
    return [
        f"⚠ Update partially complete — your Python's SQLite ({sqlite_version}) has a known "
        "corruption bug. Hermes works, but sessions could be damaged.",
        f"  Fix: run the installer again ({_REINSTALL_ONE_LINER[bool(_m()._is_windows())]}) "
        "which installs a safe Python, then run `hermes doctor` to confirm.",
    ]


def _load_updates_cfg() -> dict:
    """``updates`` section of config.yaml; ``{}`` on any failure."""
    from hermes_cli.config import load_config
    cfg = load_config() or {}
    updates = cfg.get("updates", {}) if isinstance(cfg, dict) else {}
    return updates if isinstance(updates, dict) else {}


def _purge_stale_hermes_modules() -> None:
    """Historical updater hook; module-graph surgery cannot complete an update."""
    from hermes_cli._old_updater import stop_for_relaunch
    stop_for_relaunch(incomplete=True)


def _reload_updated_runtime_modules() -> None:
    # Historical updater hook: dependency activation belongs to the next process.
    from hermes_cli._old_updater import stop_historical_updater

    stop_historical_updater("hermes_cli.update_cmd_maint._reload_updated_runtime_modules")


def _print_curator_first_run_notice() -> None:
    """Curator heads-up after update. Fires only when enabled AND never run — the window where
    the first pass (deferred one ``interval_hours``) is pending, so the user can preview or
    disable it first. Silent on steady state."""
    try:
        from agent import curator
        if not curator.is_enabled():
            return
        state = curator.load_state()
    except Exception:
        return
    if state.get("last_run_at"):
        return
    try:
        hours = curator.get_interval_hours()
    except Exception:
        hours = 24 * 7
    days = max(1, hours // 24)
    print()
    print("ℹ Skill curator")
    print(
        f"  Background skill maintenance is enabled. First pass is deferred "
        f"~{days}d after installation; only agent-created skills are in "
        f"scope and nothing is ever auto-deleted (archive is recoverable)."
    )
    print("  Preview now:  hermes curator run --dry-run")
    print("  Pause it:     hermes curator pause")
    print("  Docs:         https://hermes-agent.nousresearch.com/docs/user-guide/features/curator")


def _print_fts_optimize_available_notice() -> None:
    """Advertise the opt-in FTS storage rebuild when state.db still needs one.

    ``sessions.fts_optimize_notice``: ``advise`` (default), ``require`` (firmer), ``off``.
    """
    try:
        from hermes_cli.config import load_config
        mode = str(((load_config() or {}).get("sessions") or {}).get("fts_optimize_notice", "advise")).strip().lower()
    except Exception:
        mode = "advise"
    if mode == "off":
        return

    try:
        from hermes_constants import get_hermes_home
        from persistence.core.admin import AdminUnsupported
        from persistence_assembly import open_store_admin, profile_scope, store_location
    except Exception:
        return
    scope = profile_scope(home=get_hermes_home())
    db_path = store_location(scope)
    if db_path is None or not db_path.exists():
        return
    try:
        size_gb = db_path.stat().st_size / (1024 ** 3)
    except OSError:
        return
    # Small DBs: the win isn't worth the nag.
    if size_gb < 0.5:
        return
    try:
        admin = open_store_admin(scope)
        if isinstance(admin, AdminUnsupported):
            return
        # One read-only probe of the stored layout; an interrupted optimize-storage (v23 table shape but
        # backfill markers / trash tables remain) resumes on a re-run, so the command is offered again.
        notice = admin.fts_storage_notice()
    except Exception:
        return
    drift, legacy_inline, interrupted = notice["drift"], notice["legacy_inline"], notice["interrupted"]
    if not drift and not interrupted:
        return  # current layout already present (fresh/optimized)

    if interrupted:
        print()
        print("◆ Session database optimization incomplete")
        print(
            "  A previous `hermes sessions optimize-storage` run was "
            "interrupted. Search still works; re-run the command to resume "
            "and finish reclaiming disk:"
        )
        print("    hermes sessions optimize-storage")
        return

    print()
    if legacy_inline:
        # The ~60% figure was measured for this transition only (inline copies of every message dropped).
        est_reclaim = size_gb * 0.6
        if mode == "require":
            print("◆ Session database upgrade required")
            print(
                f"  Your search index uses the OLD storage layout and should be "
                f"upgraded. The new layout typically frees ~60% of state.db "
                f"(≈{est_reclaim:.1f} GB of your current {size_gb:.1f} GB) and is "
                f"required for continued optimal operation."
            )
        else:
            print("◆ Reclaim ~60% of your session database disk")
            print(
                f"  Your search index uses the old storage layout. Upgrading it "
                f"typically frees ~60% of state.db — about {est_reclaim:.1f} GB "
                f"of your current {size_gb:.1f} GB."
            )
    else:
        if mode == "require":
            print("◆ Search index rebuild required by your notice policy")
        else:
            print("◆ Search index update available")
        print(
            "  Your search index is on the compact layout from an earlier "
            "optimization, but a later release changed it. Running the "
            "command again rebuilds it in the current layout."
        )
    print("  Run when convenient:  hermes sessions optimize-storage")
    print(
        "  It runs in the foreground with a progress bar, is safe to "
        "interrupt/re-run, and never changes your conversations."
    )


def _print_curator_recent_run_notice() -> None:
    """Print the latest background curator run summary (rename map) once, stamping
    ``last_run_summary_shown_at``. Silent when never run, already shown, or no rename info."""
    try:
        from agent import curator
        state = curator.load_state()
    except Exception:
        return

    last_run_at = state.get("last_run_at")
    if not last_run_at:
        return  # no curator run yet — first-run notice handles this case
    if state.get("last_run_summary_shown_at") == last_run_at:
        return  # already shown for this run
    summary = state.get("last_run_summary") or ""
    if not summary:
        return

    # Only a multi-line summary (rename map) is worth showing; still stamp it shown.
    if "\n" in summary:
        print()
        print(f"ℹ Skill curator — last run {_format_time_ago(last_run_at)}")
        for line in summary.splitlines():
            print(f"  {line}")
        print("  (This message shows once per curator run. View anytime: hermes curator status)")

    with suppress(Exception):
        state["last_run_summary_shown_at"] = last_run_at
        curator.save_state(state)


def _format_time_ago(iso_ts: str) -> str:
    """Render an ISO timestamp as `Xh ago` / `Xd ago` / `Xm ago`. Best effort."""
    try:
        from datetime import datetime, timezone
        ts = datetime.fromisoformat(iso_ts)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        secs = int((datetime.now(UTC) - ts).total_seconds())
        if secs < 60:
            return "just now"
        if secs < 3600:
            return f"{secs // 60}m ago"
        if secs < 86400:
            return f"{secs // 3600}h ago"
        return f"{secs // 86400}d ago"
    except Exception:
        return "recently"


def _reload_process_scan_modules() -> None:
    """Historical updater hook; scans now run only in fresh completion Python."""
    from hermes_cli._old_updater import stop_for_relaunch
    stop_for_relaunch(incomplete=True)


def _finish_dashboard_update_cleanup(
    node_failures: list[str], already_restarted_units: set[str] | None = None
) -> None:
    """Historical updater hook; do not continue a pre-PM update after the swap."""
    from hermes_cli._old_updater import stop_historical_updater

    stop_historical_updater("hermes_cli.update_cmd_maint._finish_dashboard_update_cleanup")


def _refresh_dashboard_after_update(*, already_restarted_units: set[str] | None = None) -> set[int]:
    """Refresh managed dashboards or stop stale manual ones after an update; returns the PIDs it
    stopped and could not bring back, so the receipt records them ``failed`` (#109290).

    *already_restarted_units*: systemd unit names (no ``.service``) the fleet-restart loop
    already handled (restarted, declined, or failed; each already reported), so a Serve-only
    install isn't restarted a second time here and a declined or failed unit isn't retried (#141021).

    See #83595.
    """
    from hermes_cli.update_cmd import _m, _record_update_step
    from hermes_constants import get_hermes_home

    try:
        stop_result = _m()._kill_stale_dashboard_processes(
            restart_managed=True, already_restarted_units=already_restarted_units,
            scope_home=str(get_hermes_home()),
        )
    except Exception as exc:
        # Isolated like every sibling post-update step: a failure here (#112604) used to abort
        # the fleet matrix, reconciliation and the inner receipt finalize that follow it. A
        # dashboard/serve left on pre-update code is still caught by the survivor probe →
        # reconciliation (an owed gateway_restart follow-up).
        logger.warning("Post-update dashboard cleanup failed: %s", exc)
        _record_update_step("dashboard_cleanup", False, f"{type(exc).__name__}: {exc}")
        print()
        print(f"⚠ Could not refresh running dashboard/serve process(es): {exc}")
        print("  If one is still running, restart it so it serves the updated code:")
        print("    hermes dashboard --port <port>   (or: systemctl --user restart hermes-dashboard)")
        return set()
    unrecovered = {int(pid) for pid in stop_result.get("unrecovered") or ()}
    if not unrecovered:
        return unrecovered

    print()
    print("⚠ A web dashboard/serve process was stopped during update and could not be auto-restarted.")
    print("  Re-launch it when you want the web UI back:")
    print("    hermes dashboard --port <port>")
    return unrecovered


def _print_update_completion(message: str) -> None:
    """Print the outcome (with branch @ sha so drift is visible) plus, when launched by the
    dashboard with an action id, a receipt line the Desktop matches after restart.

    See #47359, #58764.
    """
    from hermes_cli.update_cmd import _branch_head_suffix
    print(f"{message}{_branch_head_suffix()}")
    action_id = os.environ.get("HERMES_ACTION_ID", "")
    if len(action_id) == 32 and all(char in "0123456789abcdef" for char in action_id):
        print(f"=== hermes-update completed {action_id} ===")


def _read_project_version() -> str | None:
    """``version`` from the checkout's pyproject.toml (not importlib.metadata, which still
    describes the OLD version after a pull). None on any failure — cosmetic, never breaks."""
    from hermes_cli.update_cmd import _m
    try:
        import tomllib
        with open(_m().PROJECT_ROOT / "pyproject.toml", "rb") as fh:  # windows-footgun: ok — binary mode, tomllib requires bytes
            version = tomllib.load(fh).get("project", {}).get("version")
        return str(version) if version else None
    except Exception:
        return None


def _checkout_version() -> str | None:
    """The checkout's runtime identity, computed exactly as ``write_source_stamp`` publishes it.

    pyproject.toml is an inert 0.0.0 on source checkouts; the release a checkout
    runs is derived from its reachable tags.
    """
    from hermes_cli.update_cmd import _m
    from hermes_cli.version_info import _git_version_info
    info = _git_version_info(Path(_m().PROJECT_ROOT), include_untracked=True)
    return info.derived_version if info.commit else None


def _update_complete_message(pre_version: str | None) -> str:
    """Completion line with ``vA → vB`` when known; plain when either side is unknown or
    the version did not change.

    Ported from PrimeIntellect-ai/prime-agent#630: after a successful self-update, show both versions
    (``v0.19.4 → v0.20.0``) so the user can see what they actually got. Falls back to the plain message when
    either side is unknown or the version did not change.
    """
    def shown(version: str) -> str:
        # A tagless checkout's identity is ``git.<sha>``, not a release number.
        return f"v{version}" if version[:1].isdigit() else version

    post_version = _checkout_version()
    if pre_version and post_version and pre_version != post_version:
        return f"✓ Update complete! ({shown(pre_version)} → {shown(post_version)})"
    if post_version:
        return f"✓ Update complete! ({shown(post_version)})"
    return "✓ Update complete!"


def _post_update_sqlite_runtime_status():
    """Return whether the interpreter used after update has safe SQLite."""
    from hermes_cli.sqlite_runtime import probe_sqlite_runtime
    # Completion already runs on PM's selected Python, not the obsolete repo venv.
    info = probe_sqlite_runtime(Path(sys.executable))
    return info is not None and not info.wal_reset_vulnerable, info


def _print_verified_update_completion(message: str) -> bool:
    """Print a success completion only after probing the next Hermes runtime."""
    from hermes_cli.update_cmd import _post_update_sqlite_runtime_status
    if not message.startswith("✓"):
        _print_update_completion(message)
        return False
    sqlite_runtime_ok, sqlite_info = _post_update_sqlite_runtime_status()
    if sqlite_info is None:
        # Grace path: an unprobeable interpreter (dev checkout, no probe subprocess) must not
        # fail the update — only a POSITIVE vulnerable probe withholds success.
        logger.debug("Post-update SQLite runtime probe unavailable; not blocking")
    if sqlite_info is None or sqlite_runtime_ok:
        _print_update_completion(message)
        return True
    print()
    for line in _sqlite_partial_completion_lines(sqlite_info.sqlite_version_string):
        print(line)
    return False


def _print_update_summary(*, node_failures: list, desktop_build_ok: bool, pre_update_version: str | None) -> bool:
    """Historical updater hook; old soft-build results cannot establish completion."""
    from hermes_cli._old_updater import stop_historical_updater

    stop_historical_updater("hermes_cli.update_cmd_maint._print_update_summary")


_SQLITE_FILE_SUFFIXES = ("", "-wal", "-shm", "-journal")


def _discard_kept_state_db(kept: Path) -> None:
    for suffix in _SQLITE_FILE_SUFFIXES:
        kept.with_name(kept.name + suffix).unlink(missing_ok=True)


def _state_db_unchanged_since_kept(state_path: Path, kept: Path) -> bool:
    import filecmp

    from hermes_cli.sqlite_safe_read import LiveConnectionError, offline_file_access

    live_main = Path(os.path.realpath(state_path))  # where SQLite keeps a symlinked db's sidecars
    # -shm is a shared-memory index that any reader rewrites; only the data files say "touched".
    # A raw read under a live in-process connection would cancel its POSIX locks: unknown, keep.
    try:
        with offline_file_access(state_path, what="compare"):
            for suffix in ("", "-wal", "-journal"):
                live = live_main.with_name(live_main.name + suffix)
                copy = kept.with_name(kept.name + suffix)
                if live.exists() != copy.exists():
                    return False
                if live.exists() and not filecmp.cmp(live, copy, shallow=False):
                    return False
    except LiveConnectionError:
        return False
    return True


# Run as a child process: closing a raw handle on state.db in THIS process would cancel the
# POSIX locks the restore holds to keep other writers out while the copy is taken.
_COPY_ASIDE_CHILD = """
import os, shutil, sys
os.umask(0o077)
pairs = sys.argv[1:]
for source, target in zip(pairs[::2], pairs[1::2]):
    if os.path.exists(source):
        shutil.copyfile(source, target)
"""


# Other writers wait while the copy runs: generous for a multi-GB store on a slow disk, never unbounded.
_COPY_ASIDE_TIMEOUT_S = 1800


def _keep_replaced_state_db(state_path: Path, kept: Path) -> None:
    """Copy the database an auto-restore is about to overwrite to *kept*, including data sidecars.

    Called by the restore right before it publishes, while it holds state.db's write lock, so the
    copy holds every commit another process was told succeeded. SQLite keeps a symlinked
    database's sidecars beside the link's target, so they are read from there. The snapshot can
    be far older than the damaged file, which often still holds recoverable rows: an OSError
    here stops the restore, because a damaged database beats no database.
    """
    from hermes_cli.backup_atomic import _fsync_file, _fsync_staged_dir

    source = Path(os.path.realpath(state_path))
    # Windows denies reads across the write lock in -shm. SQLite rebuilds this index from -wal.
    pairs = [(source.with_name(source.name + suffix), kept.with_name(kept.name + suffix))
             for suffix in _SQLITE_FILE_SUFFIXES if suffix != "-shm"]
    argv = [sys.executable, "-c", _COPY_ASIDE_CHILD, *(os.fspath(path) for pair in pairs for path in pair)]
    # A backup that failed after its first step reaches the fallback, which copies again: a -wal
    # kept by the first copy must not sit beside a main file the second copy replaced.
    _discard_kept_state_db(kept)
    try:
        try:
            done = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, check=False,
                                  text=True, encoding="utf-8", errors="replace", timeout=_COPY_ASIDE_TIMEOUT_S)
        except subprocess.TimeoutExpired as exc:
            raise OSError(f"copying state.db aside took over {_COPY_ASIDE_TIMEOUT_S} s") from exc
        if done.returncode != 0:
            lines = (done.stderr or "").strip().splitlines()
            raise OSError(lines[-1] if lines else f"copy exited with status {done.returncode}")
        for _source, target in pairs:
            if target.exists():
                target.chmod(0o600)
                _fsync_file(target)
        _fsync_staged_dir(kept.parent)
    except OSError:
        _discard_kept_state_db(kept)
        raise


def _restore_state_db_from_snapshot(state_path: Path, snap_state: Path) -> bool:
    """Restore through backup's authority reservation and pre-publication epoch floor.

    Use the single-database primitive, not whole-profile restore: post-update config
    and unrelated files must not roll back with a damaged transcript store.
    """
    from gateway.runtime_ownership import OwnershipConflict, exclusive_maintenance
    from hermes_cli.backup import verify_sqlite_integrity

    snap_state.stat()  # Preserve the caller's OSError reporting for missing snapshots.
    snap_check = verify_sqlite_integrity(snap_state, check_header=True, run_pragma=True)
    if not snap_check.get("valid"):
        # The caller says "see the restore diagnostic above": a silent False would leave none.
        print(f"  ✗ Snapshot {snap_state.parent.name} did not verify ({snap_check.get('message', 'unknown error')});"
              " state.db was not restored.")
        return False
    # The reservation keeps a runtime from starting; the restore's own write lock keeps every
    # other writer out from the copy aside through publication.
    try:
        with exclusive_maintenance([state_path.absolute().parent, state_path.resolve().parent]):
            return _keep_and_restore_state_db(state_path, snap_state)
    except OwnershipConflict as exc:
        logger.error("%s", exc)
        _print_restore_refused()
        return False


def _print_restore_refused() -> None:
    print("  ✗ Auto-restore refused or failed; state.db was not restored.")
    print("    Stop the owning runtime and close database handles before retrying.")
    print("    If the canonical runtime epoch is unreadable, do not restore in place:")
    print("    use `hermes sessions recover --source <snapshot> --output <separate-path>`")
    print("    to salvage transcripts into a separate output.")


def _tables_missing_after_restore(state_path: Path, snap_state: Path) -> list[str] | None:
    """The snapshot's tables SQLite cannot find in the restored state.db; None when either cannot be read
    right now (another process holding a lock proves nothing about the restore)."""
    from persistence import PersistenceError
    from persistence.core.admin import AdminUnsupported
    from persistence_assembly import open_store_admin

    try:
        # A file check: naming the provider keeps the door from loading (and seeding) the current home.
        admin = open_store_admin(state_path, provider="sqlite")
        if isinstance(admin, AdminUnsupported):
            return None
        # SQLite's default lock wait.
        snapshot_tables = admin.table_names_of(snap_state, timeout_s=5.0)
        return sorted(snapshot_tables - admin.table_names_of(state_path, timeout_s=5.0))
    except (PersistenceError, RuntimeError):  # RuntimeError: a symlink loop on Python 3.11 and 3.12
        return None


def _keep_and_restore_state_db(state_path: Path, snap_state: Path) -> bool:
    from hermes_cli.backup import verify_sqlite_integrity
    from hermes_cli.backup_restore import _safe_restore_db, before_store_publish
    from hermes_cli.sqlite_safe_read import has_live_connection

    if has_live_connection(state_path):
        # The failure check and the restore's fallback both refuse raw access under it, so a
        # restore that stopped part-way could not be told apart from one that never started.
        logger.error("Refusing to restore %s: a connection to it is open in this process", state_path)
        _print_restore_refused()
        return False
    stamp = _time.strftime("%Y%m%d-%H%M%S", _time.gmtime())
    kept = state_path.with_name(f"{state_path.name}.replaced-{stamp}-{os.getpid()}")
    copy_failures: list[OSError] = []

    def keep_aside() -> None:
        try:
            _keep_replaced_state_db(state_path, kept)
        except OSError as exc:
            copy_failures.append(exc)
            raise

    with before_store_publish(keep_aside):
        published = _safe_restore_db(snap_state, state_path)
    if copy_failures:
        print(f"  ✗ Auto-restore file copy failed: {copy_failures[-1]}")
        print("    state.db was not restored.")
        return False
    if not published:
        # A restore can fail after it unlinked or partly rewrote state.db; then the copy is the
        # only pre-restore image left, so it is dropped only when the live files are untouched.
        if kept.exists() and not _state_db_unchanged_since_kept(state_path, kept):
            print("  ✗ Auto-restore failed part-way; state.db may be missing or changed.")
            print(f"    The pre-restore state.db is kept at {kept}")
            print(f"    Salvage it with `hermes sessions recover --source {kept} --output <new-path> --allow-partial`")
            return False
        _discard_kept_state_db(kept)
        _print_restore_refused()
        return False
    print(f"  ⚠ Replaced state.db kept at {kept}")
    print(f"    Rows newer than snapshot {snap_state.parent.name} are only there: salvage them with")
    print(f"    `hermes sessions recover --source {kept} --output <new-path> --allow-partial`")
    # The restore ran; only SQLite finding bad bytes in the result is a failure (#147938).
    restored = verify_sqlite_integrity(state_path, check_header=True, run_pragma=True)
    # Only a result SQLite read cleanly is compared; a locked one (valid None) stays deferred (#147938).
    missing = _tables_missing_after_restore(state_path, snap_state) if restored.get("valid") is True else None
    if restored.get("valid") is False or missing:
        problem = restored.get("message", "unknown error") if not missing else f"missing tables {', '.join(missing)}"
        # The snapshot is already published: say so, never imply nothing changed (#139012).
        print(f"  ✗ state.db WAS replaced from snapshot {snap_state.parent.name}, but SQLite finds the"
              f" restored copy damaged ({problem}).")
        print(f"    The database it replaced is kept at {kept}")
        return False
    return True


def _restore_if_still_damaged(state_path: Path, snap_state: Path, *, label: str, snapshot_id: str) -> None:
    """Re-verify state.db under the maintenance reservation, and restore only if it is still bad.

    The guard's first verdict is read without the reservation: a repair (``hermes sessions
    recover``, a manual copy) finishing between that read and the reservation would otherwise be
    overwritten with this update's older snapshot. The reservation nests inside the restore's own.
    """
    from gateway.runtime_ownership import OwnershipConflict, exclusive_maintenance
    from hermes_cli.backup import verify_sqlite_integrity

    try:
        with exclusive_maintenance([state_path.absolute().parent, state_path.resolve().parent]):
            now = verify_sqlite_integrity(state_path, check_header=True, run_pragma=True)
            if now.get("valid") is True:
                print(f"  ✓ state.db verifies now ({label}); it was repaired meanwhile and left unchanged.")
                return
            if now.get("valid") is None or now.get("size") is None:
                print(f"  ⚠ state.db verification deferred ({label}): {now.get('message', 'unknown error')}")
                return
            if _restore_state_db_from_snapshot(state_path, snap_state):
                print(f"  ✓ Auto-restored from snapshot {snapshot_id} ({label})")
            else:
                print("  ✗ Auto-restore did not complete; see the restore diagnostic above.")
    except OwnershipConflict as exc:
        logger.error("%s", exc)
        _print_restore_refused()


def _verify_and_restore_one_state_db(home: Path, *, label: str, snapshot_id: str | None = None) -> None:
    """Integrity check for ONE home's state.db; auto-restore only from the snapshot THIS update took.

    An unreadable (locked/held) database is never restored over, and an older snapshot on disk is
    never a restore source: either would roll healthy data back (#147938).
    Never raises: a guard that crashes the update tail is worse than what it detects."""
    try:
        from hermes_cli.backup import _quick_snapshot_root, verify_sqlite_integrity
        from persistence_assembly import profile_scope, store_location
        state_path = store_location(profile_scope(home=home))
        if state_path is None or not state_path.exists():
            return
        ok = verify_sqlite_integrity(state_path, check_header=True, run_pragma=True)
        if ok.get("valid"):
            logger.debug("Post-update state.db integrity OK (%s): %s", label, ok.get("message"))
            return
        # size=None: the live file's stat() failed after exists() passed (it moved or its parent
        # lost search permission for a moment), so no bytes were examined. That is no evidence of
        # corruption and must not roll back rows written after this update's snapshot.
        if ok.get("valid") is None or ok.get("size") is None:
            print(f"  ⚠ state.db verification deferred ({label}): {ok.get('message', 'unknown error')}")
            return
        print()
        print(f"⚠ state.db is corrupted after update ({label}): " + ok.get("message", "unknown error"))
        snap_state = _quick_snapshot_root(home) / snapshot_id / "state.db" if snapshot_id else None
        if snap_state is None or not snap_state.is_file():
            print("  ⚠ No state.db snapshot from this update for this home; state.db left unchanged.")
            return
        if verify_sqlite_integrity(snap_state, check_header=True, run_pragma=True).get("valid") is not True:
            print(f"  ⚠ Snapshot {snapshot_id} did not verify; state.db left unchanged.")
            return
        try:
            _restore_if_still_damaged(state_path, snap_state, label=label, snapshot_id=snapshot_id)
        except OSError as exc:
            print(f"  ✗ Auto-restore file copy failed: {exc}")
    except Exception as exc:
        logger.debug("Post-update state.db guard (%s) failed: %s", label, exc)


def _verify_and_restore_state_dbs_post_update(snapshot_id: str | None = None) -> None:
    """Integrity guard for the ROOT state.db AND every sibling profile's (the snapshot covers
    siblings, so the guard must too or a corrupt profile DB goes undetected).

    See #97994.
    """
    from hermes_cli.update_cmd import get_hermes_home
    home = get_hermes_home()
    _verify_and_restore_one_state_db(home, label="default home", snapshot_id=snapshot_id)
    with _best_effort('Sibling-profile state.db guard sweep failed: %s'):
        from hermes_cli.backup import _sibling_profile_homes
        from hermes_cli.update_cmd_config import _LAST_SIBLING_SNAPSHOTS
        for name, profile_home in _sibling_profile_homes(home):
            _verify_and_restore_one_state_db(
                profile_home, label=f"profile {name}", snapshot_id=_LAST_SIBLING_SNAPSHOTS.get(name))


def _invalidate_live_plugin_catalog_caches() -> None:
    """Drop the cached live plugin catalog under the active home AND every sibling profile's.

    The checkout is shared across profiles, so an update's code swap changes every profile's
    catalog truth at once: a live snapshot cached before the swap would out-vote the newer
    in-tree catalog (the pin it just bumped, the entry it just added) for the rest of the cache
    TTL (#119340). Mirrors the state.db guard's home + siblings iteration. Never raises —
    :func:`plugin_catalog.invalidate_live_cache_for_home` is best-effort per home.
    """
    from hermes_cli.update_cmd import get_hermes_home
    home = get_hermes_home()
    from hermes_cli.plugin_catalog import invalidate_live_cache_for_home
    invalidate_live_cache_for_home(home)
    with suppress(Exception):
        from hermes_cli.backup import _sibling_profile_homes
        for _name, profile_home in _sibling_profile_homes(home):
            invalidate_live_cache_for_home(profile_home)


def _report_catalog_plugin_updates() -> None:
    from hermes_cli.backup import _sibling_profile_homes
    from hermes_cli.plugins_auto_update import report_catalog_updates_after_hermes_update
    from hermes_cli.update_cmd import get_hermes_home
    home = get_hermes_home()
    report_catalog_updates_after_hermes_update(home, _sibling_profile_homes(home))


def _print_bundled_skills_sync_report() -> None:
    """Run ``sync_skills`` (copies new, updates changed, respects user deletions) and print its summary."""
    from tools.skills_sync import sync_skills
    result = sync_skills(quiet=True)
    if result["copied"]:
        print(f"  + {len(result['copied'])} new: {', '.join(result['copied'])}")
    if result.get("updated"):
        print(f"  ↑ {len(result['updated'])} updated: {', '.join(result['updated'])}")
    if result.get("user_modified"):
        print(f"  ~ {len(result['user_modified'])} user-modified (kept)")
        print("    → see them: hermes skills list-modified  (diff/reset to resume updates)")
    if result.get("cleaned"):
        print(f"  − {len(result['cleaned'])} removed from manifest")
    if result.get("relocated"):
        print(f"  → {len(result['relocated'])} moved to new upstream paths: {', '.join(result['relocated'])}")
    if not result["copied"] and not result.get("updated"):
        print("  ✓ Skills are up to date")


def _ensure_fhs_path_guard() -> None:
    """Ensure /usr/local/bin is on PATH for RHEL-family root non-login shells (su, sudo -s,
    tmux), where neither /etc/bashrc nor .bash_profile adds it. Mirrors install.sh. Idempotent;
    no-op on non-Linux/non-root/non-FHS or when ``bash -i -c 'command -v hermes'`` resolves."""
    from hermes_cli.update_cmd import _m
    if _m().sys.platform != "linux":
        return
    try:
        if os.geteuid() != 0:  # windows-footgun: ok — Linux FHS helper, guarded by sys.platform == "linux" above + AttributeError catch
            return
    except AttributeError:
        return
    # Only for FHS-layout installs (link at /usr/local/bin/hermes).
    fhs_link = Path("/usr/local/bin/hermes")
    if not fhs_link.is_symlink() and not fhs_link.exists():
        return

    # ``bash -i -c`` sources ~/.bashrc but NOT ~/.bash_profile or /etc/profile — the exact
    # scenario where RHEL root loses /usr/local/bin.
    home = os.environ.get("HOME") or "/root"
    try:
        probe = subprocess.run(
            [
                "env",
                "-i",
                f"HOME={home}",
                f"TERM={os.environ.get('TERM', 'dumb')}",
                "bash",
                "-i",
                "-c",
                "command -v hermes",
            ],
            # Fallback: blunt systemctl restart. This is what the old code always did; we get here only when
            # the graceful path failed (unit missing SIGUSR1 wiring, drain exceeded the budget,
            # restart-policy mismatch). Always `reset-failed` first. If systemd's own auto-restart attempts
            # already parked the unit in a failed state (transient CHDIR / OOM / filesystem race after our
            # drain + exit-75), a plain `systemctl restart` can wedge against the RestartSec backoff and
            # leave the unit dead. Clearing the failed state first makes the restart idempotent. Mirrors the
            # recovery path in `hermes gateway restart` (`systemd_restart()`) as of PR #20949.
            capture_output=True,
            text=True, encoding="utf-8", errors="replace",
            timeout=10,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return  # no bash or probe hung — don't block update on this
    if probe.returncode == 0:
        return  # already on PATH, nothing to do

    path_line = 'export PATH="/usr/local/bin:$PATH"'
    path_comment = "# Hermes Agent — ensure /usr/local/bin is on PATH (RHEL non-login shells)"
    wrote_any = False
    for candidate in (".bashrc", ".bash_profile"):
        cfg = Path(home) / candidate
        if not cfg.is_file():
            continue
        try:
            existing = cfg.read_text(errors="replace", encoding="utf-8-sig")
        except OSError:
            continue
        # Idempotency: any uncommented PATH line referencing /usr/local/bin (install.sh grep).
        if any(
            "/usr/local/bin" in line and "PATH" in line and not line.lstrip().startswith("#")
            for line in existing.splitlines()
        ):
            continue
        try:
            with cfg.open("a", encoding="utf-8") as f:
                f.write("\n" + path_comment + "\n" + path_line + "\n")
        except OSError as e:
            print(f"  ⚠ Could not update {cfg}: {e}")
            continue
        print(f"  ✓ Added /usr/local/bin to PATH in {cfg}")
        wrote_any = True
    if wrote_any:
        print("    (reload your shell or run 'source ~/.bashrc' to pick it up)")


def _ensure_acp_launcher() -> None:
    """Historical export; launcher policy belongs to the launcher owner."""
    from hermes_cli import _launchers
    from hermes_cli.update_cmd import _m
    _launchers.expose_cli(_m().PROJECT_ROOT)


_BACKUP_MODE_ALIASES = {
    "off": "off", "false": "off", "none": "off", "disabled": "off",
    "full": "full", "zip": "full", "true": "full",
    "quick": "quick",
}


def _resolve_pre_update_backup_mode(args) -> str:
    """Backup mode ``off``/``quick``/``full``. CLI flags win (``--no-backup`` beats ``--backup``);
    config accepts mode strings plus legacy booleans (true→full, false→off, which also disables
    the quick snapshot). Default ``quick``."""
    if getattr(args, "no_backup", False):
        return "off"
    if getattr(args, "backup", False):
        return "full"

    try:
        raw = _load_updates_cfg().get("pre_update_backup", "quick")
    except Exception as exc:
        logger.debug("Could not load config for pre-update backup: %s", exc)
        raw = "quick"

    if raw is True:
        return "full"
    if raw is False:
        return "off"
    mode = _BACKUP_MODE_ALIASES.get(str(raw).strip().lower())
    if mode is None:
        logger.warning("Unknown updates.pre_update_backup value %r — using 'quick'", raw)
        return "quick"
    return mode


def _verify_state_db_after_snapshot(snapshot_id: str) -> None:
    """Verify live state.db after the snapshot: a concurrent process (antivirus, killed
    gateway, Windows filter driver) can corrupt it and we'd otherwise exit 0 silently."""
    from hermes_cli.backup import _quick_snapshot_root, verify_sqlite_integrity
    from hermes_cli.config import get_hermes_home
    from persistence_assembly import profile_scope, store_location
    _src_path = store_location(profile_scope(home=get_hermes_home()))
    if _src_path is None or not _src_path.exists():
        return
    _integrity = verify_sqlite_integrity(
        _src_path, check_header=True, run_pragma=True, max_bytes=_PRE_UPDATE_SNAPSHOT_MAX_FILE_SIZE,
    )
    if _integrity.get("valid") is not False:  # None: unreadable now, re-checked after the update
        return
    print(f"  ⚠ state.db integrity check FAILED after snapshot: {_integrity.get('message', 'unknown error')}")
    _snap_state = _quick_snapshot_root(get_hermes_home()) / snapshot_id / "state.db"
    if not _snap_state.exists():
        print("  ⚠ Snapshot does not contain state.db (was skipped or too large).")
    elif (_snap_ok := verify_sqlite_integrity(_snap_state, check_header=True, run_pragma=True).get("valid")):
        print("  ✓ Snapshot copy is valid — continuing update.")
        print("    If state.db is lost after update it will be auto-restored.")
    elif _snap_ok is None:
        print("  ⚠ Snapshot copy could not be verified right now; it will not be auto-restored.")
    else:
        print("  ✗ Snapshot copy ALSO failed integrity — the source was already corrupted before the backup.")
    print()


def _run_quick_snapshots() -> Optional[str]:
    """Quick snapshot of the root home plus every sibling profile; returns the root snapshot id."""
    from hermes_cli.update_cmd import _record_update_step
    from hermes_cli.backup import create_quick_snapshot
    snapshot_id = create_quick_snapshot(
        label="pre-update", keep=_PRE_UPDATE_SNAPSHOT_KEEP, max_file_size=_PRE_UPDATE_SNAPSHOT_MAX_FILE_SIZE,
    )
    if snapshot_id:
        _verify_state_db_after_snapshot(snapshot_id)
        print(f"◆ Pre-update snapshot: {snapshot_id}")

    # The code swap + fleet restart touch EVERY profile, so each gets the same snapshot
    # under its own state-snapshots/. Best-effort per profile.
    with _best_effort('Sibling profile snapshots failed: %s'):
        from hermes_cli.backup import create_pre_update_snapshots_all_profiles
        _sibling_snaps = create_pre_update_snapshots_all_profiles(
            keep=_PRE_UPDATE_SNAPSHOT_KEEP, max_file_size=_PRE_UPDATE_SNAPSHOT_MAX_FILE_SIZE,
        )
        if _sibling_snaps:
            print("◆ Sibling profile snapshot(s): " + ", ".join(sorted(_sibling_snaps)))
            _record_update_step(
                "sibling_profile_snapshots",
                True,
                ", ".join(f"{k}={v}" for k, v in sorted(_sibling_snaps.items())),
            )
            import hermes_cli.update_cmd_config as _cfg
            # The reader lives in update_cmd_config; write ITS module global, not ours.
            _cfg._LAST_SIBLING_SNAPSHOTS = _sibling_snaps
    return snapshot_id


_BACKUP_PROGRESS_SECONDS = 60.0


def _stdout_accepts_output() -> bool:
    """False when a print would block: the terminal is paused, or a pipe's reader stopped reading."""
    try:
        return bool(select.select([], [sys.stdout.fileno()], [], 0)[1])
    except (OSError, ValueError):  # no real descriptor, or Windows, which can only ask about sockets
        return True


@contextmanager
def _backup_progress():
    """Print how much a long full backup has written, once a minute.

    Desktop calls a remote update failed after six minutes without new output, and one large file
    can take longer than that. A backup that stops growing prints nothing, so it still times out.
    """
    from hermes_cli.backup_staging import active_staging_sizes
    from hermes_cli.sizefmt import format_bytes

    started, finished = _time.monotonic(), threading.Event()

    def report() -> None:
        seen: dict[Path, int] = {}
        while not finished.wait(_BACKUP_PROGRESS_SECONDS):
            sizes = active_staging_sizes()
            grew = any(size > seen.get(path, 0) for path, size in sizes.items())
            seen.update(sizes)
            if not grew or not _stdout_accepts_output():
                continue
            saved = sum(size for path, size in sizes.items() if path.name == "archive.partial")
            minutes, seconds = divmod(int(_time.monotonic() - started), 60)
            print(f"  … still backing up after {minutes}m {seconds:02d}s "
                  f"({format_bytes(saved)} saved so far)", flush=True)

    # health: allow HX012 -- reads only this process's staging sizes, no profile state
    reporter = threading.Thread(target=report, name="backup-progress", daemon=True)
    with suppress(RuntimeError):  # no thread to spare: the backup matters more than its progress
        reporter.start()
    try:
        yield
    finally:
        finished.set()
        if reporter.is_alive():
            reporter.join()


def _run_full_backup() -> None:
    """Zip HERMES_HOME under ``backups/`` (restorable via ``hermes import``). Never raises."""
    try:
        from hermes_cli.backup import create_pre_update_backup
    except Exception as exc:
        print(f"⚠ Pre-update backup: could not load backup module ({exc}); continuing update.")
        print()
        return

    try:
        _keep = _load_updates_cfg().get("backup_keep", 5)
    except Exception:
        _keep = 5

    print("◆ Creating pre-update backup...")
    t0 = _time.monotonic()
    try:
        with _backup_progress():
            out_path = create_pre_update_backup(keep=int(_keep))
    except Exception as exc:  # defensive — helper already swallows, but just in case
        print(f"  ⚠ Backup failed: {exc}")
        print("  Continuing with update.")
        print()
        return
    elapsed = _time.monotonic() - t0

    if out_path is None:
        print("  ⚠ Backup skipped (no files found or write failed); continuing update.")
        print()
        return

    try:
        size_bytes = out_path.stat().st_size
    except OSError:
        size_bytes = 0

    from hermes_cli.sizefmt import format_bytes
    # display_hermes_home so the user sees ~/.hermes/...
    try:
        from hermes_constants import get_hermes_home, display_hermes_home
        display_path = f"{display_hermes_home()}/{out_path.relative_to(get_hermes_home())}"
    except Exception:
        display_path = str(out_path)

    print(f"  Saved:    {display_path} ({format_bytes(size_bytes)}, {elapsed:.1f}s)")
    print(f"  Restore:  hermes import {out_path}")
    print("  Disable:  set updates.pre_update_backup: quick (or off) in config.yaml")
    print()


def _run_pre_update_backup(args) -> Optional[str]:
    """Run the pre-update backup; return the quick-snapshot id (None when off/failed). Never raises.

    ``off`` — nothing. ``quick`` (default) — snapshot of critical small files under
    ``state-snapshots/``, files over 1 GiB skipped so a bloated state.db can't stall the update.
    ``full`` — quick snapshot PLUS a zip of HERMES_HOME under ``backups/`` (``hermes import``).

    Explicit user opt-out is honored fully. See #34600.
    """
    mode = _resolve_pre_update_backup_mode(args)

    if mode == "off":
        if getattr(args, "no_backup", False):
            print("◆ Pre-update backup: skipped (--no-backup)")
            print()
        # Config-level off is silent: the user opted out.
        return None

    snapshot_id = None
    try:
        snapshot_id = _run_quick_snapshots()
    except Exception as exc:
        logger.warning("Pre-update snapshot failed: %s", exc)
        snapshot_detail = f" ({exc})"
    else:
        snapshot_detail = ""
    if not snapshot_id:
        # Best-effort by design (8ed599dc054: a broken backup never blocks the update), but a
        # swallowed failure is how a user discovers post-hoc that the receipt says
        # ``ok: false`` and nothing was there to restore (#114592). Say it on stdout, once,
        # before any code moves.
        print(f"  ⚠ Pre-update snapshot FAILED — no recovery point was saved{snapshot_detail}.")
        print("  Continuing with update (set updates.pre_update_backup: off to silence this).")
        print()

    if mode != "full":
        if snapshot_id:
            print()
        return snapshot_id

    _run_full_backup()
    return snapshot_id


_BYTECODE_COMPILE_SKIP_DIRS = frozenset({"tests", "evals", "venv", "node_modules"})


def _has_dirty_python_files(root: Path) -> bool:
    """True when local edits or an autostash pop left modified or untracked Python files."""
    from hermes_cli._subprocess_compat import windows_hide_flags

    try:
        result = subprocess.run(
            ["git", "status", "--porcelain", "-z", "--", "*.py"],
            cwd=root, stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=True,
            creationflags=windows_hide_flags())
    except (OSError, subprocess.SubprocessError):
        return True
    return bool(result.stdout)


def _changed_python_files(root: Path, recorded: str) -> list[Path] | None:
    """Use both sides of moves. Unknown history or interpreter means a full sweep."""
    from hermes_cli._early_recovery import is_object_id
    from hermes_cli._subprocess_compat import windows_hide_flags

    since = recorded.rpartition(":")[2]
    if not recorded.startswith(f"{sys.implementation.cache_tag}:git:") or not is_object_id(since):
        return None
    try:
        result = subprocess.run(
            ["git", "diff", "--name-only", "--no-renames", "-z", f"{since}^{{commit}}", "HEAD", "--", "*.py"],
            cwd=root, stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=True,
            creationflags=windows_hide_flags())
    except (OSError, subprocess.SubprocessError):
        return None
    return [root / path for path in os.fsdecode(result.stdout).split("\0") if path]


def _invalidate_changed_bytecode(root: Path, changes: list[Path]) -> list[str]:
    targets = []
    real_root = root.resolve()
    for path in changes:
        relative = path.relative_to(root)
        cache = path.parent / "__pycache__"
        if cache.resolve() != real_root / relative.parent / "__pycache__":
            continue  # Never remove files through a symlink introduced by the swap.
        if cache.is_dir():
            for entry in cache.iterdir():
                if entry.name.startswith(path.stem + ".") and entry.suffix == ".pyc":
                    entry.unlink()
            with suppress(OSError):
                cache.rmdir()
        top = relative.parts[0]
        if (not top.startswith(".") and top not in _BYTECODE_COMPILE_SKIP_DIRS
                and (len(relative.parts) == 1 or (root / top / "__init__.py").is_file())
                and not path.is_symlink() and path.is_file()):
            targets.append(str(path))
    return targets


def _compile_checkout_bytecode(root: Path, changed: list[str] | None = None) -> bool:
    """Precompile runtime Python modules in *root* with the active interpreter.

    ``_clear_bytecode_cache`` wipes ``__pycache__`` after a source swap, and
    ``update_completion.py`` runs with an ephemeral ``-X pycache_prefix`` that
    is deleted on exit. Compiling here warms source-adjacent ``__pycache__``
    for the selected runtime ABI before gateways and CLI children start.
    Skipped on Windows (matching ``pm.environment._should_compile_bytecode``)
    to avoid Defender AV overhead/locks on bulk ``.pyc`` writes. Best-effort.
    """
    if sys.platform == "win32":
        return False
    try:
        targets = changed if changed is not None else [
            str(entry)
            for entry in sorted(root.iterdir())
            if not entry.name.startswith(".") and not entry.is_symlink() and (
                (entry.is_file() and entry.suffix == ".py")
                or (entry.is_dir() and entry.name not in _BYTECODE_COMPILE_SKIP_DIRS
                    and (entry / "__init__.py").is_file())
            )
        ]
        if not targets:
            return False
        result = subprocess.run(
            [sys.executable, "-I", "-m", "compileall", "-f", "-qq", "-j", "1" if len(targets) < 8 else "0", *targets],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def _refresh_checkout_bytecode(root: Path) -> None:
    from hermes_cli.main_web_build import (
        _bytecode_fingerprint, _prune_dropped_directories, _recorded_bytecode_fingerprint,
    )
    from hermes_cli.update_cmd import _m

    recorded = _recorded_bytecode_fingerprint(root)
    current = _bytecode_fingerprint(root)
    dirty = _has_dirty_python_files(root) if current else True
    if current and recorded == current and not dirty:
        return
    changes = _changed_python_files(root, recorded) if current and not dirty else None
    targets = None
    if changes is None:
        removed = _m()._clear_bytecode_cache(root)
        if removed:
            print(f"  ✓ Cleared {removed} stale __pycache__ director{'y' if removed == 1 else 'ies'}")
    else:
        targets = _invalidate_changed_bytecode(root, changes)
    if pruned := _prune_dropped_directories(root, recorded):
        print(f"  ✓ Removed {pruned} director{'y' if pruned == 1 else 'ies'} the new version no longer has")
    _m()._record_bytecode_fingerprint()
    if _compile_checkout_bytecode(root, targets):
        print("  ✓ Precompiled checkout bytecode")


def _sweep_bytecode_after_update(branch: str) -> None:
    """Clear stale ``__pycache__`` (else gateway restart ImportErrors on names absent from old
    bytecode), re-stamp the fingerprint, precompile checkout bytecode, refresh bootstrap scripts.

    Never fails the committed update: a failed sweep is a ``bytecode_sweep`` follow-up and the
    fingerprint stays un-stamped, so the launch-time sweep (fingerprint mismatch) retries it.
    """
    from hermes_cli.update_cmd import _m
    from hermes_cli.update_receipt import record_followup
    try:
        _refresh_checkout_bytecode(_m().PROJECT_ROOT)
    except Exception as exc:  # health: allow BLE001 -- owed to the next launch's fingerprint sweep
        record_followup("bytecode_sweep", str(exc) or type(exc).__name__)
    try:
        _m()._refresh_bootstrap_cache_scripts(branch)
    except Exception as exc:  # health: allow BLE001 -- refreshed again by the next update
        record_followup("bootstrap_scripts", str(exc) or type(exc).__name__,
                        retry="the next `hermes update` refreshes them")


def _profile_skill_sync_status(r) -> str:
    if r and r.get("skipped_opt_out"):
        return "opted out (--no-skills)"
    if not r:
        return "sync failed"
    parts = []
    for key, fmt in (("copied", "+{} new"), ("updated", "↑{} updated"), ("user_modified", "~{} user-modified")):
        count = len(r.get(key, []))
        if count:
            parts.append(fmt.format(count))
    return ", ".join(parts) if parts else "up to date"


def _sync_profiles_after_update() -> None:
    """Best-effort per-profile syncs: bundled skills, ``.env`` backfill."""
    from agent.runtime_scope import bind_profile_scope
    from hermes_constants import get_hermes_home

    active = get_hermes_home().resolve()
    active_synced = False
    with _best_effort('Skills sync during update failed: %s'):
        print()
        print("→ Syncing bundled skills...")
        _print_bundled_skills_sync_report()
        active_synced = True

    with _best_effort("Profile enumeration failed: %s"):
        from hermes_cli.profiles import list_profiles
        from tools.skills_sync import sync_skills

        for profile in list_profiles(lazy_skill_count=True):
            if active_synced and profile.path.resolve() == active:
                continue
            try:
                with bind_profile_scope(profile.path, hydrate_secrets=False):
                    print(f"  {profile.name}: {_profile_skill_sync_status(sync_skills(quiet=True))}")
            except Exception as exc:
                logger.debug("Skill sync failed for %s", profile.name, exc_info=True)
                print(f"  {profile.name}: error ({exc})")

    # Seed the placeholder .env into any named profile lacking one (never a copy of the default's).
    with suppress(Exception):
        # See #44792.
        from hermes_cli.profiles import backfill_profile_envs
        backfilled = backfill_profile_envs(quiet=True)
        if backfilled:
            print()
            print(f"→ Seeded .env for {len(backfilled)} profile(s) (empty placeholder): {', '.join(backfilled)}")


def _refresh_cua_driver_after_update() -> None:
    """Reconcile an installed optional package, never a user-selected external binary."""
    import pm

    if not _load_updates_cfg().get("refresh_cua_driver", True):
        return
    if os.environ.get("HERMES_CUA_DRIVER_CMD", "").strip():
        return
    if pm.installed_package("cua-driver", allow_outdated=True) is None:
        return
    if sys.platform == "win32":
        # The scheduled task targets a versioned binary. Selecting a new pin
        # without re-registering leaves it stale; registration requires UAC.
        print("\n→ Windows cua-driver refresh deferred (autostart registration requires UAC).")
        print("  Run `hermes computer-use install --upgrade` in an interactive terminal.")
        return
    print("\n→ Preparing pinned cua-driver (Computer Use)...")
    if sys.platform == "darwin":
        # PM preserves the signed app; setup validates and registers its new path
        # with LaunchServices. This path never requests permissions or elevation.
        from hermes_cli.tools_config_cua import install_cua_driver
        install_cua_driver(show_installer_progress=False)
    else:
        pm.ensure("cua-driver", explicit=True, verify=False)


def _install_default_tools_after_update() -> None:
    """Give the install its optional default tools: the PM defaults (Chromium,
    cua-driver). browser_exec's engine (browser-harness) is a venv dependency.

    Runs at the end of both the installers (via the source completion) and
    ``hermes update``: a source update re-syncs only the venv, so a tool that became
    a default after this install was created would never arrive otherwise. Declined
    packages stay declined (pm/defaults.py). A failed download warns and never fails.
    """
    import pm
    from pm.defaults import default_packages
    from pm.install import lazy_installs_allowed, sealed
    from pm.lock import Lockfile
    from pm.paths import lockfile_path

    # Sealed payloads ship their tools; the lazy-install policy (config or the
    # Docker/test bridge) means the user asked Hermes not to fetch on its own.
    if sealed() or not lazy_installs_allowed():
        return
    from pm.client import one_worker

    with one_worker():
        for name in default_packages(Lockfile(lockfile_path()).names()):
            if pm.installed_package(name, require_owner=True) is not None:
                continue
            # Another checkout may own this pin. Claim it before its owner upgrades and GC runs.
            if pm.installed_package(name) is None:
                print(f"\n→ Installing {name} (default tool; opt out with `hermes pm install --without {name}`)...")
            try:
                pm.ensure(name, explicit=True, verify=False)
            except (pm.InstallError, OSError) as exc:
                print(f"  ⚠ {name} was not installed: {exc}")
                print(f"    Retry with: hermes pm install {name}")


def _print_checkpoint_footprint_notice() -> None:
    """Surface a GB-scale /rollback store the user may not know is on (see the helper's docstring)."""
    from agent.checkpoints.maintenance import checkpoint_footprint_notice
    notice = checkpoint_footprint_notice()
    if notice:
        print(f"\n\033[1;33mℹ  {notice}\033[0m")


def _print_post_update_notices_and_self_heals() -> None:
    """Best-effort notices (FTS optimize, curator) and self-heals (FHS PATH, ACP launcher,
    Windows bin launchers, cua-driver refresh) that run after the summary."""
    from hermes_cli.update_cmd import _m, _print_curator_first_run_notice, _print_curator_recent_run_notice
    from hermes_cli import _launchers

    def _migrate_windows_bin_path() -> None:
        # Windows launchers into the managed bin dir: in-checkout launchers were swept by the
        # autostash (--include-untracked) and updates never run install.ps1. No-op on POSIX.
        from hermes_cli._install_repair import migrate_windows_bin_path
        migrate_windows_bin_path(_m().PROJECT_ROOT)

    for message, step in (
        # v23 FTS layout is opt-in (existing indexes untouched); surface the command here.
        ('FTS optimize notice failed: %s', _print_fts_optimize_available_notice),
        ('Curator first-run notice failed: %s', _print_curator_first_run_notice),
        ('Curator recent-run notice failed: %s', _print_curator_recent_run_notice),
        ('FHS PATH guard check failed: %s', _ensure_fhs_path_guard),
        ('CLI launcher exposure failed: %s', lambda: _launchers.expose_cli(_m().PROJECT_ROOT)),
        ('Windows bin launcher migration failed: %s', _migrate_windows_bin_path),
        ('cua-driver refresh failed: %s', _refresh_cua_driver_after_update),
        ('Default PM tool install failed: %s', _install_default_tools_after_update),
        ('Checkpoint footprint notice failed: %s', _print_checkpoint_footprint_notice),
        # Legacy HERMES_NEMO_RELAY_ATIF_*/ATOF_* vars produce no traces since the Relay cutover;
        # generate each profile's relay-plugins.toml instead of leaving exports silently dead.
        ('Relay exporter migration failed: %s', _migrate_relay_exporter_env),
    ):
        with _best_effort(message):
            step()


def _migrate_relay_exporter_env() -> None:
    from hermes_cli.relay_plugin_migrate import run_relay_migration_after_update
    run_relay_migration_after_update()


def _run_post_update_maintenance(
    *, assume_yes, gateway_mode, pre_update_snapshot_id, had_desktop_app_before_update,
    pre_update_version, completion_message=None, followups=None, plugins_ready=False, version_tags_fetched=False,
) -> bool:
    """Post-build housekeeping and completion, returning the SQLite runtime verdict.

    Ancillary repairs and notices are best-effort. The profile sync and the config migration run
    after a failed build too and never fail the committed update. A config-migration failure is
    printed as ``⚠``, recorded as a receipt follow-up and appended to ``followups`` so the tail
    stays owed. Profile sync is best-effort per profile (``_sync_profiles_after_update`` prints
    that profile's error and carries on); only a sync that escapes the step is owed. An unsafe
    runtime withholds success (and is reported) but is not tail work.
    """
    from hermes_cli.update_receipt import record_followup

    def owed_step(name, run):
        try:
            run()
        except (Exception, SystemExit) as exc:  # health: allow BLE001 -- the code is committed; retry later
            reason = str(exc) or type(exc).__name__
            record_followup(name, reason)
            if followups is not None:
                followups.append((name, reason))

    from hermes_cli.update_cmd import _check_and_apply_config_migration, _m
    from hermes_cli.update_windows_acl import repair_windows_home_acl
    owed_step("windows_home_acl", repair_windows_home_acl)
    # macOS TCC: Desktop bundles are re-signed each update, so old grants can go stale
    # (toggle ON, yet macOS re-prompts with no Allow button). Tell users how to re-grant.
    # With the post-#73681 identifier-pinned DR, new grants survive rebuilds — but a grant made to a pre-fix
    # binary stays stale: the System Settings toggle shows ON while macOS re-prompts on every capture, and
    # the modern prompt has no Allow button, so users loop. One line of guidance after update tells affected
    # users how to complete the one-time re-grant.
    if sys.platform == "darwin" and had_desktop_app_before_update:
        print()
        print(
            "  ℹ macOS: if Hermes re-prompts for permissions you already "
            "granted (toggle shows ON), the stored grant is stale — run "
            "`tccutil reset ScreenCapture com.nousresearch.hermes` (repeat "
            "per affected service), toggle it ON in System Settings, then "
            "fully quit & relaunch once."
        )

    # macOS TCC interpreter anchor; boot-gated — a failed probe leaves the venv untouched.
    try:
        # See #95596.
        from hermes_cli.macos_tcc_anchor import ensure_tcc_anchor
        ensure_tcc_anchor()
    except Exception:
        logger.debug("macOS TCC anchor refresh skipped", exc_info=True)

    # state.db integrity guard for root home AND every profile; restore from own snapshot.
    with _best_effort('Post-update state.db integrity check failed: %s'):
        _verify_and_restore_state_dbs_post_update(pre_update_snapshot_id)

    # Both shallow history and missing tags can hide the release identity.
    # Refresh them before the completion line and install stamp read it.
    try:
        from hermes_cli.gitlock import fetch_full_commit_graph
        from hermes_cli.update_cmd import _no_prompt_git_kwargs
        if fetch_full_commit_graph(Path(_m().PROJECT_ROOT), tags_current=version_tags_fetched,
                                   **_no_prompt_git_kwargs()):
            print("  ✓ Fetched release history (commits only) for version identity")
    except (OSError, subprocess.SubprocessError) as exc:
        detail = (getattr(exc, "stderr", None) or str(exc)).strip().splitlines()[-1:] or [type(exc).__name__]
        print(f"  ⚠ Could not refresh release history ({detail[0]}); the version label may be stale or unknown until the next update")
    # Keeps every later version lookup off a full history walk; detached, so it never delays this run.
    with _best_effort('Commit-graph refresh failed to start: %s'):
        from hermes_cli.git_commit_graph import spawn_commit_graph_refresh
        spawn_commit_graph_refresh(Path(_m().PROJECT_ROOT))

    # Seed the model-catalog cache from the checkout instead of a bot-gated, flaky fetch.
    with _best_effort('Model catalog seed during update failed: %s'):
        from hermes_cli.model_catalog import seed_cache_from_checkout
        if seed_cache_from_checkout(_m().PROJECT_ROOT):
            print("  ✓ Model catalog cache refreshed from checkout")

    # Drop the cached live plugin catalog under every profile: the checkout is shared, so a
    # pre-update snapshot must not out-vote the pins/entries this update just installed for the
    # rest of the cache TTL (#119340).
    if not plugins_ready:
        with _best_effort('Live plugin catalog cache invalidation failed: %s'):
            _invalidate_live_plugin_catalog_caches()
    # New catalog pins are not applied by this update: name them per profile and re-arm each
    # profile's plugin check so its gateway applies them next tick (unless plugins.auto_apply is off).
    with _best_effort('Plugin catalog update notice failed: %s'):
        _report_catalog_plugin_updates()

    owed_step("profile_sync", _sync_profiles_after_update)

    owed_step("config_migration", lambda: _check_and_apply_config_migration(
        assume_yes=assume_yes, gateway_mode=gateway_mode, pre_update_snapshot_id=pre_update_snapshot_id,
    ))
    # Catalog plugins marked ``default: true`` that a profile never had: a fresh install's home, or a
    # default added since the last update. A failed fetch is retried from a later boot, so nothing is owed.
    if not plugins_ready:
        with _best_effort('Default plugin install failed: %s'):
            from hermes_cli.default_plugins import install_and_record
            install_and_record()

    print()
    update_complete = _print_verified_update_completion(completion_message or _update_complete_message(pre_update_version))
    # A multi-profile host whose gateway came back standalone on a guard says so here too — the
    # update summary is the one line operators read (the boot log under s6 is not).
    with suppress(Exception):
        from hermes_cli.gateway_multiplex_mode import consume_rewritten_notice, recorded_standalone_warning_lines
        for line in [*consume_rewritten_notice(), *recorded_standalone_warning_lines()]:
            print(line)

    with _best_effort('Post-update notices failed: %s'):
        _print_post_update_notices_and_self_heals()
    # A non-✓ completion message (parked local changes) withholds success on its own; only a
    # ✓ message that still came back False is the SQLite verdict.
    if not update_complete and (completion_message or "✓").startswith("✓"):
        record_followup("sqlite_runtime", "the selected Python links an unsafe SQLite runtime",
                        retry="run the installer again")
    return update_complete
