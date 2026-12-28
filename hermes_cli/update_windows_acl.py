"""``hermes update``'s owed ``windows_home_acl`` step: after an elevated update, give the same
user back access to the home tree that run may have left Administrators-only (#139870, #134889 W8).
Split from ``update_cmd_maint.py``.

The repair is a whole-home grant, and on a large home it is minutes to half an hour of work
(#143124). It runs inside the update's completion tail, which every later launch re-enters while
the tail is owed — so a repair that never finishes used to hold the gateway hostage. It therefore
runs under a wall-clock budget: what it grants stands (the ACE is idempotent), and a repair that
cannot finish stops and says so instead of keeping the machine unable to start.

The budget is spent first on the named paths a non-elevated Hermes opens to start
(:data:`STARTUP_PATHS`), then on the rest. The step succeeds only when every named path got its
grant; otherwise it stays owed and names them. A deferral after the named paths is recorded against
the update it belongs to (its receipt's ``update_id``), so a sibling step's failure re-running the
tail does not pay the budget again for the same update; the next ``hermes update`` resumes it.
"""
import contextlib
import logging
import os
import sys
import time
import uuid
from pathlib import Path

logger = logging.getLogger("hermes_cli.update_cmd")

#: How long the post-update tail may spend on the repair before it defers the rest. The tail sits
#: between the update and the gateway restart, so it gets a window rather than the whole job.
REPAIR_BUDGET_SECONDS = 10 * 60

#: Mirrors ``hermes_dir_acl._TREE_GRANT_PROGRESS_EVERY`` for the start line only.
_PROGRESS_EVERY = 10_000

#: What a non-elevated Hermes opens to start, under the home, granted before the bulk walk: the home,
#: config and credentials, the state DB with its WAL, the gateway's pid/state files and the lock
#: startup reserves (this home's and each served profile's, opened read/write), the session
#: index, the token locks (each lock file in it), the logs it appends to, cron's jobs, memory (MEMORY.md,
#: USER.md and their locks), and the
#: service launchers. ``"dir/*"`` is every entry directly in ``dir``.
STARTUP_PATHS = (
    "", "config.yaml", ".env", "auth.json", "state.db", "state.db-wal", "state.db-shm",
    "gateway.pid", "gateway_state.json", "gateway.lock", "profiles/*/gateway.lock",
    "sessions", "sessions/sessions.json",
    "gateway-locks", "gateway-locks/*", "logs", "logs/agent.log", "logs/errors.log", "logs/gateway.log",
    "cron", "cron/jobs.json", "memories", "memories/*", "gateway-service", "gateway-service/*",
)


def _say(message: str) -> None:
    """Progress is best effort: a closed or broken stderr must never abort the repair."""
    with contextlib.suppress(OSError, ValueError):
        print(message, file=sys.stderr, flush=True)


def _deferral_record() -> tuple[Path, str] | None:
    """``(record path, update id)`` for the pending source-update tail: the id is bound to that
    obligation the first time the step runs for it (the update's receipt id, or a fresh one for a
    receiptless source change), kept by tail retries and child recovery, replaced when a new
    update's receipt runs the tail, and cleared with it (``venv_sync.clear_completion``). None
    without a pending tail."""
    try:
        from hermes_cli import update_receipt
        from hermes_cli._startup_fast import project_root_str
        from hermes_cli.venv_sync import acl_repair_paths, completion_pending_path

        root = Path(project_root_str())
        if not completion_pending_path(root).exists():
            return None
        id_path, record = acl_repair_paths(root)
        try:
            update_id = id_path.read_text(encoding="ascii").strip()
        except FileNotFoundError:
            update_id = ""
        current = update_receipt.current_correlation_id()
        if not update_id or (current and current != update_id):  # first run, or a new update's tail
            update_id = current or uuid.uuid4().hex
            id_path.write_text(update_id, encoding="ascii")
    except (ImportError, OSError, UnicodeError):
        return None
    return record, update_id


def repair_windows_home_acl(*, elevated: bool | None = None, budget_s: float | None = None,
                            elevation_type: int | None = None) -> None:
    """Restore access for the filtered UAC token after an elevated update.

    An elevated process can create home-tree entries whose DACL only grants
    Administrators and SYSTEM.  Administrators is deny-only in the normal UAC
    token, so grant the actual user SID explicitly on every entry under the home.

    The walk never descends into or grants through a junction, symlink or hard link
    (``hermes_dir_acl.grant_tree_user_access``): ``icacls /T`` follows junctions, so a
    same-user junction inside the home would have turned the elevated grant into full
    control of e.g. ``C:\\Program Files\\X``.

    *elevated* is the host fact (default: probed; False on every host but an elevated Windows one).
    *elevation_type* is the token's ``TokenElevationType`` (default: probed). A Default token (UAC
    off, or the built-in Administrator) has no filtered twin, so nothing an elevated run wrote is
    out of this user's reach and the repair is skipped (maintainer ruling on #143124); a Full token,
    a UAC-elevated session with a filtered twin, keeps it.
    *budget_s* bounds the whole repair (default :data:`REPAIR_BUDGET_SECONDS`; ``0`` or less runs it
    unbounded). A budget that runs out after every named startup path got its grant is not a
    failure: the grants already written stay, the step says it stopped, and the tail completes so
    the next launch is not made to repeat the same half-hour. A named path left ungranted keeps the
    step owed.
    """
    from hermes_dir_acl import (NAMED_PATH_NOT_GRANTED, TOKEN_ELEVATION_TYPE_DEFAULT, AclGrantDeferred,
                                grant_tree_user_access,
                                process_elevation_type, process_is_elevated)
    if not (process_is_elevated() if elevated is None else elevated):
        # Only an elevated update leaves Administrators-only entries, and only an elevated token
        # can rewrite them; a recursive grant over the whole home on every update costs minutes.
        return
    if (process_elevation_type() if elevation_type is None else elevation_type) == TOKEN_ELEVATION_TYPE_DEFAULT:
        return  # no filtered token exists on this host, so no entry is out of its reach
    from hermes_cli.update_stage import publish_stage
    from hermes_constants import get_hermes_home

    record = _deferral_record()
    if record is not None:
        with contextlib.suppress(OSError):
            if record[0].read_text(encoding="ascii").strip() == record[1]:
                _say("  ⏭ Windows ACL repair already used its budget for this update; the next "
                     "`hermes update` resumes it")
                return
    publish_stage("Restoring your access to the Hermes folder")  # else the UI shows the last build stage

    home = get_hermes_home()
    budget = REPAIR_BUDGET_SECONDS if budget_s is None else budget_s
    deadline = None if budget <= 0 else time.monotonic() + budget
    window = f"{budget / 60:.0f} min" if budget >= 60 else f"{budget:.1f}s"
    if deadline is not None:
        # The count is only known after the walk, so the start line promises a window, not a size:
        # the point is that silence is now explained and bounded.
        _say(f"  ⏳ Windows ACL repair: restoring your user access under {home} "
             f"(up to {window}, progress every {_PROGRESS_EVERY:,} entries; `hermes update` re-runs it)")

    def progress(granted: int, skipped: list, failed: list) -> None:
        _say(f"     {granted:,} granted, {len(skipped):,} links skipped, {len(failed):,} failed ...")

    try:
        # The home itself is the operator's choice and may be a link: pin its real directory and walk
        # below it (links beneath are still never followed).
        granted, skipped, failed = grant_tree_user_access(
            home, pin_root=True, elevated=True, deadline=deadline, progress=progress, first=STARTUP_PATHS)
    except AclGrantDeferred as deferred:
        _deferred(Path(os.path.realpath(home)), deferred, window, record)
        return
    if failed and not granted:
        path, reason = failed[0]
        raise RuntimeError(f"could not restore user access to {home}: {path}: {reason}")
    if not granted:
        # Nothing took (the root itself was skipped or unreadable): the step stays owed, never a
        # silent success that leaves stranded state stranded.
        why = f"{skipped[0]} is a junction, symlink or hard link" if skipped else "nothing was walkable"
        raise RuntimeError(f"could not restore user access to {home}: nothing was repaired ({why})")
    _require_named([p for p, reason in failed if reason == NAMED_PATH_NOT_GRANTED], window=None)
    if record is not None:
        with contextlib.suppress(OSError):
            record[0].unlink()
    _say(f"  ✅ Windows ACL repair: {granted:,} entries under {home}")
    if failed:
        # Like icacls /C: keep going, report the first few; the step stays owed only when nothing took.
        logger.warning("Restoring user access under %s failed for %d entr%s, e.g. %s: %s", home, len(failed),
                       "y" if len(failed) == 1 else "ies", failed[0][0], failed[0][1])


def _require_named(left: list[Path], *, window: str | None) -> None:
    """Fail the step (it stays owed) when a named startup path did not get its grant."""
    from hermes_dir_acl import unusable_dir_remedy

    if not left:
        return
    shown = ", ".join(str(p) for p in left[:5]) + (" ..." if len(left) > 5 else "")
    when = f"stopped at its {window} budget" if window else "finished"
    _say(f"  ✗ Windows ACL repair {when} without granting {len(left):,} path"
         f"{'' if len(left) == 1 else 's'} Hermes needs to start: {shown}")
    raise RuntimeError(f"a non-elevated Hermes may not be able to use {left[0]}; {unusable_dir_remedy(left[0])}")


def _deferred(home: Path, deferred, window: str, record: tuple[Path, str] | None) -> None:
    """The budget ran out. Every named startup path granted: the rest waits for the next update
    (recorded for this one). Otherwise the step fails and stays owed, naming them."""
    _require_named(deferred.essentials, window=window)
    # No `icacls /T` advice here: /T follows junctions, the reason this walk exists. A path the
    # repair did not reach and an unelevated Hermes cannot use is named, with its fix, when hit.
    _say(f"  ⚠ Windows ACL repair stopped at its {window} budget after {deferred.granted:,} entries; "
         f"what Hermes needs to start has its grant, the rest keeps its current ACLs until the next update.")
    if record is not None:
        with contextlib.suppress(OSError):
            record[0].write_text(record[1], encoding="ascii")
