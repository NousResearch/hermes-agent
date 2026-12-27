"""What a checkpoint take vouches for, whether its objects read back, and what a safe restore reports."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

# How ``_run_git`` reports a timeout, so a slow check is never read as a damaged store.
GIT_TIMED_OUT = "git timed out after"

# git translates its "error:"/"fatal:" prefixes ("Fehler:"), and reports an empty or hash-mismatched
# object only through such a line while exiting 0 (2.43, 2.47), so the check reads git's C messages.
_C_MESSAGES = {"LC_ALL": "C", "LANGUAGE": ""}


@dataclass(frozen=True)
class Take:
    """What one take left at the project's ref.

    ``commit`` holds the working tree as staged: the new commit, or the ref tip when nothing changed
    since it. None when the take could not establish that, and ``error`` then says which step failed
    (a git error, a skipped oversized directory) so a refused rollback can tell the user what to fix.
    ``created`` is True only for a new commit, and ``parent`` is then the tip it replaced (None for a
    project's first snapshot): what a refused rollback puts back, and the one commit whose objects
    the undo check may skip.
    """

    commit: Optional[str] = None
    created: bool = False
    error: Optional[str] = None
    parent: Optional[str] = None


@dataclass(frozen=True)
class Unreadable:
    """Why a snapshot's objects could not be shown to read back whole."""

    why: str
    timed_out: bool = False


def unreadable_objects(run_git: Callable, store: Path, cwd: str, revs: list[str],
                       timeout: int) -> Optional[Unreadable]:
    """None when every object ``revs`` reach (``^R`` excludes what R reaches) reads back whole.

    ``--verify-objects`` reads and hashes each object: an existence check passes a truncated or
    corrupt blob that ``add -A`` keeps without reading. Only git's error and fatal lines describe the
    store; other stderr (GIT_TRACE output, a wrapper's notice) does not.
    """
    ok, _out, err = run_git(["rev-list", "--objects", "--no-walk", "--quiet", "--verify-objects", *revs],
                            store, cwd, timeout=timeout, extra_env=_C_MESSAGES)
    if err.startswith(GIT_TIMED_OUT):
        return Unreadable(f"checking the snapshot took longer than {timeout}s; the checkpoint store is "
                          "not known to be damaged, so try again", timed_out=True)
    damage = [line for line in err.splitlines() if line.startswith(("error:", "fatal:"))]
    if damage:
        return Unreadable("the checkpoint store is damaged: " + "; ".join(damage))
    if not ok:
        return Unreadable(f"could not check the snapshot: {err or 'git rev-list --verify-objects failed'}")
    return None


def undo_gap(run_git: Callable, store: Path, cwd: str, undo: Take, tip: Optional[str],
             tip_bad: Optional[Unreadable], timeout: int) -> Optional[str]:
    """Why ``undo`` cannot bring the current files back byte-for-byte, or None when it can.

    A readable commit can still name a lost tree, an unchanged take can report the tip without
    reading every subtree, and ``add -A`` keeps an existing object without reading it, so every
    object is read back. ``tip`` was read back before the lock (verdict ``tip_bad``): when it is the
    undo itself that verdict stands; when it read back whole and is the undo's direct parent, only
    what is new since it is read. Otherwise the undo alone: ``U ^R`` walks every commit R does not
    reach (git ignores --no-walk then), so a checkpoint another session added or a trimmed history
    would be read too, and damage only they hold would refuse a whole undo.
    """
    if undo.commit is None:
        return undo.error or "no snapshot was taken"
    if tip and undo.commit == tip:
        return tip_bad.why if tip_bad else None
    since = [f"^{tip}"] if tip and not tip_bad and undo.created and undo.parent == tip else []
    bad = unreadable_objects(run_git, store, cwd, [undo.commit, *since], timeout)
    return bad.why if bad else None


def safe_restore_report(restored: list[str], skipped: list[str], kept_oversize: list[str],
                        failed_deletes: list[str]) -> dict:
    """A safe restore's file lists. Only what was acted on counts as restored: a kept oversize path
    or a failed unlink left the file in place, and reporting either as restored is how that data
    loss stayed silent (the user was told "Restored" for a file that had just been unlinked)."""
    not_restored = set(kept_oversize) | set(failed_deletes)
    report = {"restored_files": [rel for rel in restored if rel not in not_restored],
              "skipped_user_edits": skipped, "skipped_oversize": kept_oversize}
    if failed_deletes:
        report["failed_deletes"] = failed_deletes
    return report
