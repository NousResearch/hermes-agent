"""What a checkpoint take vouches for and what a safe restore reports."""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Take:
    """What one take left at the project's ref.

    ``commit`` holds the working tree as staged: the new commit, or the ref tip when nothing changed
    since it. None when the take could not establish that, and ``error`` then says which step failed
    (a git error, a skipped oversized directory) so a refused rollback can tell the user what to fix.
    ``created`` is True only for a new commit.
    """

    commit: Optional[str] = None
    created: bool = False
    error: Optional[str] = None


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
