"""Autostash handling for ``hermes update``: stash before the pull, restore/park/discard afterwards, warn about orphans.

Split out of ``update_cmd.py``; names are re-imported there so ``hermes_cli.update_cmd.<name>`` still resolves/monkeypatches.
Origin helpers are imported lazily per function (no cycle; test patches on the origin stay effective).
"""

import ast
import logging
import os
import re
from dataclasses import dataclass
import subprocess
from datetime import datetime, timedelta, timezone, UTC
from pathlib import Path
from typing import Optional

from hermes_cli.update_cmd_common import _record_stop

# Log-record parity with the origin module.
logger = logging.getLogger("hermes_cli.update_cmd")

#: Autostash subject contract: this prefix + UTC YYYYMMDD-HHMMSS stamp
#: (producer _stash_local_changes_if_needed, consumer _warn_orphaned_update_autostashes).
_AUTOSTASH_NAME_PREFIX = "hermes-update-autostash-"

#: Age past which a leftover autostash is called out. Younger entries are normal
#: (recent --keep-stash park); older ones are almost always forgotten.
# Entries younger than this are normal (a parked stash from : the desktop updater's --keep-stash run minutes
# ago); older ones are almost : always forgotten (#63717 problem 6: an orphan persisted 9+ days unnoticed).
_AUTOSTASH_WARN_AGE_DAYS = 7

_STASH_LEFT_IN_PLACE = "  The stash was left in place. You can remove it manually after checking the result."

#: This run's autostash until it is settled: (stash ref, stashed path count). Set when the
#: update stashes local patches; cleared when they are restored, discarded or parked because
#: the user asked for it, or once a failure verdict already named them. While it is set, no
#: outcome may claim the update completed (#122557).
_pending_autostash: Optional[tuple[str, int]] = None

#: Paths the restore left at the update's version — a conflicted path, or a merged path whose
#: change shares an import/reference group with one. Each entry is ``(path, why)``. Non-empty
#: switches the completion notice from "did NOT restore them" to what was actually left out.
_partial_restore_left_out: tuple[tuple[str, str], ...] = ()


def _git_quiet(git_cmd: list[str], args: list[str], cwd: Path, **kwargs):
    """``subprocess.run`` of a git command with captured output; None when git cannot run."""
    from hermes_cli.update_custody import run_git

    try:
        return run_git(git_cmd, args, cwd=cwd, capture_output=True, **kwargs)
    except (OSError, subprocess.SubprocessError):
        return None


def _intent_to_add_paths(porcelain_z: str) -> tuple[str, ...]:
    """Paths recorded with ``git add -N`` (intent-to-add), read from NUL-separated porcelain output.

    Such an entry carries the empty blob with zeroed stat data, so it is never "uptodate" and
    ``git stash push`` rejects the whole stash with ``Entry 'X' not uptodate. Cannot merge.`` - a dead
    end for the user, because that is the state an editor leaves behind when it shows a new file in
    diffs. Porcelain marks it ``" A"`` (in the worktree, absent from the index); a real staged add is
    ``"A "`` and an untracked file ``"??"``. Callers must pass ``--no-renames``: with rename detection
    on, an i-t-a path whose bytes match a deleted file is reported as `` R new\0old`` and never as
    ``" A"``, so it escapes promotion and the stash still fails.
    """
    return tuple(
        record[3:] for record in porcelain_z.split("\0")
        if len(record) > 3 and record[0] == " " and record[1] == "A"
    )


def _git_paths_z(git_cmd: list[str], args: list[str], cwd: Path):
    """NUL-separated path listing as a set, or None when git failed.

    Read as bytes: text mode turns a carriage return inside a filename into a newline, and the
    pathspec built from that name then matches nothing. surrogateescape keeps odd bytes.
    """
    result = _git_quiet(git_cmd, args, cwd)
    if result is None or result.returncode != 0:
        return None
    return {path for path in result.stdout.decode("utf-8", "surrogateescape").split("\0") if path}


def _reset_hard(git_cmd: list[str], cwd: Path) -> None:
    from hermes_cli.update_custody import run_git

    run_git(git_cmd, ["reset", "--hard", "HEAD"], cwd=cwd, capture_output=True)


def _print_nonempty(text: str, prefix: str = "") -> None:
    if text.strip():
        print(f"{prefix}{text.strip()}")


def _print_first_line(text: str) -> None:
    if text.strip():
        print(f"  {text.strip().splitlines()[0]}")


def _porcelain_records(porcelain_z: str) -> list[str]:
    """``status --porcelain -z`` records; a rename/copy's second (prefix-less) field is skipped."""
    fields, records = porcelain_z.split("\0"), []
    i = 0
    while i < len(fields):
        if len(fields[i]) > 3:
            records.append(fields[i])
            i += 1 if fields[i][0] not in "RC" else 2
        else:
            i += 1
    return records


def _target_tree_paths(git_cmd: list[str], cwd: Path, refs) -> Optional[tuple[set[str], set[str]]]:
    """Casefolded (files, directories) the update can write, unioned over every *ref* that resolves;
    None when no ref resolves or a tree cannot be read. Casefolded so a case-insensitive filesystem's
    ``Config.py`` vs ``config.py`` still counts as a collision (over-stashing is always safe)."""
    files: set[str] = set()
    read_any = False
    for ref in dict.fromkeys(refs):
        resolved = _git_quiet(git_cmd, ["rev-parse", "-q", "--verify", f"{ref}^{{tree}}"], cwd)
        if resolved is None:
            return None
        if resolved.returncode:
            continue  # e.g. no local branch of that name: it cannot be landed on
        paths = _git_paths_z(git_cmd, ["ls-tree", "-r", "--name-only", "-z", ref], cwd)
        if paths is None:
            return None
        files |= {p.casefold() for p in paths}
        read_any = True
    if not read_any:
        return None
    dirs = {p.rsplit("/", i)[0] for p in files for i in range(1, p.count("/") + 1)}
    return files, dirs


def _untracked_collides(entry: str, files: set[str], dirs: set[str]) -> bool:
    """Whether the update could write where the untracked *entry* (a ``dir/`` record or a file) sits."""
    path = entry.rstrip("/").casefold()
    if path in files or path in dirs:
        return True
    parts = path.split("/")
    return any("/".join(parts[:i]) in files for i in range(1, len(parts)))


@dataclass(frozen=True)
class _LocalChanges:
    """What ``git status`` shows, split by what the update has to move out of its way."""

    porcelain: str
    tracked: bool  # any modified/staged/deleted tracked path
    stash_untracked: tuple[str, ...]  # untracked entries the update could overwrite
    leave_untracked: tuple[str, ...]  # untracked entries no target touches: never moved

    @property
    def needs_moving(self) -> bool:
        return self.tracked or bool(self.stash_untracked)


def _scan_local_changes(git_cmd: list[str], cwd: Path, untracked_targets=()) -> Optional[_LocalChanges]:
    """Local changes, or None when the tree is clean. An untracked file the update cannot write over
    blocks no pull or checkout, so with *untracked_targets* (every ref the update may land on) only the
    colliding ones are moved; without targets, or when a target tree is unreadable, all of them are."""
    from hermes_cli.update_cmd_git import _git_run
    # Explicit mode: status.showUntrackedFiles=no would hide every untracked entry, and an empty
    # leave-set means the stash takes them all.
    status = _git_run(git_cmd, ["status", "--porcelain", "-z", "--no-renames", "--untracked-files=normal"], cwd, check=True)
    if not status.stdout.strip():
        return None
    records = _porcelain_records(status.stdout)
    untracked = [r[3:] for r in records if r.startswith("?? ")]
    trees = _target_tree_paths(git_cmd, cwd, untracked_targets) if untracked_targets and untracked else None
    collide = [u for u in untracked if trees is None or _untracked_collides(u, *trees)]
    return _LocalChanges(
        porcelain=status.stdout, tracked=len(untracked) < len(records),
        stash_untracked=tuple(collide), leave_untracked=tuple(u for u in untracked if u not in collide))


def _target_would_move_head(git_cmd: list[str], cwd: Path, target_ref: str) -> bool:
    """True unless *target_ref* is HEAD or an ancestor of it (nothing to pull). An unresolvable
    target answers True: the update fails on it later, and asking first is the safe side."""
    probe = _git_quiet(git_cmd, ["merge-base", "--is-ancestor", f"{target_ref}^{{commit}}", "HEAD"], cwd)
    return probe is None or probe.returncode != 0


def _literal(path: str, *magic: str) -> str:
    """Pathspec matching *path* byte-for-byte (relative to the checkout root git runs in)."""
    return f":({','.join(('literal', *magic))}){path}"


def _ask_keep_local_changes(changes: _LocalChanges) -> bool:
    """The restore question, asked BEFORE anything moves: keeping means stash and re-apply after the
    update; declining discards now, so no stash entry is ever left behind. Closed stdin keeps them."""
    print("→ Local changes detected:")
    for line in (f"  • tracked file edits: {'yes' if changes.tracked else 'none'}",
                 f"  • untracked files the update would overwrite: {len(changes.stash_untracked)}"):
        print(line)
    if changes.leave_untracked:
        print(f"  ({len(changes.leave_untracked)} other untracked entr"
              f"{'y stays' if len(changes.leave_untracked) == 1 else 'ies stay'} in place either way.)")
    print("Keep these changes after updating? [Y/n]  (n deletes them now)")
    try:
        response = input().strip().lower()
    except (EOFError, UnicodeDecodeError):
        response = ""
    return response not in {"n", "no"}


def _discard_local_changes_before_update(
        git_cmd: list[str], cwd: Path, changes: _LocalChanges, *, checkout_move=None) -> None:
    """Delete exactly what would have been stashed: tracked edits and the colliding untracked entries."""
    from hermes_cli.update_cmd_git import _git_run, _no_move
    from hermes_cli.update_receipt import record_step
    with (checkout_move or _no_move)(revert=True):  # every tracked change goes back to HEAD
        if changes.tracked:
            _git_run(git_cmd, ["reset", "--hard", "HEAD"], cwd, check=True)
        if changes.stash_untracked:
            _git_run(git_cmd, ["clean", "-f", "-d", "--", *(_literal(p) for p in changes.stash_untracked)],
                     cwd, check=True)
    print("→ Discarded local changes (you chose not to keep them).")
    record_step("local_changes_stash", True, "discarded before update (user declined keeping them)")


def _stash_local_changes_if_needed(
        git_cmd: list[str], cwd: Path, *, checkout_move=None, untracked_targets=(),
        ask_first: bool = False) -> Optional[str]:
    """Stash local changes before the update moves the checkout; the stash commit, or None when
    nothing needs moving. ``checkout_move`` binds the push (and its cleanup reset) to the paused
    gateways' tree gate; ``untracked_targets`` scopes untracked files (``_scan_local_changes``).
    ``ask_first`` asks whether to keep them; a "no" discards them instead of stashing (None)."""
    global _pending_autostash
    from hermes_cli.update_cmd_git import _git_run, _no_move
    _pending_autostash = None
    changes = _scan_local_changes(git_cmd, cwd, untracked_targets)
    if changes is None:
        return None
    if changes.leave_untracked:
        print(f"→ Leaving {len(changes.leave_untracked)} untracked entr"
              f"{'y' if len(changes.leave_untracked) == 1 else 'ies'} in place (the update does not touch them).")
    if not changes.needs_moving:
        return None
    if ask_first and not _ask_keep_local_changes(changes):
        _discard_local_changes_before_update(git_cmd, cwd, changes, checkout_move=checkout_move)
        return None
    status = subprocess.CompletedProcess([], 0, changes.porcelain, "")
    # Unmerged index entries (interrupted merge/rebase) make `git stash` fail with
    # "needs merge"; `git reset` drops only the index conflict state, not the tree.
    if _git_run(git_cmd, ["ls-files", "--unmerged"], cwd).stdout.strip():
        print("→ Clearing unmerged index entries from a previous conflict...")
        _git_quiet(git_cmd, ["reset"], cwd)

    # Intent-to-add entries are the other index state `git stash push` refuses (see
    # _intent_to_add_paths). Promoting them to real staged adds keeps their content and is lossless
    # for the user's work; after the restore they come back as staged additions, which is the closest
    # `git stash` can represent.
    intent_to_add = _intent_to_add_paths(status.stdout)
    if intent_to_add:
        print(f"→ Making {len(intent_to_add)} intent-to-add file(s) stashable...")
        add = _git_run(git_cmd, ["add", "--", *(_literal(p) for p in intent_to_add)], cwd)
        if add.returncode != 0:
            _print_nonempty(add.stderr)

    stash_name = datetime.now(UTC).strftime(f"{_AUTOSTASH_NAME_PREFIX}%Y%m%d-%H%M%S")
    print("→ Local changes detected — stashing before update...")
    prev_stash = _git_run(git_cmd, ["rev-parse", "--verify", "refs/stash"], cwd).stdout.strip()
    with (checkout_move or _no_move)(revert=True):  # push and reset put every tracked change back to HEAD
        stash_ref = _push_stash(git_cmd, cwd, stash_name, prev_stash, leave=changes.leave_untracked)
    _pending_autostash = (
        stash_ref, len(_porcelain_records(status.stdout)) - len(changes.leave_untracked))
    return stash_ref


def _tracked_names(git_cmd, cwd: Path) -> Optional[set[str]]:
    """Tracked paths that differ from HEAD, or None when git cannot say.

    ``merge --ff-only`` names these as "would be overwritten". Untracked files
    are a different error and stay out of this set. NUL-separated, so a quoted
    (non-ASCII, tab, backslash) name is the real path the guards below select.
    """
    return _git_paths_z(git_cmd, ["diff", "--name-only", "-z", "HEAD"], cwd)


def _stash_tracked_names(git_cmd, cwd: Path, ref: str) -> Optional[set[str]]:
    """Tracked paths stash commit *ref* changed in its worktree OR its index snapshot, or None
    when git cannot say. ``stash show`` lists only the worktree side, which misses a staged edit
    whose worktree copy matches HEAD."""
    worktree = _git_paths_z(git_cmd, ["diff", "--name-only", "-z", f"{ref}^1", ref], cwd)
    index = _git_paths_z(git_cmd, ["diff", "--name-only", "-z", f"{ref}^1", f"{ref}^2"], cwd)
    return None if worktree is None or index is None else worktree | index


def _pathspec(paths) -> list[str]:
    return ["--", *(_literal(path) for path in sorted(paths))]


def _park_tracked_leftover_for_ff(git_cmd, target_sha: str) -> str:
    """Save a tracked leftover that blocks ``merge --ff-only``, then clear the way to *target_sha*.

    ``git stash push`` can exit 0 ("Saved working directory and index state")
    and leave the path modified. HEAD is still an ancestor of the target, so
    that is not divergence. The bytes go into a new autostash first. Reset
    runs only when every path that is still dirty is in that stash; otherwise
    the worktree is left alone.

    A path still dirty after ``reset --hard`` differs from HEAD only by how git normalizes it (a
    blob committed with CRLF under ``eol=lf``: no checkout of HEAD makes it clean). The stash
    holds its bytes, so it takes the target's version, which the fast-forward would write anyway.

    Returns ``retry`` when nothing in the way of the fast-forward is left, ``untouched`` when
    nothing safe to clear was saved, ``reset`` when a reset ran and a path still could not be
    cleared.
    """
    from hermes_cli.update_cmd import _git_run, _m

    cwd = Path(_m().PROJECT_ROOT)
    dirty = _tracked_names(git_cmd, cwd)
    if not dirty:
        return "untouched"
    prev_probe = _git_run(git_cmd, ["rev-parse", "--verify", "refs/stash"])
    prev = (prev_probe.stdout or "").strip()
    name = datetime.now(UTC).strftime(f"{_AUTOSTASH_NAME_PREFIX}%Y%m%d-%H%M%S")
    try:
        # Tracked files only: untracked ones the first stash left on disk stay there, so this
        # stash never holds anything but the leftover (and dropping it below loses nothing).
        ref = _push_stash(git_cmd, cwd, name, prev, untracked=False)
    except subprocess.CalledProcessError:
        return "untouched"
    if not ref or ref == prev:
        return "untouched"
    still = _tracked_names(git_cmd, cwd)
    if still is None:
        return "untouched"
    if not still:
        _note_parked_leftover(git_cmd, cwd, ref, target_sha)
        return "retry"
    saved = _stash_tracked_names(git_cmd, cwd, ref)
    # A path still dirty and absent from the stash is not ours to delete.
    if saved is None or not still <= saved:
        short = ref[:12]
        print(f"→ Left the tracked leftover in place (stash {short} does not hold every dirty path).")
        return "untouched"
    # Path coverage alone is insufficient: a second writer can change the
    # same file after stash push saved its earlier bytes.
    pathspec = _pathspec(still)
    if (_git_run(git_cmd, ["diff", "--quiet", ref, *pathspec]).returncode != 0
            or _git_run(git_cmd, ["diff", "--cached", "--quiet", "HEAD", *pathspec]).returncode != 0):
        print("→ Tracked leftover changed after the stash; leaving newer edits untouched.")
        return "untouched"
    _reset_hard(git_cmd, cwd)
    phantom = _tracked_names(git_cmd, cwd)
    # A name in the stash is not enough: a save after the reset is not in it. Only bytes the
    # reset itself wrote may take the target's version.
    if phantom is None or (phantom and (
            not phantom <= saved
            or not all(_holds_checked_out_bytes(git_cmd, cwd, path) for path in phantom)
            or _git_run(git_cmd, ["checkout", target_sha, *_pathspec(phantom)]).returncode != 0)):
        short = ref[:12]
        print(f"→ Stashed a tracked leftover (stash {short}) but the worktree is still dirty.")
        return "reset"
    _note_parked_leftover(git_cmd, cwd, ref, target_sha, saved)
    return "retry"


def _holds_checked_out_bytes(git_cmd, cwd: Path, path: str) -> bool:
    """Whether *path* on disk is byte-for-byte what checking out HEAD writes there."""
    expected = _git_quiet(git_cmd, ["cat-file", "--filters", f"HEAD:{path}"], cwd)
    if expected is None or expected.returncode != 0:
        return False
    try:
        return (cwd / path).read_bytes() == expected.stdout
    except OSError:
        return False


def _note_parked_leftover(git_cmd, cwd: Path, ref: str, target_sha: str, saved=None) -> None:
    """Report the parked stash, or drop it when the target already carries every byte it holds."""
    from hermes_cli.update_cmd import _git_run

    paths = sorted(saved if saved is not None else (_stash_tracked_names(git_cmd, cwd, ref) or ()))
    selector = _resolve_stash_selector(git_cmd, cwd, ref) if paths else None
    pathspec = _pathspec(paths)
    # ``ref`` is the worktree snapshot; ``ref^2`` is the index, whose staged version is unique
    # unless HEAD (``ref^1``) or the target already holds it.
    if (selector is not None
            and _git_run(git_cmd, ["diff", "--quiet", ref, target_sha, *pathspec]).returncode == 0
            and any(_git_run(git_cmd, ["diff", "--quiet", f"{ref}^2", other, *pathspec]).returncode == 0
                    for other in (f"{ref}^1", target_sha))
            and _git_run(git_cmd, ["stash", "drop", selector]).returncode == 0):
        print(f"→ {', '.join(paths)} blocked the update; the new version has the same content, so it was replaced.")
        return
    short = ref[:12]
    print(f"→ Parked a tracked leftover that blocked the fast-forward (stash {short}).")
    print(f"  Your version is saved: `git -C {cwd} stash show -p {short}` shows it.")


def _push_stash(git_cmd: list[str], cwd: Path, stash_name: str, prev_stash: str, leave=(), *,
                untracked: bool = True) -> str:
    """``git stash push``; the stash commit. Raises when nothing was saved; resets tracked leftovers
    when a push saved everything but could not clean up. Untracked entries in *leave* stay on disk
    (an exclude pathspec: git never hashes them, which is what made a 55 GB stray dir take minutes)."""
    from hermes_cli.update_cmd_git import _git_run
    scope = ["--", ".", *(_literal(p, "exclude") for p in leave)] if leave else []
    push = _git_run(git_cmd, ["stash", "push", *(["--include-untracked"] if untracked else []),
                              "-m", stash_name, *scope], cwd)
    _print_nonempty(push.stdout)
    stash_probe = _git_run(git_cmd, ["rev-parse", "--verify", "refs/stash"], cwd)
    stash_ref = stash_probe.stdout.strip()
    stash_created = stash_probe.returncode == 0 and bool(stash_ref) and stash_ref != prev_stash
    if push.returncode != 0:
        if not stash_created:
            # No entry created: changes NOT saved — bail before touching HEAD.
            print("✗ Could not stash local changes — update aborted. Nothing was changed.")
            _print_first_line(push.stderr)
            if "Permission denied" in (push.stderr or ""):
                # Intent-to-add entries are promoted before the push, so an unreadable file is
                # what is left to name here (a key file another account owns, say).
                print("  Git cannot read the file named above. Give your user read access to it, or move it")
                print(f"  out of {cwd}, then re-run `hermes update`.")
            else:
                print("  Commit, stash, or clean up your local changes manually, then re-run `hermes update`.")
            raise subprocess.CalledProcessError(push.returncode, push.args, output=push.stdout, stderr=push.stderr)
        # Non-zero but entry created: push saved everything yet couldn't delete some untracked files
        # (e.g. root-owned dir). Not a failure — continue.
        _print_nonempty(push.stderr)
        print("  ⚠ Some untracked files could not be removed from the working tree (permission denied).")
        print("    They were still saved to the stash and were left in place — the update will continue.")
        # A partially-failed push also skips cleanup of TRACKED modifications; they'd break the following
        # pull. Safe to reset: all is in the stash.
        _reset_hard(git_cmd, cwd)
    return stash_ref


def _resolve_stash_selector(git_cmd: list[str], cwd: Path, stash_ref: str) -> Optional[str]:
    """Selector for the stash entry whose commit is *stash_ref*, as the bare index ``N``
    (git accepts it wherever ``stash@{N}`` is valid). Never ``stash@{N}`` itself: on native
    Windows the MSYS runtime strips the braces from git.exe's argv, so ``stash@{0}`` reaches git
    as ``stash@0`` and the drop fails (#87542)."""
    from hermes_cli.update_cmd_git import _git_run
    stash_list = _git_run(git_cmd, ["stash", "list", "--format=%gd %H"], cwd, check=True)
    for line in stash_list.stdout.splitlines():
        selector, _, commit = line.partition(" ")
        if commit.strip() == stash_ref:
            match = re.fullmatch(r"stash@\{(\d+)\}", selector.strip())
            return match.group(1) if match else selector.strip()
    return None


def _clear_pending_autostash() -> None:
    """Forget this run's unsettled autostash after it was already reported (#122557)."""
    global _pending_autostash
    _pending_autostash = None


def _unrestored_autostash_notice() -> Optional[str]:
    """What to tell the user while this run's autostash is unsettled (#122557), else ``None``.

    Used as the completion line (it is not a success line, so the update ends partial and
    exits non-zero) and printed by failure verdicts, which otherwise never name the stash.
    """
    if _pending_autostash is None:
        return None
    stash_ref, file_count = _pending_autostash
    if _partial_restore_left_out:
        listed = "\n".join(
            f"  • {path} ({why})" for path, why in _partial_restore_left_out[:10])
        return (f"⚠ hermes update restored your local changes except "
                f"{len(_partial_restore_left_out)} path(s) it left at the updated version "
                f"({file_count} were stashed).\n"
                f"{listed}\n"
                f"  Those paths hold the updated version; your edits are only in: {stash_ref}\n"
                f"  Recover one with: git show {stash_ref}:<path> > <path>.mine")
    return (f"⚠ hermes update stashed {file_count} local modification(s) and did NOT restore them.\n"
            f"  Stash ref: {stash_ref}\n"
            f"  Review with: git stash show --stat {stash_ref}\n"
            f"  Re-apply with: git stash show -p {stash_ref} | git apply --3way")


def _warn_orphaned_update_autostashes(git_cmd: list[str], cwd: Path) -> int:
    """Print a notice for update autostashes older than the warn threshold; return the count (0 on any git failure).

    Autostashes legitimately outlive a run (--keep-stash, failed restore) but nothing re-surfaces them.
    Deliberately NOT a GC: a stash may be the only copy of the user's work, so Hermes never drops one.

    Autostash entries legitimately outlive an update run (``--keep-stash`` parks them; a conflicted or
    failed restore preserves them for safety), but nothing ever re-surfaces them afterwards — they sit in
    ``git stash`` invisibly for weeks (#63717 problem 6). This prints a short notice naming the stale
    entries with recovery/cleanup guidance.
    """
    from hermes_cli.update_cmd_git import _git_run
    try:
        stash_list = _git_run(git_cmd, ["stash", "list", "--format=%gd %s"], cwd)
        if stash_list.returncode != 0:
            return 0
        cutoff = datetime.now(UTC) - timedelta(days=_AUTOSTASH_WARN_AGE_DAYS)
        stale: list[tuple[str, str]] = []
        for line in stash_list.stdout.splitlines():
            selector, _, subject = line.strip().partition(" ")
            pos = subject.find(_AUTOSTASH_NAME_PREFIX)
            if pos < 0:
                continue
            stamp = subject[pos + len(_AUTOSTASH_NAME_PREFIX):][:15]  # "YYYYMMDD-HHMMSS"
            try:
                stash_time = datetime.strptime(stamp, "%Y%m%d-%H%M%S").replace(tzinfo=UTC)
            except ValueError:
                continue  # age unknown — leave it alone rather than guess
            if stash_time < cutoff:
                stale.append((selector, stamp))
        if not stale:
            return 0
        print()
        print(
            f"⚠ {len(stale)} leftover update autostash entr"
            f"{'y is' if len(stale) == 1 else 'ies are'} more than "
            f"{_AUTOSTASH_WARN_AGE_DAYS} days old:"
        )
        for selector, stamp in stale:
            print(f"    {selector}  ({_AUTOSTASH_NAME_PREFIX}{stamp})")
        print("  These hold local changes stashed by earlier updates and never")
        print("  restored. Review with: git stash show -p <entry>")
        print("  Restore with: git stash apply <entry>   Discard with: git stash drop <entry>")
        return len(stale)
    except Exception as exc:
        logger.debug("Autostash age check failed: %s", exc)
        return 0


def _record_stash_disposition(outcome: str, stash_ref: str, detail: str = "", *, chosen: bool = False) -> None:
    """Note the autostash disposition in the update receipt so a parked stash is visible
    to automation reading receipts instead of stdout (#115363: an update that ended with
    local changes parked in the stash reported a bare success with no trace of them).
    A park the user did not ask for (``chosen``) keeps the stash unsettled (#122557)."""
    global _pending_autostash
    if outcome != "parked" or chosen:
        _pending_autostash = None
    from hermes_cli.update_receipt import record_step
    record_step(
        "local_changes_stash",
        outcome != "parked",
        f"{outcome}: {stash_ref}" + (f" ({detail})" if detail else ""),
    )


def _print_stash_cleanup_guidance(stash_ref: str, stash_selector: Optional[str] = None) -> None:
    print("  Check `git status` first so you don't accidentally reapply the same change twice.")
    print("  Find the saved entry with: git stash list --format='%gd %H %s'")
    if stash_selector:
        print(f"  Remove it with: git stash drop {stash_selector}")
    else:
        print(f"  Look for commit {stash_ref}, then drop it by index with: git stash drop <N>")


def _stash_apply_failed_only_on_existing_untracked(stderr: str) -> bool:
    """True when a ``git stash apply`` failure is ONLY about untracked files that already exist in the tree.

    Tail of the permission-denied class: push swept undeletable files into the stash but couldn't remove them;
    apply restores tracked changes, then refuses to overwrite those files and exits non-zero though nothing was lost.
    Any other error line (e.g. ``would be overwritten by merge``) means the tracked apply failed -> False.
    """
    saw_untracked_error = False
    for ln in (ln.strip() for ln in (stderr or "").splitlines() if ln.strip()):
        if "already exists, no checkout" in ln or "could not restore untracked files from stash" in ln:
            saw_untracked_error = True
        elif not ln.startswith(("warning:", "hint:")):
            return False
    return saw_untracked_error


def _untracked_files_replaced_by_update(git_cmd: list[str], cwd: Path, stash_ref: str, stderr: str) -> list[str]:
    """Paths ``git stash apply`` refused ("<path> already exists, no checkout") because the update
    now tracks its own file there (``HEAD:<path>``) and the tree does not hold the stash's untracked
    copy (``<stash>^3``). An untracked occupant HEAD does not track is the #70127 file that could
    not be deleted at stash time, whatever its content now; it is never the update's."""
    from hermes_cli.update_custody import run_git

    replaced = []
    suffix = " already exists, no checkout"
    for ln in (stderr or "").splitlines():
        ln = ln.strip()
        if not ln.endswith(suffix):
            continue
        rel = ln[: -len(suffix)]
        tracked = run_git(git_cmd, ["cat-file", "-e", f"HEAD:{rel}"], cwd=cwd, capture_output=True, check=False)
        if tracked.returncode != 0:
            continue
        stashed = run_git(git_cmd, ["show", f"{stash_ref}^3:{rel}"], cwd=cwd, capture_output=True, check=False)
        try:
            current = (Path(cwd) / rel).read_bytes()
        except OSError:
            current = None
        if stashed.returncode != 0 or current != stashed.stdout:
            replaced.append(rel)
    return replaced


def _park_stashed_changes(stash_ref: str) -> None:
    """Leave a pre-update autostash parked (``--keep-stash``, the desktop updater's mode): local source
    edits must never be silently re-applied onto updated code; the entry stays in ``git stash``."""
    print()
    print("ℹ️  Local changes were stashed before updating and were NOT re-applied (--keep-stash).")
    print(f"  Stash ref: {stash_ref}")
    print(f"  Restore manually with: git stash apply {stash_ref}")
    _record_stash_disposition("parked", stash_ref, "--keep-stash", chosen=True)


def _git_untracked_paths(git_cmd: list[str], cwd: Path) -> set[str] | None:
    """Return untracked paths, or ``None`` when Git cannot enumerate them."""
    paths = _git_paths_z(git_cmd, ["ls-files", "--others", "--exclude-standard", "-z"], cwd)
    if paths is None:
        print("  ⚠ Could not enumerate untracked files while validating the restored stash.")
    return paths


def _restored_python_paths(git_cmd: list[str], cwd: Path) -> tuple[str, ...] | None:
    """Restored ``.py`` paths changed from ``HEAD``; deliberately Python-only (entry scripts stay outside the health check)."""
    from hermes_cli.update_cmd import _git_untracked_paths
    paths = _git_paths_z(git_cmd, ["diff", "--name-only", "-z", "HEAD", "--", "*.py"], cwd)
    if paths is None:
        print("  ⚠ Could not enumerate tracked Python files restored from the stash.")
        return None
    untracked = _git_untracked_paths(git_cmd, cwd)
    if untracked is None:
        return None
    paths.update(path for path in untracked if path.endswith(".py"))
    return tuple(sorted(paths))


#: Closed allowlist of suffixes that no Python import can load or read during startup.
#: Everything else (.py, .so/.pyd/.dll/.dylib, .pyc, .pth, .egg-link, data files such as
#: .json/.yaml/.toml that modules read on import, extensionless files) keeps the import check.
_NON_RUNTIME_SUFFIXES = frozenset({
    ".md", ".mdx", ".rst", ".txt", ".adoc",
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".ico",
})


def _restore_is_non_runtime(git_cmd: list[str], cwd: Path, stash_ref: str) -> bool:
    """True only when every path the stash restores is demonstrably unable to change an import.

    The set is read from the stash commit itself (worktree and index changes against its base,
    renames split into delete + add, plus its untracked tree), never from the working tree,
    which also holds what the clean import probe wrote. Each path must have an allowlisted
    suffix, must not be a symlink, and may only sit in a directory ``HEAD`` already tracks, so
    the restore cannot create a namespace-package directory. Any Git failure counts as
    runtime-affecting.
    """
    restored: set[str] = set()
    for side in (stash_ref, f"{stash_ref}^2"):  # worktree, index
        changed = _git_paths_z(
            git_cmd, ["diff", "--name-only", "--no-renames", "-z", f"{stash_ref}^1", side, "--"], cwd)
        if changed is None:
            return False
        restored |= changed
    has_untracked = _git_quiet(git_cmd, ["rev-parse", "-q", "--verify", f"{stash_ref}^3"], cwd)
    if has_untracked is None:
        return False
    if has_untracked.returncode == 0:
        untracked = _git_paths_z(git_cmd, ["ls-tree", "-r", "--name-only", "-z", f"{stash_ref}^3"], cwd)
        if untracked is None:
            return False
        restored |= untracked
    if not restored:
        return True
    head_dirs = _git_paths_z(git_cmd, ["ls-tree", "-r", "-d", "--name-only", "-z", "HEAD"], cwd)
    if head_dirs is None:
        return False
    for path in restored:
        parent = Path(path).parent.as_posix()
        if (Path(path).suffix.lower() not in _NON_RUNTIME_SUFFIXES or (cwd / path).is_symlink()
                or (parent != "." and parent not in head_dirs)):
            return False
    return True


def _reject_unsafe_stash_restore(
    git_cmd: list[str], cwd: Path, stash_ref: str, preexisting_untracked: set[str], failing_target: str,
    detail: str | None, *, checkout_move=None,
) -> None:
    """Restore the clean updated tree, preserve the stash, and abort the update."""
    from hermes_cli.update_cmd import _git_untracked_paths
    from hermes_cli.update_cmd_git import _no_move
    print()
    print("✗ Restored local changes made the Hermes agent unexecutable.")
    print(f"  Health check failed: {failing_target}")
    if detail:
        for line in str(detail).splitlines()[:6]:
            print(f"    {line}")

    def _ok(result) -> bool:
        return result is not None and result.returncode == 0

    current_untracked = _git_untracked_paths(git_cmd, cwd)
    restored_untracked = current_untracked - preexisting_untracked if current_untracked is not None else set()
    with (checkout_move or _no_move)(revert=True):
        reset = _git_quiet(git_cmd, ["reset", "--hard", "HEAD"], cwd)
        clean = _git_quiet(git_cmd, ["clean", "-fd", "--", *sorted(restored_untracked)], cwd) if restored_untracked else None
    cleanup_ok = current_untracked is not None and _ok(reset) and (not restored_untracked or _ok(clean))
    if cleanup_ok:
        cleanup_ok = _ok(_git_quiet(git_cmd, ["diff", "--quiet", "HEAD", "--"], cwd))
    if cleanup_ok:
        print("  The clean updated tree has been restored; the gateway was not restarted.")
    else:
        print("  ⚠ The clean updated tree could not be fully restored automatically.")
        print("    Inspect `git status` and run `git reset --hard HEAD` before retrying.")
    print("  Platform connectivity alone does not mean the agent can execute turns.")
    print(f"  Your local changes remain preserved in stash: {stash_ref}")
    print(f"  Inspect them with: git stash show --stat {stash_ref}")
    print(f"  Restore manually after fixing them: git stash apply {stash_ref}")
    _clear_pending_autostash()  # named right above, and the update fails
    _record_stop("stash_restore_rejected")
    raise SystemExit(1)


def _confirm_restore(stash_ref: str, input_fn) -> bool:
    """Interactive gate; a remote ``input_fn`` defaults to No (``[y/N]``), the local prompt to Yes."""
    remote_prompt = input_fn is not None
    prompt_suffix = "[y/N]" if remote_prompt else "[Y/n]"
    print()
    print("⚠ Local changes were stashed before updating.")
    print("  Restoring them may reapply local customizations onto the updated codebase.")
    print("  Review the result afterward if Hermes behaves unexpectedly.")
    print(f"Restore local changes now? {prompt_suffix}")
    if remote_prompt:
        response = input_fn(f"Restore local changes now? {prompt_suffix}", "n")
    else:
        try:
            response = input().strip().lower()
        except (EOFError, UnicodeDecodeError):
            response = "n"  # closed stdin/encoding error must not crash mid-restore
    if response in {"y", "yes"} or (not remote_prompt and response == ""):
        return True
    print("Skipped restoring local changes.")
    print("Your changes are still preserved in git stash.")
    print(f"Restore manually with: git stash apply {stash_ref}")
    return False


@dataclass(frozen=True)
class _RestoreResult:
    """What a restore actually put back.

    ``replaced`` are untracked paths the update now owns. ``left_out`` is ``(path, why)`` for
    every path left at the update's version - a conflict, or a merged path whose change shares
    an import group with one. Non-empty ``left_out`` means the stash must stay.
    """

    replaced: list[str]
    left_out: tuple[tuple[str, str], ...] = ()


def _conflicted_paths(git_cmd: list[str], cwd: Path) -> list[str]:
    from hermes_cli.update_cmd_git import _git_run
    unmerged = _git_run(git_cmd, ["diff", "--name-only", "--diff-filter=U"], cwd)  # conflicts can exist even on rc 0
    return [line.strip() for line in unmerged.stdout.splitlines() if line.strip()]


def _merged_paths(git_cmd: list[str], cwd: Path, conflicts: list[str]) -> list[str]:
    """Paths the stash actually merged — everything it changed that is not still conflicting."""
    from hermes_cli.update_cmd_git import _git_run
    changed = _git_run(git_cmd, ["diff", "--name-only", "HEAD"], cwd).stdout.split()
    return [path for path in changed if path not in conflicts]


#: Source suffixes whose imports can group a stash's changes. Anything else (docs, data,
#: assets) contributes no reference edges and is kept only when nothing changed it alongside.
_REFERENCE_SUFFIXES = frozenset(
    {".py", ".pyi", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"})
_TS_SUFFIXES = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")
_TS_SPECIFIER_RE = re.compile(
    r"""(?:\bfrom\s+|\bimport\s*\(\s*|\brequire\s*\(\s*|\bimport\s+)['"]([^'"]+)['"]""")


def _stashed_text(
    git_cmd: list[str], cwd: Path, stash_ref: str, path: str,
) -> Optional[str]:
    """The user's stashed content of ``path``, never the conflicted worktree copy."""
    from hermes_cli.update_cmd_git import _git_run
    shown = _git_run(git_cmd, ["show", f"{stash_ref}:{path}"], cwd)
    return shown.stdout if shown.returncode == 0 else None


def _repo_relative(candidate: Path, cwd: Path) -> Optional[str]:
    """``candidate`` as a posix path relative to the repository root, or None when outside."""
    absolute = candidate if candidate.is_absolute() else cwd / candidate
    try:
        return Path(os.path.normpath(absolute)).relative_to(cwd).as_posix()
    except ValueError:
        return None


def _ts_references(
    text: str, importer: Path, cwd: Path, changed: set[str],
) -> set[str]:
    """Relative imports/requires in a TS/JS file that resolve to another changed path."""
    found: set[str] = set()
    for specifier in _TS_SPECIFIER_RE.findall(text):
        if not specifier.startswith("."):
            continue  # a bare specifier is a package, never a repository file
        base = importer.parent / specifier
        candidates = [base, *(base.with_name(base.name + suffix) for suffix in _TS_SUFFIXES)]
        if base.suffix in {".js", ".jsx", ".mjs", ".cjs"}:
            # TS source imported through its emitted name (ESM style).
            candidates.extend(base.with_suffix(suffix) for suffix in _TS_SUFFIXES)
        candidates.extend(base / f"index{suffix}" for suffix in _TS_SUFFIXES)
        for candidate in candidates:
            relative = _repo_relative(candidate, cwd)
            if relative in changed:
                found.add(relative)
    return found


def _python_references(
    text: str, importer: Path, cwd: Path, changed: set[str],
) -> Optional[set[str]]:
    """Absolute and relative import targets in a Python file that resolve to a changed path."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            package = importer.parent.parts
            if node.level > 1:
                if node.level - 1 > len(package):
                    return None  # a relative import above the repository root is unresolvable
                package = package[: len(package) - (node.level - 1)]
            base = ".".join(package) if node.level else ""
            if node.module:
                modules.append(".".join(part for part in (base, node.module) if part))
                modules.extend(
                    ".".join(part for part in (base, node.module, alias.name) if part)
                    for alias in node.names)
            else:
                modules.extend(
                    ".".join(part for part in (base, alias.name) if part)
                    for alias in node.names)
    found: set[str] = set()
    for module in modules:
        if not module:
            continue
        stem = cwd / Path(*module.split("."))
        for candidate in (
            stem.with_suffix(".py"), stem / "__init__.py", stem.with_suffix(".pyi")):
            relative = _repo_relative(candidate, cwd)
            if relative in changed:
                found.add(relative)
    return found


def _referenced_paths(
    git_cmd: list[str], cwd: Path, stash_ref: str, path: str, changed: set[str],
) -> Optional[set[str]]:
    """Changed paths ``path`` imports; None when the file cannot be read or parsed."""
    suffix = Path(path).suffix.lower()
    if suffix not in _REFERENCE_SUFFIXES:
        return set()
    text = _stashed_text(git_cmd, cwd, stash_ref, path)
    if text is None:
        return None
    if suffix in {".py", ".pyi"}:
        return _python_references(text, Path(path), cwd, changed)
    return _ts_references(text, Path(path), cwd, changed)


def _left_out_paths(
    git_cmd: list[str], cwd: Path, stash_ref: str, conflicts: list[str], merged: list[str],
) -> dict[str, str]:
    """Merged paths that share a change group with a conflicted path, mapped to the reason.

    A stash is one commit, so git carries no patch-group metadata: the group is the connected
    component of import/reference edges between the changed paths. A file whose edges cannot be
    read is parked (fail closed); a false park costs convenience, a false keep costs correctness.
    """
    changed = set(conflicts) | set(merged)
    parent = {path: path for path in changed}

    def find(path: str) -> str:
        while parent[path] != path:
            parent[path] = parent[parent[path]]
            path = parent[path]
        return path

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    unreadable: set[str] = set()
    for path in sorted(changed):
        references = _referenced_paths(git_cmd, cwd, stash_ref, path, changed)
        if references is None:
            unreadable.add(path)
            continue
        for target in references:
            union(path, target)

    conflicted_roots = {find(path) for path in conflicts}
    left_out: dict[str, str] = {}
    for path in merged:
        if path in unreadable:
            left_out[path] = "could not be checked"
            continue
        if find(path) in conflicted_roots:
            same = sorted(other for other in conflicts if find(other) == find(path))
            left_out[path] = f"depends on {same[0]}" if same else "same change as a conflict"
    return left_out


def _keep_update_version(git_cmd: list[str], cwd: Path, paths: list[str]) -> None:
    """Reset conflicted paths to the update's version — index entry and worktree — so a
    conflict marker can never reach a build. Every other path keeps its restore."""
    from hermes_cli.update_cmd_git import _git_run
    _git_run(git_cmd, ["reset", "-q", "--", *paths], cwd)
    _git_run(git_cmd, ["checkout", "--", *paths], cwd)


def _apply_stash_step(git_cmd: list[str], cwd: Path, stash_ref: str):
    """``git stash apply``, then decide which merged paths may stay.

    ``git stash apply`` is a merge, not a patch apply: files whose hunks still fit are merged in
    before one path conflicts. Resetting the whole tree because of that one path threw away every
    restore that had already succeeded (measured on a real update: 14 of 15 files, all reverted).
    A conflicted path is therefore put back to the update's version - no conflict markers reach a
    build - and so is any merged path whose change shares an import group with one. The rest
    keeps its restore. The full reset survives for the case where nothing can be kept.

    Returns ``(result, left_out, conflicts)``; ``left_out`` maps each path left at the update's
    version to why, and is empty when the full reset ran.
    """
    from hermes_cli.update_cmd_git import _git_run
    restore = _git_run(git_cmd, ["stash", "apply", stash_ref], cwd)
    conflicts = _conflicted_paths(git_cmd, cwd)
    failed_otherwise = (restore.returncode != 0
                        and not _stash_apply_failed_only_on_existing_untracked(restore.stderr))
    if not conflicts and not failed_otherwise:
        return restore, {}, []
    merged = _merged_paths(git_cmd, cwd, conflicts)
    if conflicts and merged:
        left_out = _left_out_paths(git_cmd, cwd, stash_ref, conflicts, merged)
        if len(left_out) < len(merged):
            _keep_update_version(git_cmd, cwd, [*conflicts, *sorted(left_out)])
            _git_run(git_cmd, ["reset", "-q"], cwd)  # a restore leaves the tree dirty, never staged
            return restore, left_out, conflicts
    _reset_hard(git_cmd, cwd)
    return restore, {}, conflicts


def _apply_stash(git_cmd: list[str], cwd: Path, stash_ref: str, checkout_move=None) -> Optional[_RestoreResult]:
    """Restore the stash. Returns what landed - ``replaced`` untracked paths the update now owns,
    ``left_out`` paths left at the update's version - or None when nothing could be restored.
    ``checkout_move`` binds the apply (and a conflict's reset) to the paused gateways' tree gate."""
    from hermes_cli.update_cmd_git import _no_move
    print("→ Restoring local changes...")
    with (checkout_move or _no_move)(stash_ref) as step:
        restore, left_out, conflicts = _apply_stash_step(git_cmd, cwd, stash_ref)
        # Tracked changes applied in full (the already-exists class refuses only untracked files):
        # the tree this changed is the restore's result, not a tear.
        step["whole"] = not left_out and (
            restore.returncode == 0 or _stash_apply_failed_only_on_existing_untracked(restore.stderr))
    if left_out:
        global _partial_restore_left_out
        _partial_restore_left_out = tuple(sorted(left_out.items()))
        kept = _merged_paths(git_cmd, cwd, [])
        print(f"⚠ Local changes partially restored: {len(kept)} file(s) kept.")
        print("  Left at the updated version (your edits are only in the stash):")
        for path, why in _partial_restore_left_out:
            print(f"  • {path} — {why}")
        print(f"  Stash ref: {stash_ref}")
        print(f"  Recover a file with: git show {stash_ref}:<path> > <path>.mine")
        _record_stash_disposition(
            "parked", stash_ref,
            f"restored with {len(left_out)} path(s) left at the updated version")
        return _RestoreResult([], _partial_restore_left_out)
    if step["whole"] and restore.returncode == 0:
        return _RestoreResult([])
    if step["whole"]:
        # Tracked changes applied; git refused to overwrite untracked files that already exist. That is
        # harmless only when the occupant IS the stashed copy (undeletable at stash time, #70127). When
        # the update added its own file at that path, the stash is the only copy of the user's file.
        replaced = _untracked_files_replaced_by_update(git_cmd, cwd, stash_ref, restore.stderr)
        if not replaced:
            print("  ⚠ Some stashed untracked files already exist in the working tree and were kept as-is.")
        return _RestoreResult(replaced)
    print("✗ Update pulled new code, but restoring local changes hit conflicts.")
    _print_nonempty(restore.stdout)
    _print_nonempty(restore.stderr)
    if conflicts:
        print("\nConflicted files:")
        for path in conflicts:
            print(f"  • {path}")
    print("\nYour stashed changes are preserved — nothing is lost.")
    print(f"  Stash ref: {stash_ref}")
    print("Working tree reset to clean state.")
    print(f"Restore your changes later with: git stash show -p {stash_ref} | git apply --3way")
    _record_stash_disposition("parked", stash_ref, "restore hit conflicts")
    return None  # code update succeeded; cmd_update continues (deps, skills, gateway)


def _drop_restored_stash(git_cmd: list[str], cwd: Path, stash_ref: str) -> None:
    from hermes_cli.update_cmd_git import _git_run
    stash_selector = _resolve_stash_selector(git_cmd, cwd, stash_ref)
    if stash_selector is None:
        print("⚠ Local changes were restored, but Hermes couldn't find the stash entry to drop.")
        print(_STASH_LEFT_IN_PLACE)
        _print_stash_cleanup_guidance(stash_ref)
        return
    drop = _git_run(git_cmd, ["stash", "drop", stash_selector], cwd)
    if drop.returncode != 0:
        print("⚠ Local changes were restored, but Hermes couldn't drop the saved stash entry.")
        _print_nonempty(drop.stdout)
        _print_nonempty(drop.stderr)
        print(_STASH_LEFT_IN_PLACE)
        _print_stash_cleanup_guidance(stash_ref, stash_selector)


def _restore_stashed_changes(
    git_cmd: list[str], cwd: Path, stash_ref: str, prompt_user: bool = False, input_fn=None, *,
    checkout_move=None,
) -> bool:
    from hermes_cli.update_cmd import _critical_module_import_failures, _git_untracked_paths, _restored_python_paths, _validate_python_files_syntax
    if prompt_user and not _confirm_restore(stash_ref, input_fn):
        _record_stash_disposition("parked", stash_ref, "restore declined", chosen=True)
        return False
    preexisting_untracked = _git_untracked_paths(git_cmd, cwd)
    if preexisting_untracked is None:
        print("  The stash was not restored because its cleanup baseline is unknown.")
        print(f"  Restore manually with: git stash apply {stash_ref}")
        _record_stash_disposition("parked", stash_ref, "untracked baseline unknown")
        return False
    global _partial_restore_left_out
    _partial_restore_left_out = ()
    clean_import_failures = _critical_module_import_failures(cwd, report_runtime_errors=True)
    result = _apply_stash(git_cmd, cwd, stash_ref, checkout_move)
    if result is None:
        return False  # disposition already recorded inside _apply_stash
    replaced, left_out = result.replaced, result.left_out

    def reject(failing_target: str, detail) -> None:
        _reject_unsafe_stash_restore(
            git_cmd, cwd, stash_ref, preexisting_untracked, failing_target, detail, checkout_move=checkout_move)

    restored_python = _restored_python_paths(git_cmd, cwd)
    if restored_python is None:
        reject("restored Python source discovery", "could not determine which restored Python files require validation")
    syntax_ok, failing_path, syntax_error = _validate_python_files_syntax(cwd, restored_python)
    if not syntax_ok:
        reject(failing_path or "restored Python source", syntax_error)
    # Probe outcomes also move with install state between the two runs (launch preparation,
    # dependency sync), so a restore that cannot affect an import (docs, images) must not be
    # rejected on that difference (#130101). Anything else, including a native extension or
    # bytecode that shadows a healthy module, is still compared.
    non_runtime = _restore_is_non_runtime(git_cmd, cwd, stash_ref)
    for module, error in (() if non_runtime else
                          _critical_module_import_failures(cwd, report_runtime_errors=True).items()):
        if clean_import_failures.get(module) != error:
            reject(f"agent import {module or 'unknown'}", error[1])
            break
    if replaced:
        # The restored tree is healthy, but dropping the stash would lose the user's copies.
        print(f"⚠ The update added {len(replaced)} file(s) where you had untracked files of the same name:")
        for path in replaced[:10]:
            print(f"    {path}")
        print("  The updated files are in place; your versions are kept in the stash, which was NOT dropped.")
        print(f"  Stash ref: {stash_ref}")
        print(f"  Recover a file with: git show {stash_ref}^3:<path> > <path>.mine")
        _record_stash_disposition("parked", stash_ref, f"untracked files replaced by the update: {', '.join(replaced[:10])}")
        return False
    if left_out:
        # Partial restore: the tree is healthy, but the paths left out hold the update's version
        # and the stash is the only copy of the user's edits there - so it stays.
        return False
    _drop_restored_stash(git_cmd, cwd, stash_ref)
    _record_stash_disposition("restored", stash_ref)
    print("⚠ Local changes were restored on top of the updated codebase.")
    print("  Review `git diff` / `git status` if Hermes behaves unexpectedly.")
    return True


def _discard_stashed_changes(git_cmd: list[str], cwd: Path, stash_ref: str) -> bool:
    """Drop a pre-update stash without applying (non-interactive ``updates.non_interactive_local_changes: discard``).

    Unlike reset --hard + clean -fd this touches only what was stashed; ignored paths are never affected.
    Returns True if dropped, False on git failure (stash left in place).
    """
    from hermes_cli.update_cmd_git import _git_run
    stash_selector = _resolve_stash_selector(git_cmd, cwd, stash_ref)
    if stash_selector is None:
        print(
            "⚠ Configured to discard local changes on non-interactive update, "
            "but Hermes couldn't find the stash entry to drop."
        )
        _print_stash_cleanup_guidance(stash_ref)
        return False
    drop = _git_run(git_cmd, ["stash", "drop", stash_selector], cwd)
    if drop.returncode != 0:
        print("⚠ Configured to discard local changes, but Hermes couldn't drop the saved stash entry.")
        _print_first_line(drop.stderr)
        _print_stash_cleanup_guidance(stash_ref, stash_selector)
        _record_stash_disposition("parked", stash_ref, "configured discard failed")
        return False
    print("→ Discarded local source changes (updates.non_interactive_local_changes=discard).")
    _record_stash_disposition("discarded", stash_ref)
    return True
