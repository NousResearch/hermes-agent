"""Opt-in git worktree isolation for delegated subagents (``delegation.worktree_isolation``).

Git-only (outside a repo, or before its first commit, children share the parent's cwd); local terminal
backend only (on docker/ssh/modal the host worktree is invisible in the sandbox, so isolation is skipped).
Where it does apply, a child whose worktree cannot be made is not started (``WorktreeUnavailable``). One
worktree per child under ``<repo>/.worktrees/subagent-<id>``, branch ``hermes-subagent/<id>``.
On finish: zero commits AND clean (both probes ok) -> removed; work left behind -> archived to
``refs/hermes/archive/<tree>`` then removed (``worktrees.archive_dirty``, branch kept so the parent
can merge it); a failed probe or archive -> kept + flagged.
"""

from __future__ import annotations

import errno
import logging
import os
import subprocess
import threading
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from itertools import takewhile
from pathlib import Path, PurePosixPath
from typing import Any, Optional

from hermes_cli._subprocess_compat import harden_git_argv, noninteractive_git_env
from utils.git import run_git

logger = logging.getLogger(__name__)

_GIT_TIMEOUT = 30
_CHECKOUT_TIMEOUT = 120  # as ``hermes -w``: a large checkout beside several others on a busy disk
_ADD_LOCK = "hermes-worktree-add.lock"
_ADD_LOCK_WAIT = 60.0
_add_lock_holder = threading.local()
_add_lock_here = threading.Lock()
_NO_FILE_LOCKS = {errno.ENOLCK, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS}

SHARED_FOLDER_NOTE = ("Worked in your folder, not in a worktree of its own: delegation.worktree_isolation needs a local "
                      "terminal and a git repository with a commit.")


class WorktreeUnavailable(RuntimeError):
    """A child that must have its own worktree cannot get it (made, or given back for a continue): it is refused,
    never run elsewhere."""


@contextmanager
def refuse_to_share() -> Iterator[None]:
    """Any failure to isolate a new child in here becomes the reason it is not started."""
    try:
        yield
    except Exception as exc:
        raise WorktreeUnavailable(
            "Not started: delegation.worktree_isolation is on and this subagent's own git worktree could not be set "
            f"up, so it did no work, and none in your checkout. Cause: {exc}") from exc


def _run_git(args, cwd: str, timeout: float = _GIT_TIMEOUT, env=None, git: str = "git"):
    """Run git capturing output; never raises on non-zero exit.

    :func:`noninteractive_git_env` (GHSA-7x36-8jrh-v4pw): this runs unattended against whatever
    repo the parent sits in and ``worktree add`` runs hooks, so a malicious ``.git/config`` must
    not execute.
    """
    return run_git(harden_git_argv(args), cwd=cwd, env=env or noninteractive_git_env(), timeout=timeout, git=git)


def local_backend_active() -> bool:
    """True when the terminal backend is local (worktrees visible to tools)."""
    try:
        from hermes_cli.config import load_config_readonly

        backend = (load_config_readonly().get("terminal") or {}).get("backend") or "local"
        return str(backend).strip().lower() in ("", "local")
    except Exception:
        # Legacy entry points without the shared loader default to local.
        return True


def _git_error(result: subprocess.CompletedProcess) -> str:
    """The line in which git says why it failed."""
    return (result.stderr.strip().splitlines() or [f"git exited with code {result.returncode}"])[-1]


def _holds_repository(folder: Path) -> bool:
    """Whether *folder*'s ``.git`` is or was a repository, or cannot be looked into. An empty or unrelated folder of
    that name is none: git walks past it."""
    try:
        return not {"HEAD", "objects", "refs"}.isdisjoint(os.listdir(folder / ".git"))
    except OSError:  # a file (linked worktree, submodule), an unreadable folder, a link to a drive that is away
        return os.path.lexists(folder / ".git")


def _repo_root(path: Optional[str]) -> Optional[str]:
    """The git toplevel for *path*, or None when it is in no work tree. Raises :class:`WorktreeUnavailable` when a
    repository is there and git cannot use it (damaged, git missing, a timeout, another owner). Git calls a damaged
    one "not a git repository" as well, or takes the repository around it."""
    candidate = os.path.abspath(os.path.expanduser(str(path))) if path else ""
    if not candidate or not os.path.isdir(candidate):
        return None
    here = Path(os.path.realpath(candidate))
    device = os.stat(here).st_dev
    searched = list(takewhile(lambda folder: os.stat(folder).st_dev == device, (here, *here.parents)))  # as git does
    top = ""
    try:
        result = _run_git(["rev-parse", "--show-toplevel", "--show-prefix"], cwd=candidate,
                          env={**noninteractive_git_env(), "LC_ALL": "C"})  # the reason is read below
        if result.returncode == 0:
            top, _, prefix = result.stdout.partition("\n")
            searched = searched[:len(PurePosixPath(prefix.strip("\n")).parts)]  # the folders below the toplevel
        why = _git_error(result)
    except (OSError, subprocess.SubprocessError) as exc:
        why = str(exc)
    if "must be run in a work tree" in why:
        return None
    if (broken := next(filter(_holds_repository, searched), None)) is not None:
        raise WorktreeUnavailable(f"git cannot use the repository in {broken}" + ("" if top else f": {why}"))
    return top or None


def resolve_repo_root(path: Optional[str]) -> Optional[str]:
    """Return the git toplevel for *path*, or None when not in a work tree git can read."""
    try:
        return _repo_root(path)
    except WorktreeUnavailable as exc:
        logger.debug("subagent worktree: rev-parse failed: %s", exc)
        return None


def _ensure_worktrees_excluded(repo_root: str) -> None:
    """Keep ``.worktrees/`` out of ``git status`` without writing a TRACKED file (#103302).

    Shares :func:`hermes_cli.worktree_ops.ensure_worktrees_excluded` with the ``hermes -w`` path
    (same bug class, one implementation), passing THIS module's hardened runner so the
    GHSA-7x36-8jrh-v4pw env/argv hardening still applies: it writes
    ``$GIT_COMMON_DIR/info/exclude`` instead of appending to the parent's ``.gitignore``.
    Appending there contradicted this module's own contract — isolation exists so "the parent's
    checkout stays untouched", and the appended line showed up in the user's ``git status``.
    """
    def _out(args, cwd) -> Optional[str]:
        try:
            result = _run_git(args, cwd=cwd)
        except (OSError, subprocess.SubprocessError):
            # All `_run_git` can raise: it passes `check=False`, so a non-zero exit is a result,
            # not an exception — only a missing git (OSError) or the timeout reaches here.
            return None
        return (result.stdout.strip() or "") if result.returncode == 0 else None

    from hermes_cli.worktree_ops import ensure_worktrees_excluded
    ensure_worktrees_excluded(repo_root, git_out=_out)


def head_commit(cwd: Optional[str]) -> Optional[str]:
    """The commit checked out at *cwd*; None outside git and before the first commit."""
    repo_root = resolve_repo_root(cwd)
    return _run_git(["rev-parse", "--verify", "--quiet", "HEAD"], cwd=repo_root).stdout.strip() or None if repo_root else None


@contextmanager
def _adding_worktree(repo_root: str) -> Iterator[None]:
    """One ``git worktree add`` at a time per repository, over threads and processes. ``add`` reads the admin files
    of every other worktree and dies on a half-written one ("failed to read .git/worktrees/.../commondir"), so of
    several children started at once some failed."""
    from hermes_cli.auth import _file_lock
    from hermes_cli.git_commit_graph import common_git_dir
    git_dir = common_git_dir(repo_root)
    if git_dir is None:
        raise WorktreeUnavailable(f"cannot find the git directory of {repo_root}")
    with ExitStack() as held:
        try:
            held.enter_context(_file_lock(git_dir / _ADD_LOCK, _add_lock_holder, _ADD_LOCK_WAIT,
                                          "timed out waiting for other worktrees of this repository to be created"))
        except OSError as exc:
            if exc.errno not in _NO_FILE_LOCKS:
                raise
            held.enter_context(_add_lock_here)  # some network and FUSE mounts: this process only, plus the retry
        yield


def create_subagent_worktree(parent_cwd: Optional[str], subagent_id: Optional[str] = None,
                             base_commit: Optional[str] = None) -> Optional[dict[str, str]]:
    """Create an isolated worktree for one child off *base_commit* (default: HEAD now); None where isolation does not
    apply (no repository, or one without a commit). Raises when it applies and the worktree cannot be made."""
    repo_root = _repo_root(parent_cwd)
    if not repo_root:
        if base_commit:  # a call that waited for a slot: there was a repository when it was delegated
            raise WorktreeUnavailable(f"the repository in {parent_cwd}, where this was delegated, is gone")
        return None
    base_commit = base_commit or head_commit(repo_root)
    if not base_commit:
        if _run_git(["symbolic-ref", "--quiet", "HEAD"], cwd=repo_root).returncode:  # not just a branch without a commit
            raise WorktreeUnavailable(f"git cannot read the current commit of {repo_root}: its HEAD or branch is damaged")
        return None
    from hermes_cli.worktree_space import shortfall_summary, worktree_space_shortfall
    shortfall = worktree_space_shortfall(repo_root)
    if shortfall is not None:
        raise WorktreeUnavailable(shortfall_summary(shortfall))
    wt_name = f"subagent-{(subagent_id or uuid.uuid4().hex[:8]).replace('/', '-')}"
    branch = f"hermes-subagent/{wt_name}"
    wt_path = Path(repo_root) / ".worktrees" / wt_name
    # The checkout runs the repo-named smudge filter; no worktree when it cannot be neutralized.
    from hermes_cli._subprocess_compat import workspace_git
    add = workspace_git(repo_root, worktree_add=True)
    if add is None:
        raise WorktreeUnavailable("the repository's git filter settings could not be checked")

    def git(args: list[str], cwd: str, timeout: float) -> str:
        """Why it failed, or ``""``."""
        try:
            result = _run_git(args, cwd=cwd, env=add[1], git=add[0], timeout=timeout)
        except (OSError, subprocess.SubprocessError) as exc:
            return str(exc)
        return _git_error(result) if result.returncode else ""

    wt_path.parent.mkdir(parents=True, exist_ok=True)
    from hermes_cli.worktree_ops import _cleanup_failed_worktree_add
    with _adding_worktree(repo_root):
        # The cleanup below deletes the tree and branch of this name: never ones that were there before.
        if (os.path.lexists(wt_path) and not (wt_path.is_dir() and not os.listdir(wt_path))) or _run_git(
                ["rev-parse", "--verify", "--quiet", f"refs/heads/{branch}"], cwd=repo_root).returncode == 0:
            raise WorktreeUnavailable(f"{wt_path} or its branch {branch} already exists")
        trees = _run_git(["worktree", "list", "--porcelain"], cwd=repo_root).stdout.splitlines()
        if os.path.realpath(wt_path) in [os.path.realpath(line[9:]) for line in trees if line.startswith("worktree ")]:
            raise WorktreeUnavailable(f"git still has a worktree registered at {wt_path}, whose folder is away")
        _ensure_worktrees_excluded(repo_root)
        for _ in range(2):  # again once: git run by anything else does not take the lock
            failed = git(["worktree", "add", "--no-checkout", str(wt_path), "-b", branch, base_commit], repo_root,
                         _GIT_TIMEOUT)
            if not failed:
                break
            _cleanup_failed_worktree_add(repo_root, wt_path, branch)
        else:
            raise WorktreeUnavailable(failed)
    # What ``add`` itself runs last, outside the lock: only the files of this tree, and the slow part in a large repo.
    if failed := git(["reset", "--hard", "--no-recurse-submodules"], str(wt_path), _CHECKOUT_TIMEOUT):
        with _adding_worktree(repo_root):
            _cleanup_failed_worktree_add(repo_root, wt_path, branch)
        raise WorktreeUnavailable(failed)
    logger.info("subagent worktree created: %s (branch %s)", wt_path, branch)
    from hermes_cli.worktree_registry import record_worktree_repo
    record_worktree_repo(repo_root)
    return {"path": str(wt_path), "branch": branch, "repo_root": repo_root, "base_commit": base_commit}


def _restored_marker(path: str) -> Optional[Path]:
    """Names the last run a tree given back here holds; in the checkout's own git dir, so it goes with the tree."""
    res = _run_git(["rev-parse", "--absolute-git-dir"], cwd=path)
    return Path(res.stdout.strip()) / "hermes-restored" if res.returncode == 0 else None


def reattach_subagent_worktree(recorded: dict[str, Any]) -> dict[str, str]:
    """The isolation worktree a stopped child worked in, for its next run -> creation-side info.

    A tree still on disk is reused; an archived one is restored on its own branch, uncommitted edits included; one
    discarded because the child left no work is made again. The record decides, not today's
    ``delegation.worktree_isolation``: that setting is for new children. Raises :class:`WorktreeUnavailable`.
    """
    from hermes_cli.worktree_archive import ArchiveError, restore_archive
    from hermes_cli.worktree_ops import _worktree_lock_is_live
    from hermes_cli.worktree_space import shortfall_summary, worktree_space_shortfall
    info = {k: str(recorded.get(k) or "") for k in ("path", "branch", "repo_root", "base_commit")}
    path, branch, repo_root = info["path"], info["branch"], info["repo_root"]
    advice = "Nothing was run. Resolve this and continue again, or spawn a new task."
    if not local_backend_active():
        raise WorktreeUnavailable(f"its worktree {path} is on this host and the terminal backend is no longer "
                                  f"local. {advice}")

    def out(cwd: str, *args: str) -> str:
        res = _run_git(list(args), cwd=cwd)
        return res.stdout.strip() if res.returncode == 0 else ""

    last_run = str(recorded.get("archive_sha") or "clean")

    def given_back() -> bool:
        """This run's tree was made again for a continue that was then refused before it started."""
        try:
            return (marker := _restored_marker(path)) is not None and marker.read_text(encoding="utf-8-sig") == last_run
        except OSError:
            return False

    def mark_given_back() -> None:
        try:
            if (marker := _restored_marker(path)) is not None:
                marker.write_text(last_run, encoding="utf-8")
        except OSError as exc:
            logger.debug("subagent worktree: could not mark %s as restored: %s", path, exc)

    if os.path.lexists(path) and not (os.path.isdir(path) and not os.listdir(path)):
        common = ("rev-parse", "--path-format=absolute", "--git-common-dir")
        # A removed checkout that reappeared might be a different owner's tree, or a partial restore. Processes in
        # the child's own tree (a preview server it started, a language server) do not matter, nor does a branch
        # it switched to there: nothing is removed.
        ours = (os.path.isdir(path) and bool(branch)
                and os.path.realpath(resolve_repo_root(path) or "") == os.path.realpath(path)
                and bool(out(path, *common)) and out(path, *common) == out(repo_root, *common)
                and (not recorded.get("pruned") or given_back())
                and _worktree_lock_is_live(repo_root, path) != "live")
        if not ours:
            raise WorktreeUnavailable(f"its worktree path {path} is occupied by something else. "
                                      f"{advice}")
        return info
    if resolve_repo_root(repo_root) is None:
        raise WorktreeUnavailable(f"its repository {repo_root} is gone. {advice}")
    if (shortfall := worktree_space_shortfall(repo_root)) is not None:
        raise WorktreeUnavailable(f"its worktree cannot be restored: {shortfall_summary(shortfall)} {advice}")
    # A clean finish has no archive. Never guess one from a reused path or a second-resolution clock.
    if recorded.get("pruned") and (ref := recorded.get("archive")):
        if not (sha := recorded.get("archive_sha")):  # recorded before snapshots were bound: the name proves nothing
            raise WorktreeUnavailable(
                f"its record predates archive verification, so {ref} cannot be proven to be its own work. Nothing was "
                f"run. Inspect it with `hermes worktree restore {ref.rsplit('/', 1)[-1]}` and spawn a new task.")
        try:
            restore_archive(repo_root, ref, path, require_branch=branch, require_sha=sha)
        except (ArchiveError, OSError, subprocess.SubprocessError) as exc:
            raise WorktreeUnavailable(f"its worktree could not be restored from {ref}: {exc}. {advice}") from exc
        mark_given_back()
        return info
    # Measured clean, whether its own finish or a later sweep removed it: nothing to lose, so make it again.
    no_work = recorded.get("commits") == 0 and not any(
        recorded.get(k) for k in ("dirty", "archive", "inspection_failed"))
    if not no_work or out(repo_root, "for-each-ref", f"refs/heads/{branch}"):
        raise WorktreeUnavailable(f"its worktree {path} was deleted and no archive of its last run exists (branch "
                                  f"{branch} may still hold its commits). {advice}")
    try:
        fresh = create_subagent_worktree(repo_root, os.path.basename(path).removeprefix("subagent-"))
    except (WorktreeUnavailable, OSError, subprocess.SubprocessError) as exc:
        raise WorktreeUnavailable(f"its worktree {path} could not be created again: {exc}. {advice}") from exc
    if fresh is None:
        raise WorktreeUnavailable(f"its worktree {path} could not be created again. {advice}")
    mark_given_back()
    return fresh


def _base_payload(info: dict[str, str]) -> dict[str, Any]:
    """Result-entry schema the parent expects (no creation-side internals)."""
    return {"path": info.get("path", ""), "branch": info.get("branch", ""),
            "commits": 0, "dirty": False, "pruned": False}


def mark_worktree_payload_unproven(payload: dict[str, Any], reason: str, *,
                                   unmeasured: str = "commits/dirty") -> dict[str, Any]:
    """Flag a worktree result payload as un-inspected, in place.

    The parent only sees this dict, so the uncertainty must travel in it or "0 commits, clean"
    reads as "the child produced nothing". *unmeasured* names only the fields actually left
    unproven (one probe can succeed while the other fails).

    See #88113.
    """
    path, branch = payload.get("path", ""), payload.get("branch", "")
    payload["inspection_failed"] = True
    payload["note"] = (f"git inspection failed ({reason}): {unmeasured} UNKNOWN — not proven "
                       f"zero/clean. The worktree and branch were preserved — inspect {path} "
                       f"(branch {branch}) before assuming no work.")
    logger.warning("subagent worktree: git inspection failed (%s) — keeping %s (branch %s) "
                   "for manual review", reason, path, branch)
    return payload


def unproven_worktree_payload(info: dict[str, str], reason: str) -> dict[str, Any]:
    """Complete un-inspected payload for ``child_run`` when finalize raises."""
    return mark_worktree_payload_unproven(_base_payload(info), reason)


def finalize_subagent_worktree(info: dict[str, str], *, prune: bool = True) -> dict[str, Any]:
    """Inspect (and possibly prune) a child worktree after the child finishes.

    Prunes only when *prune*, commits==0, clean tree AND both git probes succeeded; otherwise
    keeps it with ``inspection_failed`` + ``note`` (``commits``/``dirty`` then are defaults).
    """
    path, branch = info.get("path", ""), info.get("branch", "")
    base_commit = info.get("base_commit", "")
    payload = _base_payload(info)
    if not path or not os.path.isdir(path):
        payload["pruned"] = True  # nothing on disk to review
        return payload
    # Without a base commit the count is an unproven default, and the prune
    # condition reads payload["commits"] — so it must not prune either.
    # See #88113.
    if not base_commit:
        return mark_worktree_payload_unproven(
            payload, "no base_commit recorded — commit count unmeasurable", unmeasured="commits")
    # The status probe re-hashes files the child touched, which runs repo-named clean filters.
    from hermes_cli._subprocess_compat import workspace_git
    probe = workspace_git(path)
    if probe is None:
        return mark_worktree_payload_unproven(payload, "filter discovery failed", unmeasured="dirty")
    failed, unmeasured = [], []
    probes = (("commits", "rev-list", ["rev-list", "--count", f"{base_commit}..HEAD"],
               lambda s: int(s or 0)),
              ("dirty", "status", ["status", "--porcelain", "--untracked-files=normal"], bool))
    try:
        for field, label, args, parse in probes:
            res = _run_git(args, cwd=path, env=probe[1], git=probe[0])
            if res.returncode == 0:
                payload[field] = parse(res.stdout.strip())
            else:
                failed.append(f"{label} exit {res.returncode}: {res.stderr.strip()[:200]}")
                unmeasured.append(field)
    except Exception as exc:
        # Timeout, OSError or non-numeric rev-list stdout: which probe raised is
        # unknowable, so neither value is trustworthy — keep the worktree.
        return mark_worktree_payload_unproven(payload, f"inspection raised: {exc}")
    if failed:
        # Destructive cleanup requires affirmative proof; defaults prove nothing.
        return mark_worktree_payload_unproven(payload, "; ".join(failed), unmeasured="/".join(unmeasured))
    if not payload["dirty"]:
        # status trusts skip-worktree / assume-unchanged: edits behind them are invisible to it.
        from hermes_cli.worktree_archive import ArchiveError
        from hermes_cli.worktree_retention import hidden_index_edits
        try:
            payload["dirty"] = bool(hidden_index_edits(path))
        except (ArchiveError, OSError, subprocess.SubprocessError) as exc:
            return mark_worktree_payload_unproven(payload, f"index flag probe failed: {exc}", unmeasured="dirty")
    if prune and (payload["commits"] or payload["dirty"]):
        return _archive_finished_worktree(info, payload)
    if prune and payload["commits"] == 0 and not payload["dirty"]:
        cwd = info.get("repo_root", "") or path
        try:
            from hermes_cli.worktree_ops import release_lsp_clients, removal_blocked
            # A clean HEAD on a comparison branch says nothing about the child's own commits.
            current = _run_git(["symbolic-ref", "-q", "HEAD"], cwd=path, env=probe[1], git=probe[0])
            if current.returncode or current.stdout.strip() != f"refs/heads/{branch}":
                return mark_worktree_payload_unproven(payload, "checkout left its recorded branch", unmeasured="commits")
            blocked = removal_blocked(path)  # an embedded repo / private ref dies with the tree
            if blocked:
                payload["note"] = f"Worktree kept at {path}: {blocked[1]}."
                return payload
            release_lsp_clients(path)  # the child ran in-process: its language servers are ours
            removed = _run_git(["worktree", "remove", "--force", path], cwd=cwd)
            if removed.returncode == 0:
                from hermes_cli._subprocess_compat import workspace_git
                if (guarded := workspace_git(cwd)) is not None:  # `branch -D` runs configured hooks
                    _run_git(["branch", "-D", branch], cwd=cwd, env=guarded[1], git=guarded[0])
                payload["pruned"] = True
                logger.info("subagent worktree pruned (no work): %s", path)
            else:
                logger.debug("subagent worktree: prune failed: %s", removed.stderr.strip())
        except Exception as exc:
            logger.debug("subagent worktree: prune failed: %s", exc)
    return payload


def _archive_finished_worktree(info: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
    """A finished child left commits or edits: snapshot them, then remove the tree.

    The branch is kept (the parent reviews and merges it); the archive also covers uncommitted
    edits. ``worktrees.archive_dirty: false`` or a failed snapshot keeps the tree as before.
    """
    from hermes_cli.worktree_archive import ArchiveError
    from hermes_cli.worktree_sweep import archive_then_remove, live_process_pids, sweep_settings
    settings = sweep_settings()
    if not settings["archive_dirty"]:
        return payload
    path = info.get("path", "")
    # A server or watcher the child started may still run in the tree: leave it to the sweep.
    if live_process_pids([path], exclude=(os.getpid(),)).get(path):
        logger.info("subagent worktree: a live process works in %s; keeping it", path)
        return payload
    try:
        ref, _kept, removed, why = archive_then_remove(
            info.get("repo_root", "") or path, path, reason="subagent finished",
            max_untracked_mb=settings["archive_max_file_mb"], unlock=False, keep_branch=True,
            exclude_pids=(os.getpid(),))
        sha = _run_git(["rev-parse", ref], cwd=info.get("repo_root", "") or path).stdout.strip()
    except (ArchiveError, OSError, subprocess.SubprocessError) as exc:
        logger.warning("subagent worktree: archive failed, keeping %s: %s", path, exc)
        return payload
    payload["archive"], payload["archive_sha"] = ref, sha
    payload["pruned"] = removed
    if removed:
        payload["note"] = (f"Worktree archived to {ref} and removed; branch {info.get('branch')} kept. "
                           f"Restore the full tree (including uncommitted edits) with "
                           f"`hermes worktree restore {ref.rsplit('/', 1)[-1]}`.")
    else:
        payload["note"] = (f"Worktree archived to {ref} but kept at {path} ({why}); "
                           f"branch {info.get('branch')} kept.")
    return payload


def build_worktree_context_note(info: dict[str, str]) -> str:
    """Context block telling the child to work inside its isolated worktree."""
    return (
        "\n\n[WORKTREE ISOLATION] You are working in an isolated git worktree "
        f"at: {info.get('path')}\n"
        f"Your dedicated branch is: {info.get('branch')}\n"
        "All file edits and shell commands must happen inside this worktree directory (your "
        "terminal already starts there). Do NOT cd to the main repository checkout. Commit your "
        "changes to your branch when done; the parent agent will review and merge your branch. If "
        "you make no commits and leave the tree clean, the worktree is discarded automatically; "
        "otherwise it is archived (restorable) and removed when you finish."
    )
