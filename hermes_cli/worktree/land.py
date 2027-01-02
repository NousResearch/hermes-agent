"""Land finished branches one at a time on a tested integration branch (``hermes worktree land``).

Merges are computed in the object store (``git merge-tree`` + ``commit-tree``), so no checkout is ever
half merged. Only the check command needs files: it runs in one throw-away worktree under the Hermes cache
folder, put back to a clean checkout of the exact commit before every run. It is outside the repository and
holds no link into it, so a check can neither change the user's files nor find a dependency there that the
branch does not bring. The integration branch is created once, at the end, from a commit whose every step
passed the check; the user's checkout, its branch and every remote are only read.

While a run is going, ``<git dir>/hermes-land/run.json`` names its worktree and the trees that passed. Only a
run that was cut off leaves that file behind: the next one removes the worktree named there and, for the same
command, takes over those passes. The merge commits are a pure function of the inputs, so it ends on the same commit.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

_GIT_TIMEOUT = 120
_TAIL_CHARS = 3000
BRANCH_PREFIX = "hermes-land/"


class LandError(Exception):
    """The run cannot start or go on; no branch was made."""


@dataclass
class Candidate:
    """A branch to land. ``uncommitted`` says where edits that are not part of it still are."""
    branch: str
    tip: str = ""
    subagent_id: str = ""
    uncommitted: str = ""


@dataclass
class CheckRun:
    passed: bool
    exit_code: Optional[int] = 0
    timed_out: bool = False
    seconds: float = 0.0
    output: str = ""
    reused: bool = False  # taken over from the run that was cut off


@dataclass
class LeftOut:
    """``kind``: conflict, red, together, stale_base; for a subagent's branch also unfinished, uncommitted, gone.
    ``clashes_with`` of together: one branch when that pair fails by itself, several when only all of them do."""
    branch: str
    kind: str
    tip: str = ""
    subagent_id: str = ""
    uncommitted: str = ""
    files: list[str] = field(default_factory=list)
    clashes_with: list[str] = field(default_factory=list)
    output: str = ""
    detail: str = ""


@dataclass
class Report:
    base: str
    base_commit: str
    check: str
    status: str = "nothing_landed"  # landed, partly_landed, nothing_landed, up_to_date, base_red
    branch: str = ""
    head: str = ""
    landed: list[dict[str, Any]] = field(default_factory=list)
    left_out: list[LeftOut] = field(default_factory=list)
    already_in: list[str] = field(default_factory=list)
    not_tried: list[str] = field(default_factory=list)
    base_output: str = ""
    folders_left_out: list[str] = field(default_factory=list)  # listed in .worktreeinclude, not in the check's checkout
    checks_run: int = 0
    checks_reused: int = 0


class Lane:
    """One landing run's git access and its throw-away checkout. *here* is the checkout whose repository is
    used (read only)."""

    def __init__(self, here: str, check: str, timeout: float, say: Callable[[str, dict], None]):
        from hermes_cli._subprocess_compat import workspace_git, workspace_git_requirement
        if not os.path.isdir(here):
            raise LandError(f"{here} is not a folder")
        guarded = workspace_git(here, worktree_add=True)
        if guarded is None:
            raise LandError(f"{workspace_git_requirement(here) or 'a readable git filter configuration'} is required")
        self.here, self.command, self.timeout, self.say = here, check, timeout, say
        self._git_path, self._env = guarded
        self.here = self.out("rev-parse", "--show-toplevel")
        common = Path(self.out("rev-parse", "--path-format=absolute", "--git-common-dir"))
        self.state_dir = common / "hermes-land"
        self.main_root = str(common.parent) if common.name == ".git" else self.here  # a submodule or bare repo: here
        from hermes_cli.worktree_ops import _path_is_within_root, _worktreeinclude_entries
        from hermes_constants import get_hermes_home
        self.cache = (get_hermes_home() / "cache" / "worktree-land").resolve()
        if _path_is_within_root(self.cache, Path(self.main_root).resolve()):
            raise LandError(f"the check needs a folder outside the repository, and {self.cache} is inside it")
        self.tree = self.cache / f"land-{uuid.uuid4().hex[:12]}"
        self.includes = _worktreeinclude_entries(self.here)
        self.local_files: list[str] = []  # the listed files to copy into every checkout (see choose_local_files)
        self.checks_run = self.checks_reused = 0
        self._seen: dict[str, CheckRun] = {}
        self._passed: list[str] = []  # trees, with those taken over
        self._taken_over: set[str] = set()

    # ── git ──
    def git(self, *args: str, cwd: Optional[str] = None, ok: Optional[Sequence[int]] = (0,)):
        """Run git without hooks or prompts; an exit code outside *ok* (None: any is fine) is a LandError."""
        from hermes_cli._subprocess_compat import harden_git_argv
        from utils.git import run_git
        res = run_git(harden_git_argv(args), cwd=cwd or self.here, env=self._env, timeout=_GIT_TIMEOUT,
                      git=self._git_path)
        if ok is not None and res.returncode not in ok:
            raise LandError(f"git {args[0]} failed: {(res.stderr or res.stdout).strip()[:400]}")
        return res

    def out(self, *args: str, cwd: Optional[str] = None) -> str:
        return self.git(*args, cwd=cwd).stdout.strip()

    def commit_of(self, rev: str) -> str:
        """The commit a branch name (before anything else of that name) or revision names, or ''."""
        for name in (f"refs/heads/{rev}", rev):
            res = self.git("rev-parse", "--verify", "--quiet", "--end-of-options", f"{name}^{{commit}}", ok=None)
            if res.returncode == 0:
                return res.stdout.strip()
        return ""

    def contains(self, commit: str, tip: str) -> bool:
        return self.git("merge-base", "--is-ancestor", tip, commit, ok=(0, 1)).returncode == 0

    def conflicts(self, ours: str, tip: str) -> tuple[str, list[str], str]:
        """``(merged tree, conflicting files, git's error)``; the tree is '' unless the merge is clean."""
        res = self.git("merge-tree", "--write-tree", "-z", "--name-only", "--no-messages", ours, tip, ok=None)
        tree, *files = res.stdout.split("\0")
        if res.returncode == 0:
            return tree.strip(), [], ""
        return "", sorted({f for f in files if f}), "" if res.returncode == 1 else res.stderr.strip()[:400]

    def merge(self, ours: str, branch: Candidate) -> tuple[str, list[str], str]:
        """``(merge commit, conflicting files, git's error)``. Same inputs, same commit: the dates come from the
        merged commits, so a repeated run names the commit it made before."""
        tree, files, error = self.conflicts(ours, branch.tip)
        if not tree:
            return "", files, error
        when = f"{max(int(self.out('show', '-s', '--format=%ct', rev)) for rev in (ours, branch.tip))} +0000"
        # The user's own git identity, which the guarded environment hides; a machine without one still lands.
        # Like the guarded one it must not follow an inherited GIT_DIR into another repository.
        args = ["commit-tree", "--no-gpg-sign", tree, "-p", ours, "-p", branch.tip, "-m", f"Land {branch.branch}"]
        from terminal_backends.local_env_policy import strip_git_repo_location_env
        from utils.git import run_git
        env = {**strip_git_repo_location_env(dict(os.environ)), "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when}
        for identity in ([], ["-c", "user.name=Hermes", "-c", "user.email=hermes@localhost"]):
            res = run_git([*identity, *args], cwd=self.here, env=env, timeout=_GIT_TIMEOUT, git=self._git_path)
            if res.returncode == 0:
                return res.stdout.strip(), [], ""
        raise LandError(f"git commit-tree failed: {res.stderr.strip()[:400]}")

    def note_uncommitted(self, branches: Sequence[Candidate]) -> None:
        """Note on each branch the worktree that has it checked out with edits not committed to it."""
        where, path = {}, ""
        for line in self.out("worktree", "list", "--porcelain").splitlines():
            if line.startswith("worktree "):
                path = line[9:]
            elif line.startswith("branch refs/heads/"):
                where[line[18:]] = path
        for branch in branches:
            path = where.get(branch.branch, "")
            if path and os.path.isdir(path) and self.git("status", "--porcelain", cwd=path, ok=None).stdout.strip():
                branch.uncommitted = path

    # ── the throw-away checkout ──
    def _checkout(self, commit: str) -> None:
        """A clean checkout of *commit*: nothing an earlier check built or left behind can turn this one green."""
        tree = str(self.tree)
        if not (self.tree / ".git").is_file() \
                or self.git("checkout", "--quiet", "--force", "--detach", commit, cwd=tree, ok=None).returncode \
                or self.git("clean", "-ffdxq", cwd=tree, ok=None).returncode:
            self._remove_tree(self.tree)
            self.cache.mkdir(parents=True, exist_ok=True)
            self.git("worktree", "add", "--quiet", "--force", "--detach", tree, commit)
        self._copy_local_files()

    def choose_local_files(self, base: str) -> None:
        """Settle which single files of ``.worktreeinclude`` are copied: those git tracks neither in the user's
        checkout nor in *base*. A tracked one comes from the branch, and where a branch deleted it, it stays gone."""
        from hermes_cli.worktree_ops import _path_is_within_root
        roots = [Path(root).resolve() for root in (self.here, self.main_root)]
        for entry in self.includes:
            source = Path(self.here) / entry
            if source.is_file() and any(_path_is_within_root(source.resolve(), root) for root in roots) \
                    and not self.out("ls-files", f"--with-tree={base}", "--", f":(top,literal){Path(entry).as_posix()}"):
                self.local_files.append(entry)

    def _copy_local_files(self) -> None:
        """Copy them into the clean checkout, except over a file the branch has started to track."""
        from hermes_cli.worktree_ops import _path_is_within_root
        for entry in self.local_files:
            target = self.tree / entry
            if os.path.lexists(target) or not _path_is_within_root(target.resolve(), self.tree):
                continue
            with suppress(FileExistsError, FileNotFoundError, NotADirectoryError):
                # the branch tracks a file where the folder would go, or the user's file is gone by now
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(Path(self.here) / entry, target)

    def _remove_tree(self, tree: Path) -> None:
        self.git("worktree", "remove", "--force", "--force", str(tree), ok=None)
        shutil.rmtree(tree, ignore_errors=True)

    # ── this run's record ──
    def begin(self) -> None:
        """Clear up after a run that was cut off, take over what it passed, and record this one."""
        from utils import read_json_or_empty
        before = read_json_or_empty(self.state_dir / "run.json")
        name = str(before.get("tree") or "")
        if name.startswith("land-") and name == Path(name).name:
            self._remove_tree(self.cache / name)
        if before.get("check") == self.command and isinstance(before.get("passed"), list):
            self._passed = before["passed"]
            self._taken_over = set(self._passed)
        self._record()

    def _record(self) -> None:
        from utils import atomic_json_write
        atomic_json_write(self.state_dir / "run.json",
                          {"tree": self.tree.name, "check": self.command, "passed": self._passed})

    def end(self) -> None:
        self._remove_tree(self.tree)
        (self.state_dir / "run.json").unlink(missing_ok=True)

    # ── the check ──
    def check(self, commit: str, *, afresh: bool = False) -> CheckRun:
        """Run the check on *commit*. The same files are checked once per run; *afresh* also ignores a pass taken
        over from a run that was cut off."""
        tree = self.out("rev-parse", f"{commit}^{{tree}}")
        if tree in self._seen:
            return self._seen[tree]
        if tree in self._taken_over and not afresh:
            self.checks_reused += 1
            run = CheckRun(passed=True, reused=True)
        else:
            self._checkout(commit)
            self.checks_run += 1
            run = self._run()
            if run.passed:
                self._passed.append(tree)
                self._record()
        self._seen[tree] = run
        return run

    def _run(self) -> CheckRun:
        """The command in its own owned process group (Windows: its own job); output goes to a file, so a process
        it leaves behind cannot stall the wait. Whatever is left when it ends, times out or this process dies is
        killed: a server would hold this checkout and answer the next check."""
        from agent.verify.runner import project_command_env
        from hermes_cli._subprocess_compat import IS_WINDOWS, _close_job, kill_process_tree
        from hermes_cli.local_runtime.processes import spawn_server
        from hermes_cli.process_identity import spawn_owned, stop_owned_group_survivors
        started, finished, job = time.monotonic(), False, None
        with tempfile.TemporaryFile() as out:
            how: dict[str, Any] = dict(  # noqa: S604 -- the check the user typed for their own repository, like a terminal command
                shell=True, cwd=str(self.tree), env=project_command_env(), stdin=subprocess.DEVNULL, stdout=out,
                stderr=subprocess.STDOUT)
            if IS_WINDOWS:
                proc, job = spawn_server(self.command, **how)
            else:
                proc = spawn_owned(self.command, purpose="worktree land check", **how)
            try:
                proc.wait(timeout=self.timeout)
                finished = True
            except subprocess.TimeoutExpired:
                pass
            finally:
                if not finished:
                    kill_process_tree(proc)
                _close_job(job)
                stop_owned_group_survivors(proc.pid, proc=proc)
            out.seek(max(0, out.seek(0, os.SEEK_END) - _TAIL_CHARS))
            tail = out.read().decode("utf-8", "replace").strip()
        code = proc.returncode if finished else None
        return CheckRun(passed=code == 0, exit_code=code, timed_out=not finished, output=tail,
                        seconds=round(time.monotonic() - started, 1))


def _left(branch: Candidate, kind: str, **found: Any) -> LeftOut:
    return LeftOut(branch=branch.branch, kind=kind, tip=branch.tip, subagent_id=branch.subagent_id,
                   uncommitted=branch.uncommitted, **found)


def _why_conflict(lane: Lane, base: str, landed: list[Candidate], branch: Candidate, files: list[str],
                  error: str) -> LeftOut:
    """A conflict with the base itself means the branch started from an older one; else name the landed
    branches it conflicts with pairwise, or, when only their sum conflicts, those that changed the files."""
    base_files = lane.conflicts(base, branch.tip)[1]
    if base_files:
        return _left(branch, "stale_base", files=base_files)
    partners = [other.branch for other in landed if set(lane.conflicts(other.tip, branch.tip)[1]) & set(files)]
    if not partners and files:
        partners = [other.branch for other in landed if lane.out(
            "diff", "--name-only", f"{base}...{other.tip}", "--", *(f":(top,literal){f}" for f in files))]
    return _left(branch, "conflict", files=files, clashes_with=partners, detail=error)


def _why_red(lane: Lane, heads: list[str], landed: list[Candidate], branch: Candidate, combined: CheckRun) -> LeftOut:
    """Blame the branch only for what it does by itself: run the check on the base plus this branch alone."""
    base = heads[0]
    lane.say("alone", {"branch": branch.branch})
    alone = lane.check(lane.merge(base, branch)[0] or branch.tip)
    if alone.passed:
        return _left(branch, "together", clashes_with=_partners(lane, heads, landed, branch), output=combined.output,
                     detail=_outcome(lane, combined))
    stale = lane.out("merge-base", base, branch.tip) != base and lane.check(branch.tip).passed
    return _left(branch, "stale_base" if stale else "red", output=alone.output, detail=_outcome(lane, alone))


def _partners(lane: Lane, heads: list[str], landed: list[Candidate], branch: Candidate) -> list[str]:
    """Who *branch* fails with. Halving finds the landed branch whose arrival turns it red (it passes on
    ``heads[0]`` and fails on the last), and that one is named alone only if the check also fails on the base with
    just those two. Otherwise: the landed branches up to there, with which the check did fail."""
    low, high = 0, len(landed)
    while high - low > 1:
        middle = (low + high) // 2
        commit = lane.merge(heads[middle], branch)[0]
        if not commit:
            break
        low, high = (middle, high) if lane.check(commit).passed else (low, middle)
    partner = landed[high - 1]
    with_partner = lane.merge(heads[0], partner)[0] if high - low == 1 else ""
    pair = lane.merge(with_partner, branch)[0] if with_partner else ""
    if pair and not lane.check(pair).passed:
        return [partner.branch]
    return [other.branch for other in landed[:high]]


def _outcome(lane: Lane, run: CheckRun) -> str:
    return f"timed out after {lane.timeout:g}s" if run.timed_out else f"exit {run.exit_code}"


def _publish(lane: Lane, head: str) -> str:
    """Create the integration branch at *head*. Its name carries the commit, so the same result is the same
    branch; one that exists and was moved since is refused, never overwritten."""
    name = f"{BRANCH_PREFIX}{head[:12]}"
    if lane.commit_of(name) != head:
        lane.git("update-ref", "-m", "hermes worktree land", f"refs/heads/{name}", head, "")
    return name


def land(lane: Lane, base: str, branches: Sequence[Candidate], left_out: Sequence[LeftOut] = ()) -> Report:
    """Land *branches* in order on *base*. *left_out*: branches the caller already ruled out, for the report."""
    if lane.git("merge-tree", "--write-tree", "HEAD", "HEAD", ok=None).returncode != 0:
        raise LandError("git 2.38 or newer and a repository with a commit are required")
    base_commit = lane.commit_of(base)
    if not base_commit:
        raise LandError(f"{base} does not name a commit")
    for branch in branches:
        branch.tip = lane.commit_of(branch.branch)
        if not branch.tip:
            raise LandError(f"{branch.branch} does not name a branch or commit")
    report = Report(base=base, base_commit=base_commit, check=lane.command, left_out=list(left_out),
                    folders_left_out=[entry for entry in lane.includes if (Path(lane.here) / entry).is_dir()])
    from hermes_cli.active_sessions import _FileLock
    lock = _FileLock(lane.state_dir / "lock", timeout=1)
    try:
        lock.__enter__()
    except RuntimeError as exc:
        raise LandError("another `hermes worktree land` is running in this repository") from exc
    try:
        lane.begin()
        lane.choose_local_files(base_commit)
        lane.note_uncommitted(branches)
        _land_in_order(lane, report, branches)
    finally:
        lane.end()
        lock.__exit__(None, None, None)
    report.checks_run, report.checks_reused = lane.checks_run, lane.checks_reused
    return report


def _land_in_order(lane: Lane, report: Report, branches: Sequence[Candidate]) -> None:
    if not branches:
        return
    lane.say("base", {"base": report.base})
    base_run = lane.check(report.base_commit, afresh=True)
    if not base_run.passed:
        report.status, report.base_output = "base_red", base_run.output or _outcome(lane, base_run)
        report.not_tried = [b.branch for b in branches]
        return
    heads, landed = [report.base_commit], []
    for number, branch in enumerate(branches, 1):
        if lane.contains(heads[-1], branch.tip):
            report.already_in.append(branch.branch)
            continue
        lane.say("trying", {"n": number, "total": len(branches), "branch": branch.branch})
        commit, files, error = lane.merge(heads[-1], branch)
        if not commit:
            report.left_out.append(_why_conflict(lane, report.base_commit, landed, branch, files, error))
            continue
        run = lane.check(commit)
        if not run.passed:
            report.left_out.append(_why_red(lane, heads, landed, branch, run))
            continue
        heads.append(commit)
        landed.append(branch)
        report.landed.append({"branch": branch.branch, "tip": branch.tip, "commit": commit, "seconds": run.seconds,
                              "reused": run.reused, "subagent_id": branch.subagent_id,
                              "uncommitted": branch.uncommitted})
    # A branch left out earlier may have come in underneath a later one that was built on it and fixed it.
    came_in = [left for left in report.left_out if left.tip and lane.contains(heads[-1], left.tip)]
    report.already_in += [left.branch for left in came_in]
    report.left_out = [left for left in report.left_out if left not in came_in]
    if landed:
        report.head, report.branch = heads[-1], _publish(lane, heads[-1])
        report.status = "partly_landed" if report.left_out else "landed"
    elif not report.left_out:
        report.status = "up_to_date"
