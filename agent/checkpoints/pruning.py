"""Checked history rewrites shared by snapshot limits and store maintenance."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Callable


class PruneError(RuntimeError):
    """Pruning stopped without permission to discard another snapshot."""


GC_PENDING_NAME = ".gc-pending"
LIMIT_TRAILER = "Hermes-Max-Snapshots"


def store_lock_path(base: Path) -> Path:
    base = base.resolve()
    return base.with_name(f".{base.name}.lock")


@contextmanager
def store_lock(base: Path, *, timeout: float = 0):
    """Serialize whole operations, including GC and clear, across processes. Waits up to ``timeout``
    seconds for the current holder; by default it refuses at once."""
    from hermes_cli.runtime_state import _lock

    base.parent.mkdir(parents=True, exist_ok=True)
    # Outside base so clear_all and legacy migration cannot replace its inode.
    fd = os.open(store_lock_path(base), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if not _lock(fd, wait=True, timeout=timeout):
            raise PruneError(f"checkpoint store is busy: {base}")
        yield
    finally:
        os.close(fd)


@dataclass(frozen=True)
class Pruner:
    run_git: Callable
    store: Path
    cwd: str
    timeout: int
    dir_size: Callable[[Path], int]
    refs_prefix: str

    def _git(self, args: list[str], **kwargs) -> str:
        ok, output, error = self.run_git(args, self.store, self.cwd, **kwargs)
        if not ok:
            raise PruneError(f"checkpoint {args[0]} failed: {error}")
        return output

    def reclaim(self) -> None:
        """Full ``git gc`` — tens of seconds on a GB store, so only the periodic prune calls it.
        A ref rewrite that ran without it leaves a marker so the next prune reclaims."""
        self._git(["reflog", "expire", "--expire=now", "--all"])
        self._git(["gc", "--prune=now", "--quiet"], timeout=self.timeout * 3)
        # Bare stores must remain usable when gc packs all refs.
        for name in ("refs/heads", "branches"):
            (self.store / name).mkdir(parents=True, exist_ok=True)
        try:
            (self.store / GC_PENDING_NAME).unlink()
        except OSError:
            pass

    def gc_pending(self) -> bool:
        return (self.store / GC_PENDING_NAME).exists()

    def _mark_gc_pending(self) -> None:
        try:
            (self.store / GC_PENDING_NAME).touch()
        except OSError:
            pass

    def _commits(self, ref: str) -> list[str]:
        commits = self._git(["rev-list", "--reverse", ref]).splitlines()
        if not commits:
            raise PruneError(f"checkpoint ref has no readable history: {ref}")
        return commits

    def _rewrite(self, ref: str, original: list[str], keep: list[str], *, gc: bool) -> None:
        parent = None
        for sha in keep:
            metadata = self._git(["log", "-1", "--format=%T%x00%aI%x00%cI%x00%B", sha])  # whole body: keeps the take-time line
            fields = metadata.split("\x00", 3)
            if len(fields) != 4:
                raise PruneError(f"invalid checkpoint metadata: {sha}")
            tree, author_date, committer_date, message = fields
            args = ["commit-tree", tree, "--no-gpg-sign", "-m", message]
            if parent is not None:
                args += ["-p", parent]
            parent = self._git(args, extra_env={"GIT_AUTHOR_DATE": author_date, "GIT_COMMITTER_DATE": committer_date})
            if not parent:
                raise PruneError("commit-tree returned no checkpoint identity")
        if parent is None:
            raise PruneError("cannot remove a project's last snapshot")
        # Never overwrite a snapshot published since we read this history.
        self._git(["update-ref", ref, parent, original[-1]])
        if gc:
            self.reclaim()
        else:
            self._mark_gc_pending()

    def _history(self, ref: str) -> tuple[list[str], int]:
        """Read IDs and writer policy in one walk. Mixed or legacy history has no proven slack."""
        raw = self._git(["log", "--reverse", "-z", "--format=%H%x00%B", ref])
        fields = raw.removesuffix("\x00").split("\x00")
        if len(fields) % 2:
            raise PruneError(f"invalid checkpoint history: {ref}")
        commits = fields[::2]
        prefix = f"\n{LIMIT_TRAILER}: "
        _, sep, value = fields[-1].rstrip().rpartition(prefix)
        try:
            limit = int(value) if sep else 0
        except ValueError:
            return commits, 0
        if limit <= 0:
            return commits, 0
        if not all(body.rstrip().endswith(f"{prefix}{limit}") for body in fields[1::2]):
            return commits, 0
        return commits, limit

    def trim(self, ref: str, keep_count: int) -> None:
        """The writer owns count retention, as before batching. A frozen reader with a
        larger window does not pin extra commits. Until the whole retained history agrees
        on one policy, apply the old eager trim rather than create ambiguous headroom."""
        commits, limit = self._history(ref)
        keep_count = max(1, keep_count)
        slack = keep_count // 5 if limit == keep_count else 0
        if len(commits) > keep_count + slack:
            self._rewrite(ref, commits, commits[-keep_count:], gc=False)

    def _drop_headroom(self, refs: list[str]) -> bool:
        """Cut each ref back to the one limit its whole history records. The caller's own count has no
        say: it may be missing, invalid or another writer's, and passing over proven slack for that
        costs a listed snapshot instead. Unproven history reads as limit 0, which no length satisfies."""
        dropped = False
        for ref in refs:
            commits, limit = self._history(ref)
            if limit < len(commits) <= limit + limit // 5:
                self._rewrite(ref, commits, commits[-limit:], gc=False)
                dropped = True
        return dropped

    def drop_one_round(self, cap_bytes: int) -> bool:
        """Over the cap on the take path: drop the oldest snapshot of every project once and
        defer the gc. A rewrite's objects stay on disk until that gc, so while one is pending
        the size cannot have moved and another round is judged on a stale number: dropping
        anyway flattened every project to one snapshot within a few takes (#138039). The
        periodic prune reclaims first and then enforces the cap on the compacted store.
        Giving up count headroom is the round when there is any; returns whether it was this one, the
        round that costs listed snapshots."""
        if cap_bytes <= 0 or self.gc_pending() or self.dir_size(self.store) <= cap_bytes:
            return False
        refs = self._git(["for-each-ref", "--format=%(refname)", self.refs_prefix]).splitlines()
        if self._drop_headroom(refs):
            return False
        changed = False
        for ref in refs:
            commits = self._commits(ref)
            if len(commits) > 1:
                self._rewrite(ref, commits, commits[1:], gc=False)
                changed = True
        return changed

    def enforce_size(self, cap_bytes: int, keep_count: int = 0) -> bool:
        """Periodic prune: gc per round (the measurement only moves after a repack) until the
        store fits. Returns whether it did; a failed Git step raises immediately. ``keep_count``, the
        caller's configured count, decides nothing: each ref's own record says what is headroom."""
        if cap_bytes <= 0 or self.dir_size(self.store) <= cap_bytes:
            return True
        self.reclaim()
        if self.dir_size(self.store) <= cap_bytes:
            return True
        refs = self._git(["for-each-ref", "--format=%(refname)", self.refs_prefix]).splitlines()
        if self._drop_headroom(refs):
            self.reclaim()
            if self.dir_size(self.store) <= cap_bytes:
                return True
        # Keep the existing round-robin policy, remeasure after EACH rewrite.
        # Twenty rounds bound maintenance when many large histories remain.
        for _ in range(20):
            changed = False
            for ref in refs:
                commits = self._commits(ref)
                if len(commits) <= 1:
                    continue
                self._rewrite(ref, commits, commits[1:], gc=True)
                changed = True
                if self.dir_size(self.store) <= cap_bytes:
                    return True
            if not changed:
                break
        return False
