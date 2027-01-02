"""Checked history rewrites shared by snapshot limits and store maintenance."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Callable


class PruneError(RuntimeError):
    """Pruning stopped without permission to discard another snapshot."""


GC_PENDING_NAME = ".gc-pending"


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

    def trim(self, ref: str, keep_count: int) -> None:
        """Snapshot-count budget on the checkpoint-take path: rewrites the ref, defers the gc."""
        commits = self._commits(ref)
        keep_count = max(1, keep_count)
        if len(commits) > keep_count:
            self._rewrite(ref, commits, commits[-keep_count:], gc=False)

    def drop_one_round(self, cap_bytes: int) -> bool:
        """Over the cap on the take path: drop the oldest snapshot of every project once and
        defer the gc. A rewrite's objects stay on disk until that gc, so while one is pending
        the size cannot have moved and another round is judged on a stale number: dropping
        anyway flattened every project to one snapshot within a few takes (#138039). The
        periodic prune reclaims first and then enforces the cap on the compacted store."""
        if cap_bytes <= 0 or self.gc_pending() or self.dir_size(self.store) <= cap_bytes:
            return False
        changed = False
        for ref in self._git(["for-each-ref", "--format=%(refname)", self.refs_prefix]).splitlines():
            commits = self._commits(ref)
            if len(commits) > 1:
                self._rewrite(ref, commits, commits[1:], gc=False)
                changed = True
        return changed

    def enforce_size(self, cap_bytes: int) -> bool:
        """Periodic prune: drop the oldest snapshot round-robin until the store fits. The size on
        disk only moves after a gc, so each drop is counted by the bytes it frees, and the gc runs
        once that estimate fits; a gc per drop made a store of many small snapshots run one full
        gc per snapshot (#175156). A Git that cannot list what a drop frees keeps the gc per drop.
        Returns whether it fits; a failed Git step raises immediately."""
        if cap_bytes <= 0 or self.dir_size(self.store) <= cap_bytes:
            return True
        self.reclaim()
        estimate = self.dir_size(self.store)
        if estimate <= cap_bytes:
            return True
        refs = self._git(["for-each-ref", "--format=%(refname)", self.refs_prefix]).splitlines()
        counts = self._counts_freed_bytes()
        sizes = self._object_sizes() if counts else None
        # Same order, bound and remeasure as before: twenty rounds bound the drops, a gc runs only
        # when the estimate fits, so never more often than one per drop, and the store is judged
        # on a measured size after every gc.
        idle = 0
        dirty = False
        for step in range(20 * len(refs)):
            if idle >= len(refs):
                break  # a whole round found nothing left to drop
            ref = refs[step % len(refs)]
            commits = self._commits(ref)
            if len(commits) <= 1:
                idle += 1
                continue
            idle = 0
            self._rewrite(ref, commits, commits[1:], gc=False)
            dirty = True
            if sizes is not None:
                estimate -= self._freed_bytes(commits[0], sizes)
                if estimate > cap_bytes:
                    continue
            self.reclaim()
            dirty = False
            estimate = self.dir_size(self.store)
            if estimate <= cap_bytes:
                return True
            sizes = self._object_sizes() if counts else None
        if dirty or self.gc_pending():
            self.reclaim()
        return self.dir_size(self.store) <= cap_bytes

    def _counts_freed_bytes(self) -> bool:
        """``rev-list --no-object-names`` came with Git 2.23. Asked by version, so a Git step that
        really fails is never taken for an old Git and still stops the prune."""
        version = re.search(r"(\d+)\.(\d+)", self._git(["--version"]))
        return version is not None and (int(version[1]), int(version[2])) >= (2, 23)

    def _object_sizes(self) -> _Sizes:
        """On-disk size of every object, read once per gc, and what each object and each commit
        holds in the files a gc writes beside the pack: pack and reverse indexes per object, the
        commit-graph per commit. Left out, those made the estimate fall short, and a prune
        dropped more history than a gc per drop would have."""
        listing = self._git(["cat-file", "--batch-all-objects",
                             "--batch-check=%(objectname) %(objecttype) %(objectsize:disk)"],
                            timeout=self.timeout * 3)
        sizes, commits = {}, set()
        for line in listing.splitlines():
            name, kind, size = (line.split(" ") + ["", ""])[:3]
            if not size.isdigit():
                raise PruneError(f"unreadable checkpoint object size: {line!r}")
            sizes[name] = int(size)
            if kind == "commit":
                commits.add(name)
        objects = self.store / "objects"
        files = [path for path in [*(objects / "pack").iterdir(), *(objects / "info").rglob("*")]
                 if path.is_file() and path.suffix != ".pack"]
        graph = sum(path.stat().st_size for path in files if path.name.startswith(("commit-graph", "graph-")))
        rest = sum(path.stat().st_size for path in files) - graph
        return _Sizes(sizes, commits, rest / max(1, len(sizes)), graph / max(1, len(commits)))

    def _freed_bytes(self, dropped: str, sizes: _Sizes) -> int:
        """Bytes a gc frees once ``dropped``'s ref is rewritten past it: the objects no ref reaches
        any more, as a set difference, because ``rev-list --objects <c> --not --all`` subtracts
        only the trees of boundary commits and the rewritten ref starts a new root."""
        # A whole-store walk, as long as a gc's: give it the gc's time.
        live = self._oids(["rev-list", "--objects", "--no-object-names", "--all"], timeout=self.timeout * 3)
        freed = self._oids(["rev-list", "--objects", "--no-object-names", dropped]) - live
        total = _DROP_MARGIN
        for name in freed:
            size = sizes.objects.get(name)
            commit = name in sizes.commits or size is None  # unlisted: a commit an earlier drop rewrote
            if size is None:
                try:
                    size = (self.store / "objects" / name[:2] / name[2:]).stat().st_size
                except OSError:
                    size = 0
            total += size + sizes.per_object + (sizes.per_commit if commit else 0)
        return round(total)

    def _oids(self, args: list[str], **kwargs) -> set[str]:
        """Object ids only: with names, a path holding a newline could add a line of its own."""
        return {token for token in self._git(args, **kwargs).split() if _OID.fullmatch(token)}


_OID = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")

# Per drop, on top of the counted bytes: rounding and per-file trailers. An estimate that runs
# high costs at most an early gc; one that runs low drops history the old gc per drop kept.
_DROP_MARGIN = 128


@dataclass(frozen=True)
class _Sizes:
    objects: dict[str, int]
    commits: set[str]
    per_object: float
    per_commit: float
