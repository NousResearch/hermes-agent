"""Git working-tree probing for the gateway: run git, resolve repo roots, fold linked worktrees.
Probing runs where the gateway runs (covers remote backends). Roots go through a thread-safe
single-flight cache so concurrent identical probes share one ``git`` spawn: positives live for the
process, negatives (not a repo / deleted dir) for ``_NEG_TTL`` — hundreds of non-git session cwds
would otherwise re-spawn ``git`` on every sidebar open, while the TTL keeps ``git init`` re-probable."""

from __future__ import annotations

import os
import re
import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor

from hermes_cli._subprocess_compat import bounded_git_probe

_GIT_TIMEOUT = 1.5
_WARM_WORKERS = 8
_NEG_TTL = 30.0  # "not a git repo" TTL: a fresh `git init` shows within seconds


def run_git(cwd: str, *args: str) -> str:
    """``git -C <cwd> <args>`` → stripped stdout, or ``""`` on any failure. ``bounded_git_probe``
    bounds post-kill cleanup on Windows (a killed git's suspended descendant held the pipes).

    Uses the shared :func:`bounded_git_probe` so the post-kill cleanup is bounded on Windows — a plain
    ``subprocess.run(timeout=...)`` here deadlocked Desktop session readiness when a killed git left a
    suspended descendant holding the pipe handles (issue #68609).
    """
    # A missing dir can only fail at the price of a fork; deleted worktrees dominate a long
    # session history's cwds, so the stat pays off.
    if not cwd or not os.path.isdir(cwd):
        return ""
    return bounded_git_probe(["git", "-C", cwd, *args], timeout=_GIT_TIMEOUT)


def branch(cwd: str) -> str:
    return run_git(cwd, "branch", "--show-current") or run_git(cwd, "rev-parse", "--short", "HEAD")


class _RootCache:
    """Thread-safe, single-flight cache of git-root probes: positives live for
    the process, negatives for ``_NEG_TTL``; followers wait on the leader."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._roots: dict[str, str] = {}
        self._neg: dict[str, float] = {}  # key -> monotonic expiry
        self._inflight: dict[str, threading.Event] = {}

    def invalidate(self) -> None:
        with self._lock:
            self._roots.clear()
            self._neg.clear()
            self._inflight.clear()

    def unsettled(self, cwds: list[str]) -> list[str]:
        """``cwds`` whose :func:`resolve` could still spawn ``git``: not a fresh negative and not a
        positive with its common root cached. One lock pass, so an all-warm call schedules nothing."""
        now = time.monotonic()
        with self._lock:
            roots, neg = self._roots, self._neg
            return [
                cwd
                for cwd in cwds
                if neg.get(cwd, 0.0) <= now
                and not (cwd in roots and (f"common:{cwd}" in roots or neg.get(f"common:{cwd}", 0.0) > now))
            ]

    def cached_pair(self, cwd: str) -> dict[str, str] | None:
        """One snapshot. Never start a probe or join one that might be blocked on a share."""
        with self._lock:
            checkout = self._roots.get(cwd)
            common = self._roots.get(f"common:{cwd}")
        if checkout and common:
            return {"worktree_root": checkout, "repo_root": common}
        return None

    def resolve(self, key: str, probe) -> str:
        while True:
            with self._lock:
                if hit := self._roots.get(key):
                    return hit
                expiry = self._neg.get(key)
                if expiry is not None:
                    if expiry > time.monotonic():
                        return ""  # recent "not a repo": trust it briefly
                    del self._neg[key]  # TTL elapsed: re-probe (may be a repo now)
                gate = self._inflight.get(key)
                leader = gate is None
                if leader:
                    gate = self._inflight[key] = threading.Event()
            if not leader:  # another thread is probing this key — wait, then re-read
                gate.wait(timeout=_GIT_TIMEOUT + 0.5)
                continue
            value = ""
            try:
                value = probe()
            finally:
                with self._lock:
                    if value:
                        self._roots[key] = value
                    else:
                        self._neg[key] = time.monotonic() + _NEG_TTL
                    self._inflight.pop(key, None)
                gate.set()
            return value


_cache = _RootCache()


def invalidate() -> None:
    """Drop cached roots after a known mutation (e.g. a worktree was added)."""
    _cache.invalidate()


def repo_root(cwd: str) -> str:
    """Top-level git repo root for ``cwd`` (``""`` when not a repo)."""
    return _cache.resolve(checkout_key(cwd), lambda: run_git(cwd, "rev-parse", "--show-toplevel")) if cwd else ""


def common_repo_root(cwd: str) -> str:
    """The MAIN (common) repo root for ``cwd``, folding linked worktrees: ``--show-toplevel`` is a
    linked worktree's OWN root; the parent of the shared ``--git-common-dir`` is the one true root
    (fallback: toplevel). Normalized to git's forward-slash spelling so it compares equal to
    :func:`repo_root` (native ``\\`` on Windows made the main checkout look like a worktree)."""
    # Checking the (warmed, negative-cached) toplevel first spares every non-repo cwd a second
    # `git` spawn the parallel warm can't absorb.
    if not cwd or not repo_root(cwd):
        return ""

    def _probe() -> str:
        gitdir = run_git(cwd, "rev-parse", "--path-format=absolute", "--git-common-dir")
        if gitdir:
            gitdir = os.path.normpath(gitdir) if is_unc_path(gitdir) else os.path.realpath(gitdir)
            if os.path.basename(gitdir) == ".git":
                return os.path.dirname(gitdir).replace(os.sep, "/")
            # Submodules and separate Git directories name metadata, not the checkout.
            return repo_root(cwd)
        # A failed second probe on a share does not prove this is the main checkout.
        return "" if is_unc_path(cwd) else repo_root(cwd)

    return _cache.resolve(f"common:{checkout_key(cwd)}", _probe)


def is_unc_path(path: str) -> bool:
    """Recognize network shares without opening them. POSIX //paths have no drive."""
    if not path or path[0] not in ("/", "\\"):
        return False
    drive = os.path.splitdrive(path)[0].replace("/", "\\")
    if drive.startswith(("\\\\?\\", "\\\\.\\")):
        # Extended UNC paths name shares, but \\?\C: is still a local drive.
        return drive[4:].partition("\\")[0].lower() == "unc"
    return drive.startswith("\\\\")


def root_key(path: str) -> str:
    """Match Windows share spellings without changing the display path or probing it."""
    if not is_unc_path(path):
        return path
    key = os.path.normcase(os.path.normpath(path))
    # Windows file pickers may use the extended namespace for Git's ordinary share.
    if key.startswith(("\\\\?\\unc\\", "\\\\.\\unc\\")):
        key = "\\\\" + key[8:]
    return re.sub(r"^\\\\wsl\$(?=\\)", lambda _: r"\\wsl.localhost", key)


def checkout_key(path: str) -> str:
    """UNC servers and shares ignore case, but folders on the share may not."""
    if not is_unc_path(path):
        return path
    drive, tail = os.path.splitdrive(os.path.normpath(path))
    return root_key(drive) + tail


def checkout_fields(cwd: str, root: str) -> dict[str, str]:
    """Snapshot a successful explicit lookup for the session's generation-fenced write."""
    if root and is_unc_path(cwd):
        pair = _cache.cached_pair(checkout_key(cwd))
        if pair and pair["repo_root"] == root:
            return {"git_worktree_root": pair["worktree_root"]}
    return {}


def needs_git_metadata(row) -> bool:
    """A user opening a chat on a share can fill in a checkout missing from older versions."""
    return not (row.git_branch and row.git_repo_root) or (
        is_unc_path(row.cwd) and not row.git_worktree_root
    )


def history_resolver(persistence, sessions, extra_paths=()):
    """Reuse known checkout roots without probing shares or crossing profiles."""
    if os.name != "nt" or persistence is None:
        return resolve
    if not any(is_unc_path(s.get("cwd") or "") for s in sessions) and not any(map(is_unc_path, extra_paths)):
        return resolve
    # A checkout can be reused by a different repository. Retain both
    # identities so each chat can select the one its own metadata recorded.
    pairs: dict[str, dict[str, dict[str, str] | None]] = {}
    for row in persistence.sessions.saved_checkouts():
        root, checkout = row.git_repo_root, row.git_worktree_root
        if not root or not checkout or not is_unc_path(checkout):
            continue
        top, owner = checkout_key(checkout), checkout_key(root)
        pair = {"repo_root": root, "worktree_root": checkout}
        for key in (checkout_key(row.cwd or ""), top):
            owners = pairs.setdefault(key, {})
            previous = owners.setdefault(owner, pair)
            if previous and checkout_key(previous["worktree_root"]) != top:
                owners[owner] = None

    def lookup(path):
        if not is_unc_path(path):
            return resolve(path)
        key = folder = checkout_key(path)
        while True:
            owners = pairs.get(key)
            if owners:
                # Only a known checkout root can claim subfolders.
                if key != folder:
                    owners = {k: p for k, p in owners.items() if p and checkout_key(p["worktree_root"]) == key}
                if len(owners) > 1:
                    return {"by_repo": owners}
                if owners:
                    return next(iter(owners.values()))
            cached = _cache.cached_pair(key)
            if cached and (key == folder or checkout_key(cached["worktree_root"]) == key):
                return cached
            parent = os.path.dirname(key)
            if parent == key or os.path.basename(key) in {".worktrees", ".claude"}:
                return None
            key = parent

    return lookup


def resolve(cwd: str) -> dict | None:
    """Inject-able resolver for ``project_tree.build_tree``: ``{repo_root: <common root>,
    worktree_root: <this checkout>}`` or None outside a repo (equal roots = main checkout)."""
    # History reads can fall back to the saved root. Even the isdir before
    # Git's timeout can block on an offline share or wake a WSL distribution.
    if is_unc_path(cwd):
        return _cache.cached_pair(checkout_key(cwd))
    worktree_root = repo_root(cwd)
    if not worktree_root:
        return None
    return {"repo_root": common_repo_root(cwd) or worktree_root, "worktree_root": worktree_root}


_warm_pool: ThreadPoolExecutor | None = None
_warm_pool_lock = threading.Lock()


def _reset_after_fork() -> None:
    # Parent workers cannot release inherited locks or signal outstanding probes.
    global _warm_pool, _warm_pool_lock, _cache
    _warm_pool = None
    _warm_pool_lock = threading.Lock()
    _cache = _RootCache()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def _warm_executor() -> ThreadPoolExecutor:
    """One lazy bounded probe pool for every warm call (was a fresh pool per call)."""
    global _warm_pool
    with _warm_pool_lock:
        if _warm_pool is None:
            _warm_pool = ThreadPoolExecutor(max_workers=_WARM_WORKERS, thread_name_prefix="git-warm")
        return _warm_pool


def warm_roots(cwds: Iterable[str]) -> None:
    """Pre-resolve many cwds' roots in parallel (bounded) so a cold first paint
    doesn't serialize one git spawn per session cwd; results land in the cache.
    Already-settled cwds are dropped first, so a warm sidebar refresh submits no work."""
    paths = sorted({(cwd or "").strip() for cwd in cwds} - {""})
    pending = _cache.unsettled([path for path in paths if not is_unc_path(path)])
    if not pending and len(paths) > 1:
        # A cached batch no longer waits on probe workers. Give the gateway loop
        # a chance to acquire the GIL between CPU-bound phases of the tree build.
        time.sleep(0)
    if len(pending) == 1:
        resolve(pending[0])
    elif pending:
        list(_warm_executor().map(resolve, pending))
