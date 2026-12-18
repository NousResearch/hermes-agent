"""Backend git operations for the desktop coding rail + review pane.

Mirrors the desktop's Electron-local git ops over the dashboard's authenticated
REST surface so a *remote* gateway acts on the right filesystem. Shells out to
system ``git`` (and ``gh`` for PRs). Reads degrade to ``None``/empty on a
non-repo; mutations raise so the renderer can toast. ``cwd`` is already hardened.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path

from agent.file_safety import HOME_CREDENTIAL_DIRS, is_credential_name
from hermes_cli._subprocess_compat import (
    FILTER_DISCOVERY_FAILED,
    UPLOAD_PACK_ARGS,
    _git_argv0_unusable,
    harden_git_argv,
    noninteractive_git_env,
    workspace_git,
)

_GIT_TIMEOUT = 30
_GH_TIMEOUT = 30
# How much of a failed gh command's stderr rides into the surfaced error. A
# toast can carry the informative tail; the full traceback helps nobody (#87731).
_GH_ERR_TAIL_CHARS = 400
_UNTRACKED_LINE_MAX_BYTES = 1024 * 1024
_UNTRACKED_SCAN_CAP = 500
_COMMIT_CONTEXT_DIFF_MAX_CHARS = 120_000
_COMMIT_CONTEXT_UNTRACKED_MAX = 80
_TRUNK_BRANCHES = ("main", "master")


def _run(argv: list[str], cwd: str, timeout: int, env: dict, *, input_text: str | None = None) -> subprocess.CompletedProcess | None:
    """Non-interactive subprocess (stdin nulled, prompts disabled): a credential prompt from
    ``fetch``/``push`` could never be answered from a REST request, so fail fast and surface
    the real auth error in the toast. None when the process could not run at all, including a
    git that is missing or is macOS's uninstalled CLT stub (launching it opens Apple's dialog)."""
    if _git_argv0_unusable(argv, env, cwd=cwd):
        return None
    try:
        return subprocess.run(
            argv, cwd=cwd, capture_output=True, text=True, encoding='utf-8',
            errors='replace', timeout=timeout, stdin=subprocess.DEVNULL if input_text is None else None, input=input_text, env=env,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _git_in(cwd: str, args: list[str], timeout: int, env: dict, git: str = "git") -> tuple[int, str, str]:
    proc = _run([git, *harden_git_argv(args)], cwd, timeout, env)
    if proc is None:
        return 1, "", "git invocation failed"
    return proc.returncode, proc.stdout, proc.stderr


def _git(cwd: str, args: list[str], *, timeout: int = _GIT_TIMEOUT) -> tuple[int, str, str]:
    """(returncode, stdout, stderr) of a READ-ONLY ``git`` call in ``cwd``; never raises on non-zero exit.

    Read-only calls (status, diff, log, rev-parse, ref listing, config reads) run under
    ``noninteractive_repo_git_env``: ``status``/``diff`` run the clean filter the repository names
    in ``.gitattributes`` on a stat-dirty file, and those commands are emptied. When the filters
    cannot be discovered git is not spawned and the result is ``(1, "", FILTER_DISCOVERY_FAILED)``.
    """
    guarded = workspace_git(cwd)
    if guarded is None:
        return 1, "", FILTER_DISCOVERY_FAILED
    return _git_in(cwd, args, timeout, guarded[1], guarded[0])


def _git_write(cwd: str, args: list[str], *, timeout: int = _GIT_TIMEOUT) -> tuple[int, str, str]:
    """``_git`` for a MUTATING call, and for the reads that decide one, under ``noninteractive_git_env``.

    Repository filters stay active: staging or checking out with an emptied clean/smudge filter
    would store or write unconverted content (encrypted files, large-file pointers).
    """
    return _git_in(cwd, args, timeout, noninteractive_git_env())


_GitRunner = Callable[..., tuple[int, str, str]]


def _git_out(cwd: str, args: list[str], *, run: _GitRunner = _git) -> str:
    """stdout of a git command, or "" on any failure. ``run`` is ``_git`` (read) or ``_git_write``."""
    code, out, _ = run(cwd, args)
    return out if code == 0 else ""


def _git_line(cwd: str, args: list[str], *, run: _GitRunner = _git) -> str:
    """Stripped stdout of a single-value git query ("" on failure)."""
    return _git_out(cwd, args, run=run).strip()


def _git_ok(cwd: str, args: list[str]) -> None:
    """Run a git mutation, raising RuntimeError with stderr on failure."""
    code, _, err = _git_write(cwd, args)
    if code != 0:
        raise RuntimeError(err.strip() or f"git {' '.join(args)} failed")


def _is_dir(cwd: str) -> bool:
    try:
        return Path(cwd).is_dir()
    except OSError:
        return False


def _status_z(cwd: str, *extra: str, run: _GitRunner = _git) -> tuple[int, str]:
    """(returncode, raw) of ``git status --porcelain=v2 -z``."""
    code, raw, _ = run(cwd, ["status", "--porcelain=v2", *extra, "-z"])
    return code, raw


def _origin_head(cwd: str, *, run: _GitRunner = _git) -> str:
    """Short name of origin's default branch (``main``), or "" without a remote."""
    return _git_line(cwd, ["symbolic-ref", "--quiet", "--short", "refs/remotes/origin/HEAD"], run=run)


def _origin_head_abbrev(cwd: str) -> str:
    return _git_line(cwd, ["rev-parse", "--abbrev-ref", "origin/HEAD"])


def _ref_exists(cwd: str, ref: str, *, run: _GitRunner = _git) -> bool:
    return run(cwd, ["rev-parse", "--verify", "--quiet", ref])[0] == 0


# ── shared helpers ───────────────────────────────────────────────────────────


def resolve_rename_path(raw: str) -> str:
    """``old => new`` (and ``dir/{old => new}/f``) → the NEW path, so a row addresses the real file."""
    path = str(raw or "").strip()
    if " => " not in path:
        return path
    head, _, tail = path.partition("{")
    if tail and "}" in tail:
        inner, _, suffix = tail.partition("}")
        _, _, to = inner.partition(" => ")
        return f"{head}{to}{suffix}".replace("//", "/")
    return path.split(" => ")[-1].strip()


def _numstat(cwd: str, args: list[str], *, run: _GitRunner = _git) -> dict[str, tuple[int, int]]:
    """``git diff --numstat`` → {path: (added, removed)}; binary files (``-``) → 0."""
    counts: dict[str, tuple[int, int]] = {}
    for line in _git_out(cwd, ["diff", "--numstat", *args], run=run).splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            added, removed = (0 if p == "-" else int(p or 0) for p in parts[:2])
            counts[resolve_rename_path(parts[2])] = (added, removed)
    return counts


def _row_file(root: str, rel: str) -> Path | None:
    """A review row's file on disk: rows are repository-root-relative (git status and diff print
    them that way from any subfolder), and only a file that really lives under that root is read
    (an absolute or ``..`` row, or a symlink pointing elsewhere, is not)."""
    if not rel or "\0" in rel or os.path.isabs(rel) or ".." in re.split(r"[\\/]", rel):
        return None
    try:
        real_root = Path(root).resolve(strict=True)
        target = (real_root / rel).resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    return target if target != real_root and target.is_relative_to(real_root) else None


def _untracked_insertions(root: str, rel: str) -> int:
    """Line count of an untracked file (+N for new files in the review tree). Binary/oversized → 0."""
    try:
        target = _row_file(root, rel)
        if target is None or not os.path.isfile(target) or target.stat().st_size > _UNTRACKED_LINE_MAX_BYTES:
            return 0
        data = target.read_bytes()
        if b"\0" in data:
            return 0
        lines = data.count(b"\n")
        return lines + 1 if data and not data.endswith(b"\n") else lines
    except OSError:
        return 0


def _revision_arg(ref: str) -> str:
    """A caller-supplied revision; one starting with ``-`` would be read as a git option."""
    if ref.startswith("-"):
        raise RuntimeError(f"Invalid revision: {ref}")
    return ref


def _branch_base(cwd: str) -> str | None:
    """Merge-base with the remote default branch for "all branch changes"."""
    head = _origin_head_abbrev(cwd)
    candidates = ([head] if head else []) + ["origin/main", "origin/master", "main", "master"]
    return next((b for b in (_git_line(cwd, ["merge-base", "HEAD", ref]) for ref in candidates) if b), None)


def _default_branch_name(cwd: str) -> str | None:
    """The repo's trunk name ("main"/"master"/…), preferring origin/HEAD."""
    head = _origin_head_abbrev(cwd)
    if head and head != "origin/HEAD":
        return head.split("/", 1)[-1]
    for ref in ("refs/heads/main", "refs/heads/master",
                "refs/remotes/origin/main", "refs/remotes/origin/master"):
        if _ref_exists(cwd, ref):
            return ref.split("/")[-1]
    return None


# ── porcelain v2 status parsing ──────────────────────────────────────────────


def _walk_entries(raw: str):
    """Yield (tag, xy, path) per changed file from porcelain-v2 ``-z`` output,
    skipping branch headers and rename/copy origin-path records."""
    records = iter(raw.split("\0"))
    for rec in records:
        tag = rec[0] if rec else ""
        if tag == "?":
            yield "?", "??", rec[2:]
        elif tag == "u":
            yield "u", rec.split(" ")[1], rec.split(" ", 10)[-1]
        elif tag in ("1", "2"):
            path = rec.split(" ", 8)[-1] if tag == "1" else rec.split(" ", 9)[-1]
            if tag == "2":
                next(records, None)  # rename/copy: the origin path is the next NUL record
            yield tag, rec.split(" ")[1], resolve_rename_path(path)


def _entry_staged(tag: str, xy: str) -> bool:
    """A tracked entry whose index (staged) code is set."""
    return tag in ("1", "2") and xy[0] not in (".", "?")


def _classify(tag: str, xy: str, path: str) -> dict:
    y = xy[1] if len(xy) > 1 else "."
    return {"path": path, "staged": _entry_staged(tag, xy),
            "unstaged": tag == "?" or (tag in ("1", "2") and y not in (".", "?")),
            "untracked": tag == "?", "conflicted": tag == "u"}


def _status_letter(tag: str, xy: str) -> str:
    if tag in ("?", "u"):
        return tag.upper()
    code = xy[0] if xy[0] != "." else (xy[1] if len(xy) > 1 else ".")
    return (code if code != "." else "M").upper()


# ── coding rail ──────────────────────────────────────────────────────────────


def repo_status(cwd: str) -> dict | None:
    """Compact working-tree status for the coding rail. None on a non-repo."""
    if not _is_dir(cwd):
        return None
    code, raw = _status_z(cwd, "--branch")
    if code != 0:
        return None

    branch: str | None = None
    detached = False
    ahead = behind = 0
    for rec in raw.split("\0"):
        if rec.startswith("# branch.head "):
            head = rec[len("# branch.head ") :]
            detached = head == "(detached)"
            branch = None if detached else head
        elif rec.startswith("# branch.ab "):
            for tok in rec.split()[2:]:
                if tok.startswith("+"):
                    ahead = int(tok[1:] or 0)
                elif tok.startswith("-"):
                    behind = int(tok[1:] or 0)

    files = [_classify(tag, xy, path) for tag, xy, path in _walk_entries(raw)]
    # +/- vs HEAD, then fold in untracked insertions (`git diff HEAD` ignores them, so a
    # new-file-only turn would read +0); bounded scan.
    counts = _numstat(cwd, ["HEAD"]).values()
    added = sum(a for a, _ in counts)
    added += sum(_untracked_insertions(cwd, f["path"]) for f in files[:_UNTRACKED_SCAN_CAP] if f["untracked"])
    return {
        "branch": branch, "defaultBranch": _default_branch_name(cwd), "detached": detached,
        "ahead": ahead, "behind": behind,
        **{flag: sum(f[flag] for f in files) for flag in ("staged", "unstaged", "untracked", "conflicted")},
        "changed": len(files), "added": added, "removed": sum(r for _, r in counts), "files": files[:200],
    }


# ── review pane ──────────────────────────────────────────────────────────────


def _review_result(cwd: str, files: list[dict], base: str | None) -> dict:
    """Sorted rows; untracked rows with no counts get their insertion count filled in."""
    files.sort(key=lambda f: f["path"])
    root = repo_root(cwd) if any(f["status"] == "?" for f in files) else None
    for file in files:
        if root and file["status"] == "?" and file["added"] == 0 and file["removed"] == 0:
            file["added"] = _untracked_insertions(root, file["path"])
    return {"files": files, "base": base}


# ── pinned ranges (a past turn, a chosen base) ───────────────────────────────

# A full object id: SHA-1 (40) or SHA-256 (64) hex. A range names its ends by id only, so a moved
# branch or a new commit can never change what a pinned comparison shows.
_OBJECT_ID = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
# A snapshot copies untracked files into the object store; past these bounds it is skipped
# (that turn reads as unavailable) rather than writing a dataset or a dependency tree.
_SNAPSHOT_UNTRACKED_CAP = 2000
_SNAPSHOT_FILE_MAX_BYTES = 10 * 1024 * 1024
_TARGET_MODES = ("mergeBase", "commit")
# Distinct private index names when two snapshots of one repository overlap in this process.
_SNAPSHOT_SEQ = itertools.count()


def _range_ends(spec: str | None) -> tuple[str, str]:
    """``<id>..<id>`` or ``<id>..HEAD`` → (base, head); anything else is refused, never guessed."""
    base, sep, head = (spec or "").partition("..")
    if not sep or not _OBJECT_ID.fullmatch(base) or not (head == "HEAD" or _OBJECT_ID.fullmatch(head)):
        raise RuntimeError("Invalid review range")
    return base, head


_RANGE_MISSING = "Review range unavailable: missing"
# A read that failed while every object is (or may be) still here: retryable, never "gone".
_RANGE_FAILED = "Review range read failed"


def _range_state(cwd: str, base: str, head: str, *, blobs: bool, store: bool = True) -> str:
    """``present``, ``gone`` or ``unknown``. ``gone`` only when git itself answered that an object
    of the range is absent: a quiet ``rev-parse --verify`` exit 1 for an end's tree, or (``blobs``)
    a missing object reported by ``cat-file`` for a changed path, even across a rename.
    A timeout, a spawn failure, an unreadable store or any other git error is ``unknown``."""
    env = {}
    if store:
        env = _store_env(cwd)
        if env is None:
            return "unknown"
        run = partial(_git_env, extra=env)
    else:
        run = _git
    trees = []
    for oid in (base, head):
        code, out, err = run(cwd, ["rev-parse", "--verify", "--quiet", f"{oid}^{{tree}}"])
        if code == 1 and not out.strip() and not err.strip():
            return "gone"
        if code != 0 or not _OBJECT_ID.fullmatch(out.strip()):
            return "unknown"
        trees.append(out.strip())
    if not blobs:
        return "present"
    # Only metadata: asking for similarity would itself require the missing blob. With
    # renames disabled each NUL-delimited raw header has exactly one path after it.
    code, out, _ = run(cwd, ["diff-tree", "-r", "--raw", "--no-abbrev", "--no-renames", "-z", *trees, "--"])
    if code:
        return "unknown"
    return _changed_blob_state(cwd, out, env)


def _changed_blob_state(cwd: str, raw: str, extra: dict) -> str:
    ids = set()
    for header in raw.split("\0")[:-1:2]:
        modes = header.removeprefix(":").split()
        if len(modes) != 5:
            return "unknown"
        for mode, oid in zip(modes[:2], modes[2:4]):
            if mode not in ("000000", "160000") and _OBJECT_ID.fullmatch(oid):
                ids.add(oid)
    if not ids:
        return "present"
    guarded = workspace_git(cwd)
    if guarded is None:
        return "unknown"
    proc = _run([guarded[0], *harden_git_argv(["cat-file", "--batch-check"])], cwd, _GIT_TIMEOUT,
                {**guarded[1], **extra}, input_text="".join(f"{oid}\n" for oid in ids))
    if proc is None or proc.returncode or proc.stderr:
        return "unknown"
    return "gone" if any(line == f"{oid} missing" for line, oid in zip(proc.stdout.splitlines(), ids)) else "present"


def review_range_access(cwd: str, spec: str | None) -> dict:
    """Where an agent on this machine reads a pinned range; asked for only on an explicit "Ask
    the agent to review". Ends the repository already holds (real commits) need nothing extra:
    ``objects`` is None. A snapshot tree lives only in the private store, so its objects directory
    is named for a read-only alternate, never the contents. Absent everywhere → unavailable; a
    probe git could not answer raises instead."""
    base, head = _range_ends(spec)
    plain = _range_state(cwd, base, head, blobs=False, store=False)
    if plain == "present":
        return {"base": base, "head": head, "objects": None}
    env = _store_env(cwd)
    if plain == "unknown" or env is None:
        raise RuntimeError(_RANGE_FAILED)
    if not env:
        return {"unavailable": "missing"}
    state = _range_state(cwd, base, head, blobs=False)
    if state == "unknown":
        raise RuntimeError(_RANGE_FAILED)
    if state == "gone":
        return {"unavailable": "missing"}
    return {"base": base, "head": head, "objects": env["GIT_ALTERNATE_OBJECT_DIRECTORIES"]}


class _RangeUnavailable(RuntimeError):
    """A pinned range whose objects git confirmed gone (a pruned or evicted snapshot)."""


def _range_reader(base: str, head: str) -> _GitRunner:
    """``_git_review_store`` for a pinned range read. A failure becomes ``_RangeUnavailable`` only
    once git confirms an object of the range is gone; otherwise it is a retryable failure, never
    an empty comparison and never a false "missing"."""
    def read(cwd: str, args: list[str], *, timeout: int = _GIT_TIMEOUT) -> tuple[int, str, str]:
        code, out, err = _git_review_store(cwd, args, timeout=timeout)
        if code == 0:
            return code, out, err
        if _range_state(cwd, base, head, blobs=True) == "gone":
            raise _RangeUnavailable(_RANGE_MISSING)
        raise RuntimeError(_RANGE_FAILED)
    return read


def _range_list(cwd: str, spec: str | None) -> dict:
    base, head = _range_ends(spec)
    missing = {"files": [], "base": None, "unavailable": "missing"}
    state = _range_state(cwd, base, head, blobs=False)
    if state == "unknown":
        raise RuntimeError(_RANGE_FAILED)
    if state == "gone":
        return missing
    try:
        counts = _numstat(cwd, ["--end-of-options", base, head, "--"], run=_range_reader(base, head))
    except _RangeUnavailable:
        return missing
    files = [{"path": path, "added": a, "removed": r, "status": "M", "staged": False} for path, (a, r) in counts.items()]
    return _review_result(cwd, files, base)


# ── private snapshot store ───────────────────────────────────────────────────
#
# A snapshot never writes into the repository's own object store: what it stages (an untracked
# draft, an edit to a tracked file) lands in a per-repository object directory under a 0700
# per-user root in the temp dir, with the real store as a read-only alternate. Pinned range reads
# name that directory as an alternate in turn. Same layout as the Desktop app
# (apps/desktop/electron/git-review-store.ts), so either backend on one host reads the other's.
_STORE_ROOT_NAME = "hermes-review-objects"
_STORE_MAX_BYTES = 256 * 1024 * 1024
_STORE_MAX_REPOS = 16
# Bytes one snapshot may add; past it the snapshot is skipped (that turn reads as unavailable).
_SNAPSHOT_MAX_BYTES = 64 * 1024 * 1024
# check-attr argv batch (bytes of paths per call).
_ATTR_BATCH_BYTES = 32 * 1024


def _store_root() -> Path:
    uid = getattr(os, "getuid", None)
    return Path(tempfile.gettempdir()) / (f"{_STORE_ROOT_NAME}-{uid()}" if uid else _STORE_ROOT_NAME)


def _private_dir(path: Path, *, create: bool) -> bool:
    """A real directory (never a symlink) this user owns and nobody else can open; created 0700."""
    try:
        if create:
            path.mkdir(mode=0o700, exist_ok=True)
        info = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        if not create:
            raise
        return False
    getuid = getattr(os, "getuid", None)
    private = stat.S_ISDIR(info.st_mode) and (getuid is None or (info.st_uid == getuid() and not info.st_mode & 0o077))
    if not create and not private:
        raise PermissionError("Snapshot store is not private")
    return private


def _repo_objects(root: str) -> str | None:
    """The repository's own object directory (a linked worktree's common one)."""
    objects = _git_line(root, ["rev-parse", "--path-format=absolute", "--git-path", "objects"])
    # One entry in GIT_ALTERNATE_OBJECT_DIRECTORIES; a separator inside it would split it.
    return objects if objects and os.pathsep not in objects and os.path.isdir(objects) else None


def _review_store(objects: str, *, create: bool) -> Path | None:
    """This repository's private snapshot store, or None when it is absent or not private."""
    root = _store_root()
    key = hashlib.sha256(os.fsencode(os.path.realpath(objects))).hexdigest()[:32]
    store = root / key
    if not _private_dir(root, create=create) or not _private_dir(store, create=create):
        return None
    if create and not _private_dir(store / "objects", create=True):
        return None
    try:
        info = (store / "objects").lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISDIR(info.st_mode):
        if not create:
            raise PermissionError("Invalid snapshot object directory")
        return None
    if not create and not os.access(store / "objects", os.R_OK | os.X_OK):
        raise PermissionError("Cannot read snapshot store")
    return store


def _tree_bytes(path: Path) -> int:
    total = 0
    for base, _dirs, names in os.walk(path):
        for name in names:
            try:
                total += os.lstat(os.path.join(base, name)).st_size
            except OSError:
                continue
    return total


def _bound_stores(store: Path) -> bool:
    """Keep the root to the most recently used repositories and each store under its cap; an
    evicted snapshot reads as unavailable, exactly like one git pruned."""
    def used(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    try:
        os.utime(store)
        stores = [p for p in store.parent.iterdir() if p.is_dir() and not p.is_symlink() and p != store]
    except OSError:
        stores = []
    stores.sort(key=used, reverse=True)
    for stale in stores[_STORE_MAX_REPOS - 1:]:
        shutil.rmtree(stale, ignore_errors=True)
    if _tree_bytes(store / "objects") > _STORE_MAX_BYTES:
        shutil.rmtree(store / "objects", ignore_errors=True)
        (store / "objects").mkdir(mode=0o700, exist_ok=True)
        return False
    return True


def _store_env(cwd: str) -> dict | None:
    """Env naming this repository's private snapshot store as a read alternate: ``{}`` when it has
    none, None when git could not say where its objects live (a failed read, not an absence)."""
    code, out, _ = _git(cwd, ["rev-parse", "--path-format=absolute", "--git-path", "objects"])
    if code != 0:
        return None
    objects = out.strip()
    # One entry in GIT_ALTERNATE_OBJECT_DIRECTORIES; a separator inside it would split it.
    if not objects or os.pathsep in objects or not os.path.isdir(objects):
        return None
    try:
        store = _review_store(objects, create=False)
    except OSError:
        return None
    return {"GIT_ALTERNATE_OBJECT_DIRECTORIES": str(store / "objects")} if store else {}


def _git_env(cwd: str, args: list[str], *, extra: dict, timeout: int = _GIT_TIMEOUT) -> tuple[int, str, str]:
    """``_git`` with ``extra`` added to its read env."""
    guarded = workspace_git(cwd)
    if guarded is None:
        return 1, "", FILTER_DISCOVERY_FAILED
    return _git_in(cwd, args, timeout, {**guarded[1], **extra}, guarded[0])


def _git_review_store(cwd: str, args: list[str], *, timeout: int = _GIT_TIMEOUT) -> tuple[int, str, str]:
    """``_git`` that also reads this repository's private snapshot store (never writes it)."""
    return _git_env(cwd, args, extra=_store_env(cwd) or {}, timeout=timeout)


def _is_sensitive_path(rel: str) -> bool:
    """Credential material by name (agent.file_safety's globs) or under a credential directory."""
    if is_credential_name(rel.rsplit("/", 1)[-1]):
        return True
    folded = f"/{rel.casefold()}/"
    return any(f"/{d}/" in folded for d in HOME_CREDENTIAL_DIRS)


def _path_batches(paths: list[str]) -> Iterator[list[str]]:
    batch: list[str] = []
    size = 0
    for rel in paths:
        batch.append(rel)
        size += len(os.fsencode(rel)) + 1
        if size >= _ATTR_BATCH_BYTES:
            yield batch
            batch, size = [], 0
    if batch:
        yield batch


def _filtered_paths(root: str, paths: list[str]) -> set[str] | None:
    """Paths whose ``filter`` attribute is set (git-crypt, LFS, any clean/smudge driver). A
    snapshot runs with drivers neutralised, so staging one would store its raw working copy
    (plaintext of an encrypted file). None when the attributes cannot be read: fail closed."""
    filtered: set[str] = set()
    for batch in _path_batches(paths):
        code, out, _ = _git(root, ["check-attr", "-z", "filter", "--", *batch])
        fields = out.split("\0")
        if code != 0 or len(fields) < 3 * len(batch):
            return None
        for i in range(0, 3 * len(batch), 3):
            if fields[i + 2] not in ("unspecified", "unset"):
                filtered.add(fields[i])
    return filtered


def _ls(root: str, args: list[str]) -> list[str] | None:
    code, out, _ = _git(root, ["ls-files", "-z", *args])
    return [p for p in out.split("\0") if p] if code == 0 else None


def _snapshot_paths(root: str) -> list[str] | None:
    """The changed paths a snapshot stages: modified/deleted tracked files and untracked ones
    (``.gitignore`` honoured), minus credential files, filter-managed files and oversized ones,
    which keep their index version. None when the snapshot must be skipped: an enumeration
    failed, or there is more than the bounds allow."""
    changed = _ls(root, ["--modified", "--deleted"])
    untracked = _ls(root, ["--others", "--exclude-standard"])
    if changed is None or untracked is None or len(untracked) > _SNAPSHOT_UNTRACKED_CAP:
        return None
    candidates = list(dict.fromkeys([*changed, *untracked]))
    filtered = _filtered_paths(root, candidates)
    if filtered is None:
        return None
    keep, total = [], 0
    for rel in candidates:
        if rel in filtered or _is_sensitive_path(rel):
            continue
        try:
            info = os.lstat(Path(root) / rel)
            if not (stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode)):
                return None
            size = info.st_size
        except FileNotFoundError:
            size = 0  # a deletion stores nothing
        except OSError:
            continue
        if size > _SNAPSHOT_FILE_MAX_BYTES:
            continue
        total += size
        keep.append(rel)
    return keep if total <= _SNAPSHOT_MAX_BYTES else None


def review_snapshot(cwd: str) -> dict | None:
    """Name the working tree as it is now (tracked + untracked, ``.gitignore`` honoured) without
    touching the user's index, refs, files or object store: a private index copy stages the
    changed paths into this repository's private store (see above) and ``write-tree`` returns the
    tree id. Repository filters are neutralised like every automatic read (this runs at turn
    edges, not on a user action), which is why filter-managed files are never restaged."""
    root = repo_root(cwd)
    guarded = workspace_git(root) if root else None
    if not root or guarded is None:
        return None
    index = _git_line(root, ["rev-parse", "--path-format=absolute", "--git-path", "index"])
    objects = _repo_objects(root)
    if not index or not objects:
        return None
    paths = _snapshot_paths(root)
    if paths is None:
        return None
    store = _review_store(objects, create=True)
    if store is None:
        return None
    git, env = guarded
    tag = f"{os.getpid()}-{next(_SNAPSHOT_SEQ)}"
    scratch = store / f"index-{tag}"
    env = {**env, "GIT_INDEX_FILE": str(scratch), "GIT_OBJECT_DIRECTORY": str(store / "objects"),
           "GIT_ALTERNATE_OBJECT_DIRECTORIES": objects}
    # A split or untracked-cache index would write its side files into the real git dir.
    pins = ["-c", "core.splitIndex=false", "-c", "core.untrackedCache=false"]
    try:
        if os.path.isfile(index):
            shutil.copyfile(index, scratch)
        # Unlike git add, update-index never expands a file that turned into a directory.
        for batch in _path_batches(paths):
            add = [*pins, "update-index", "--add", "--remove", "--", *batch]
            if _git_in(root, add, _GIT_TIMEOUT, env, git)[0] != 0:
                return None
        code, tree, _ = _git_in(root, [*pins, "write-tree"], _GIT_TIMEOUT, env, git)
    except OSError:
        return None
    finally:
        scratch.unlink(missing_ok=True)
        retained = _bound_stores(store)  # also evict partial writes on failure
    if not retained:
        return None
    head = _git_line(root, ["rev-parse", "--verify", "--quiet", "HEAD"]) or None
    return {"tree": tree.strip(), "head": head} if code == 0 and _OBJECT_ID.fullmatch(tree.strip()) else None


def review_resolve_target(cwd: str, ref: str, mode: str) -> dict:
    """Resolve a user-chosen comparison target to an immutable commit id: ``mergeBase`` is the
    merge base of HEAD and ``ref`` (a release branch's real fork point), ``commit`` is ``ref``
    itself. A refusal is data (``{"error": "invalid" | "unknown" | "unrelated"}``) the pane words
    in the user's language; there is never a fallback to another base."""
    name = (ref or "").strip()
    if mode not in _TARGET_MODES or not name or name.startswith("-"):
        return {"error": "invalid"}
    target = _git_line(cwd, ["rev-parse", "--verify", "--quiet", "--end-of-options", f"{name}^{{commit}}"])
    if not target:
        return {"error": "unknown"}
    # One HEAD read names the tip AND feeds the merge base: both ends of the pinned range belong
    # to the same instant even if HEAD moves meanwhile.
    head = _git_line(cwd, ["rev-parse", "--verify", "--quiet", "HEAD^{commit}"])
    sha = target if mode == "commit" else (head and _git_line(cwd, ["merge-base", head, target]))
    if not sha or not head:
        return {"error": "unrelated"}
    return {"ref": name, "mode": mode, "target": target, "sha": sha, "head": head}


def review_list(cwd: str, scope: str, base_ref: str | None) -> dict:
    """Changed files for a scope. Mirrors the Electron reviewList shapes."""
    if not _is_dir(cwd):
        return {"files": [], "base": None}
    if scope == "range":
        return _range_list(cwd, base_ref)
    if scope in ("branch", "lastTurn"):
        base = _branch_base(cwd) if scope == "branch" else base_ref
        if not base:
            return {"files": [], "base": None}
        rng = f"{base}...HEAD" if scope == "branch" else _revision_arg(base)
        files = [
            {"path": path, "added": a, "removed": r, "status": "M", "staged": False}
            for path, (a, r) in _numstat(cwd, ["--end-of-options", rng, "--"]).items()
        ]
        if scope == "lastTurn":
            seen = {f["path"] for f in files}
            files += [
                {"path": path, "added": 0, "removed": 0, "status": "?", "staged": False}
                for tag, _xy, path in _walk_entries(_status_z(cwd)[1])
                if tag == "?" and path not in seen
            ]
        return _review_result(cwd, files, base)

    code, raw = _status_z(cwd)
    if code != 0:
        return {"files": [], "base": None}
    staged = _numstat(cwd, ["--cached"])
    unstaged = _numstat(cwd, [])
    files = []
    for tag, xy, path in _walk_entries(raw):
        sa, sr = staged.get(path, (0, 0))
        ua, ur = unstaged.get(path, (0, 0))
        files.append({"path": path, "added": sa + ua, "removed": sr + ur,
                      "status": _status_letter(tag, xy), "staged": _entry_staged(tag, xy)})
    return _review_result(cwd, files, None)


def _row_rel(cwd: str, file_path: str) -> tuple[str, str] | None:
    """(repository root, root-relative row) for ``file_path``: a review row (root-relative, whatever
    folder is open) or an absolute path under the root. None when it would leave the root."""
    root = repo_root(cwd)
    if not root or not file_path or "\0" in file_path:
        return None
    rel = os.path.relpath(os.path.join(root, file_path), root).replace(os.sep, "/")
    return None if rel == "." or rel == ".." or rel.startswith("../") or os.path.isabs(rel) else (root, rel)


def _all_add_diff(cwd: str, file_path: str) -> str:
    """Synthesized all-add diff for an untracked file (``--no-index`` exits non-zero by design)."""
    row = _row_rel(cwd, file_path)
    on_disk = _row_file(*row) if row else None
    if row is None or on_disk is None or not on_disk.is_file():
        return ""
    root, rel = row
    return _git(root, ["diff", "--no-index", "--", os.devnull, rel])[1]


def _single_file_diff(cwd: str, args: list[str], file_path: str, *, run: _GitRunner = _git) -> str:
    """One row's diff. The pathspec is root-anchored and literal, so a nested working folder and
    glob or magic characters in a name select exactly that file; literal pathspecs still expand
    directories, including deleted ones, which is refused."""
    row = _row_rel(cwd, file_path)
    if row is None:
        if not repo_root(cwd):
            return ""  # No safe repository environment: never attempt a diff.
        raise RuntimeError("Path is outside the repository")
    rel = row[1]
    literal = f":(top,literal){rel}"
    names = _git_out(cwd, ["diff", "--no-renames", "--no-relative", "--name-only", "-z", *args, "--", literal],
                     run=run)
    if not names:
        return ""
    if any(name != rel for name in names.split("\0") if name):
        raise RuntimeError("Expected a single file, not a directory")
    return _git_out(cwd, ["diff", "--no-renames", "--no-relative", *args, "--", literal], run=run)


def review_diff(cwd: str, file_path: str, scope: str, base_ref: str | None, staged: bool) -> str:
    if not _is_dir(cwd):
        return ""
    if scope == "branch":
        base = _branch_base(cwd)
        return _single_file_diff(cwd, ["--end-of-options", f"{base}...HEAD"], file_path) if base else ""
    if scope == "lastTurn":
        return _single_file_diff(cwd, ["--end-of-options", _revision_arg(base_ref)], file_path) if base_ref else ""
    if scope == "range":
        base, head = _range_ends(base_ref)
        return _single_file_diff(cwd, ["--end-of-options", base, head], file_path, run=_range_reader(base, head))
    if staged:
        return _single_file_diff(cwd, ["--cached"], file_path)
    worktree = _single_file_diff(cwd, [], file_path)
    return worktree if worktree.strip() else _all_add_diff(cwd, file_path)


def file_diff_vs_head(cwd: str, file_path: str) -> str:
    """Working-tree-vs-HEAD diff for one file (the preview's diff view). Unlike
    review_diff, never all-adds a clean tracked file; only a genuinely untracked one."""
    if not _is_dir(cwd):
        return ""
    head = _single_file_diff(cwd, ["HEAD"], file_path)
    if head.strip():
        return head
    row = _row_rel(cwd, file_path)
    status = _git_out(row[0], ["status", "--porcelain", "--", f":(top,literal){row[1]}"]) if row else ""
    return _all_add_diff(cwd, file_path) if status.strip().startswith("??") else ""


def review_stage(cwd: str, file_path: str | None) -> dict:
    _git_ok(cwd, ["add", "--", file_path] if file_path else ["add", "-A"])
    return {"ok": True}


def review_unstage(cwd: str, file_path: str | None) -> dict:
    _git_ok(cwd, ["reset", "-q", "HEAD", *(["--", file_path] if file_path else [])])
    return {"ok": True}


def review_revert(cwd: str, file_path: str | None) -> dict:
    """Discard changes back to the committed state (restore tracked, remove untracked)."""
    if _git_argv0_unusable(["git"], cwd=cwd):
        raise RuntimeError("git is not available")
    target = ["--", file_path or "."]
    _git_write(cwd, ["checkout", "HEAD", *target])
    _git_write(cwd, ["clean", "-fd", *target])
    return {"ok": True}


def repo_root(cwd: str) -> str | None:
    """Top of the work tree holding ``cwd`` (a linked worktree's own root), or None off a repo."""
    if not _is_dir(cwd):
        return None
    return _git_line(cwd, ["rev-parse", "--show-toplevel"]) or None


def review_rev_parse(cwd: str, ref: str | None) -> str | None:
    return _git_line(cwd, ["rev-parse", "--verify", "--end-of-options", _revision_arg(ref or "HEAD")]) or None


def _has_staged(raw: str) -> bool:
    return any(_entry_staged(tag, xy) for tag, xy, _ in _walk_entries(raw))


def _review_commit_env(cwd: str) -> dict[str, str]:
    """Carry Git's effective identity into an otherwise isolated commit.

    Only read-only ``git var`` queries see the original config files. Git resolves
    local/conditional config and author/committer environment precedence in *cwd*;
    status, staging and the commit itself retain all noninteractive isolation.
    """
    base = dict(os.environ)
    env = noninteractive_git_env(base)
    probe_env = dict(env)
    for key in ("GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM", "GIT_CONFIG_NOSYSTEM"):
        if key in base:
            probe_env[key] = base[key]
        else:
            probe_env.pop(key, None)
    for role in ("AUTHOR", "COMMITTER"):
        proc = _run(["git", "var", f"GIT_{role}_IDENT"], cwd, 5, probe_env)
        if proc is None:
            raise RuntimeError("git identity lookup failed")
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or "git identity lookup failed")
        ident = re.fullmatch(r"(.*) <([^<>]*)> -?\d+ [+-]\d{4}", proc.stdout.strip())
        if ident is None:
            raise RuntimeError("git returned an invalid commit identity")
        env[f"GIT_{role}_NAME"], env[f"GIT_{role}_EMAIL"] = ident.groups()
    return env


def review_commit(cwd: str, message: str, push: bool) -> dict:
    """Commit the working tree; stage everything first when nothing is staged."""
    env = _review_commit_env(cwd)
    if not _has_staged(_status_z(cwd, run=_git_write)[1]):
        _git_ok(cwd, ["add", "-A"])
    proc = _run(
        ["git", *harden_git_argv(["commit", "-m", message])], cwd, _GIT_TIMEOUT, env
    )
    if proc is None or proc.returncode != 0:
        raise RuntimeError(
            (proc.stderr.strip() if proc is not None else "") or "git commit failed"
        )
    if push:
        _review_push(cwd)
    return {"ok": True}


def _review_push(cwd: str) -> None:
    if _git_line(cwd, ["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"], run=_git_write):
        _git_ok(cwd, ["push"])
        return
    branch = _git_line(cwd, ["rev-parse", "--abbrev-ref", "HEAD"], run=_git_write)
    if branch and branch != "HEAD":
        _git_ok(cwd, ["push", "-u", "origin", branch])


def review_push(cwd: str) -> dict:
    if _git_argv0_unusable(["git"], cwd=cwd):
        raise RuntimeError("git is not available")
    _review_push(cwd)
    return {"ok": True}


def review_commit_context(cwd: str, path_allowed: Callable[[Path], bool] | None = None) -> dict:
    """Diff of what WILL commit + recent subjects, for drafting a commit message."""
    code, raw = _status_z(cwd) if _is_dir(cwd) else (1, "")
    if code != 0:
        return {"diff": "", "recent": ""}
    entries = list(_walk_entries(raw))
    args = ["diff", "--cached"] if _has_staged(raw) else ["diff", "HEAD"]
    if path_allowed is None:
        diff = _git_out(cwd, args)
    else:
        # Disable rename pairing so an allowed destination cannot include the
        # old contents of a credential path excluded from the diff.
        repo = _git_line(cwd, ["rev-parse", "--show-toplevel"])
        if not repo:
            return {"diff": "", "recent": ""}
        names = _git_out(repo, [*args, "--no-renames", "--name-only", "-z"]).split("\0")
        allowed = [f":(literal){name}" for name in names if name and path_allowed(Path(repo) / name)]
        diff = _git_out(repo, [*args, "--no-renames", "--", *allowed]) if allowed else ""
        entries = [entry for entry in entries if path_allowed(Path(repo) / entry[2])]
    if len(diff) > _COMMIT_CONTEXT_DIFF_MAX_CHARS:
        omitted = len(diff) - _COMMIT_CONTEXT_DIFF_MAX_CHARS
        diff = f"{diff[:_COMMIT_CONTEXT_DIFF_MAX_CHARS]}\n# diff truncated: {omitted} chars omitted\n"
    untracked = [path for tag, _xy, path in entries if tag == "?"]
    if untracked:
        visible = untracked[:_COMMIT_CONTEXT_UNTRACKED_MAX]
        diff += "\n# New (untracked) files:\n" + "".join(f"#   {p}\n" for p in visible)
        if len(untracked) > len(visible):
            diff += f"#   ... {len(untracked) - len(visible)} more omitted\n"
    return {"diff": diff or "", "recent": _git_line(cwd, ["log", "-n", "10", "--pretty=format:%s"])}


# ── ship flow (gh) ───────────────────────────────────────────────────────────


def _gh(cwd: str, args: list[str]) -> tuple[bool, str, str]:
    """``(ok, stdout, stderr)`` of ``gh`` in ``cwd``. Never raises on non-zero exit —
    the caller decides what a failure means, and the real reason rides in stderr."""
    if not shutil.which("gh"):
        return False, "", ""
    # GH_PROMPT_DISABLED: gh's documented kill-switch for interactive prompts.
    env = noninteractive_git_env()
    env["GH_PROMPT_DISABLED"] = "1"
    proc = _run(["gh", *args], cwd, _GH_TIMEOUT, env)
    if proc is None:
        return False, "", ""
    return proc.returncode == 0, proc.stdout or "", proc.stderr or ""


def _gh_json(cwd: str, args: list[str]):
    """Parsed JSON stdout of a successful gh call, else None."""
    ok, out, _stderr = _gh(cwd, args)
    if not ok:
        return None
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return None


def review_ship_info(cwd: str) -> dict:
    """gh availability/auth + this branch's PR. ghReady false when gh missing/unauthed, or when git
    is macOS's CLT stub: gh reads the branch and repo with git, so neither the PR lookup nor
    Create PR (gated on ghReady) can run without launching it."""
    if not _is_dir(cwd) or _git_argv0_unusable(["git"], cwd=cwd) or not _gh(cwd, ["auth", "status"])[0]:
        return {"ghReady": False, "pr": None}
    pr = _gh_json(cwd, ["pr", "view", "--json", "url,state,number"])
    if pr and pr.get("url"):
        return {"ghReady": True, "pr": {"url": pr["url"], "state": pr.get("state"), "number": pr.get("number")}}
    return {"ghReady": True, "pr": None}


# GraphQL asks per branch so the answer can't be crowded out like a `gh pr list`
# page. Aliases carry many branches per request; 50 stays inside GitHub's node budget.
_PR_QUERY_BRANCH_CHUNK = 50
_PR_QUERY_BRANCH_CAP = 300
_PR_NODE_FIELDS = "number state isDraft isCrossRepository title url headRefName"


def _pr_query(owner: str, name: str, branches: list[str], numbers: list[int]) -> str:
    fields = [
        f"b{i}: pullRequests(headRefName: {json.dumps(branch)}, first: 5, "
        f"orderBy: {{field: CREATED_AT, direction: DESC}}) "
        f"{{ nodes {{ {_PR_NODE_FIELDS} }} }}"
        for i, branch in enumerate(branches)
    ]
    # A PR recovered from a transcript is known by number; asking directly also
    # yields its branch, so it lands in the same by-branch map.
    fields += [f"n{i}: pullRequest(number: {n}) {{ {_PR_NODE_FIELDS} }}" for i, n in enumerate(numbers)]
    return (f"query {{ repository(owner: {json.dumps(owner)}, name: {json.dumps(name)}) {{\n"
            + "\n".join(fields) + "\n} }")


def _pr_payload(pr: dict) -> dict:
    return {"branch": str(pr.get("headRefName")), "draft": bool(pr.get("isDraft")),
            "number": int(pr.get("number") or 0), "state": str(pr.get("state") or "").lower(),
            "title": str(pr.get("title") or ""), "url": str(pr.get("url") or "")}


def _own_pr(key: str, field: dict) -> dict | None:
    """The PR a GraphQL alias resolved to. Asked-by-number (``n<i>``) → ours by construction (a
    fork PR can't come from our own transcript). Fork PRs share our branch namespace (a
    contributor's `main` would badge a trunk session with a stranger's PR), so by-branch
    lookups only count own-repo nodes."""
    if key.startswith("n"):
        return field
    return next((n for n in (field.get("nodes") or []) if n and not n.get("isCrossRepository")), None)


def review_pr_list(cwd: str, branches: list[str], numbers: list[int] | None = None) -> dict:
    """PRs on the given branches (plus any asked for by number) — queried per branch
    rather than paging the repo's newest PRs and hoping ours are in the page."""
    not_ready = {"ghReady": False, "prs": []}
    if not _is_dir(cwd):
        return not_ready
    wanted = list(dict.fromkeys(str(b) for b in (branches or []) if b))[:_PR_QUERY_BRANCH_CAP]
    by_number = list(dict.fromkeys(int(n) for n in (numbers or []) if n))[:_PR_QUERY_BRANCH_CAP]
    if (not wanted and not by_number) or _git_argv0_unusable(["git"], cwd=cwd):  # gh reads the repo from git
        return not_ready
    repo_ok, repo_out, _repo_err = _gh(cwd, ["repo", "view", "--json", "nameWithOwner", "-q", ".nameWithOwner"])
    owner, _, name = repo_out.strip().partition("/")
    if not repo_ok or not owner or not name:
        # gh missing, unauthenticated, or no GitHub remote — all "nothing to badge".
        return not_ready

    prs: list[dict] = []
    step = _PR_QUERY_BRANCH_CHUNK
    chunks = ([(wanted[i:i + step], []) for i in range(0, len(wanted), step)]
              + [([], by_number[i:i + step]) for i in range(0, len(by_number), step)])
    for branch_chunk, number_chunk in chunks:
        # A failed/malformed chunk drops its branches; the rest still resolve.
        data = _gh_json(cwd, ["api", "graphql", "-f", f"query={_pr_query(owner, name, branch_chunk, number_chunk)}"])
        repository = ((data or {}).get("data") or {}).get("repository") or {}
        for key, field in repository.items():
            pr = _own_pr(key, field) if field else None
            if pr and pr.get("headRefName"):
                prs.append(_pr_payload(pr))
    return {"ghReady": True, "prs": prs}


def review_create_pr(cwd: str) -> dict:
    """Create a PR for the current branch (push first), letting gh fill title/body."""
    if _git_argv0_unusable(["git"], cwd=cwd):  # gh pr create --fill reads the branch and commits with git
        raise RuntimeError("git is not available")
    try:
        _review_push(cwd)
    except RuntimeError:
        pass
    created, out, err = _gh(cwd, ["pr", "create", "--fill"])
    if not created:
        # gh's own stderr says why the create failed ("no commits between main
        # and feature", a missing upstream, a publish-email refusal). The generic
        # fallback lied whenever gh itself was fine — keep it only for the case
        # gh reported nothing (#87731). Bounded: a toast carries the tail, not
        # the whole traceback.
        detail = err.strip()[-_GH_ERR_TAIL_CHARS:] or "is gh installed and authenticated?"
        raise RuntimeError(f"gh pr create failed: {detail}")
    url = next((line for line in reversed(out.strip().splitlines()) if line.strip()), "")
    return {"url": url}


# ── worktrees & branches ─────────────────────────────────────────────────────


def worktree_list(cwd: str, *, run: _GitRunner = _git) -> list[dict]:
    """``git worktree list --porcelain`` -> one dict per tree (main tree first)."""
    trees: list[dict] = []
    for line in _git_out(cwd, ["worktree", "list", "--porcelain"], run=run).split("\n"):
        if line.startswith("worktree "):
            trees.append({"path": line[9:].strip(), "branch": None, "isMain": not trees,
                          "detached": False, "locked": False})
        elif not trees:
            continue
        elif line.startswith("branch "):
            trees[-1]["branch"] = line[7:].strip().replace("refs/heads/", "", 1)
        elif line == "detached":
            trees[-1]["detached"] = True
        elif line.startswith("locked"):
            trees[-1]["locked"] = True
    return trees


def _main_root(cwd: str) -> str:
    """Main tree of *cwd*'s repository; only the mutating worktree operations ask."""
    trees = worktree_list(cwd, run=_git_write)
    return trees[0]["path"] if trees else cwd


_BRANCH_SANITIZERS = (
    (r"\s+", "-"), (r"[^\w./-]", ""), (r"-{2,}", "-"), (r"/{2,}", "/"), (r"\.{2,}", "."), (r"^[-./]+|[-./]+$", ""),
)


def _sanitize_branch(name: str) -> str:
    value = str(name or "")
    for pattern, repl in _BRANCH_SANITIZERS:
        value = re.sub(pattern, repl, value)
    return value


def _fetch_tracking_ref(root: str, remote: str, branch: str) -> bool:
    """Fetch ``<remote>/<branch>`` by explicit refspec; True when the remote has the branch.

    A tag-pinned narrow clone maps only the tag in ``remote.<remote>.fetch``, so a by-name
    fetch writes FETCH_HEAD without creating the tracking ref (#125686).
    """
    from hermes_cli.update_cmd_check import tracking_refspec

    # Not the plain _git_write env: the ref update runs the repository's configured hooks, so this
    # follow-on fetch takes the discovered pins and is skipped (best effort) when discovery fails.
    guarded = workspace_git(root)
    if guarded is None:
        return False
    args = ["fetch", *UPLOAD_PACK_ARGS, "--no-recurse-submodules", remote, tracking_refspec(remote, branch)]
    return _git_in(root, args, _GIT_TIMEOUT, guarded[1], guarded[0])[0] == 0


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(name or "").strip().lower())
    slug = re.sub(r"^-+|-+$", "", slug)[:40].rstrip("-")
    return slug or "work"


def _default_branch(cwd: str, *, run: _GitRunner = _git) -> str:
    return (
        _origin_head(cwd, run=run).replace("origin/", "", 1)
        or _git_line(cwd, ["config", "--get", "init.defaultBranch"], run=run)
        or next((b for b in _TRUNK_BRANCHES
                 if _git_line(cwd, ["show-ref", "--verify", f"refs/heads/{b}"], run=run)), "")
    )


def _ensure_repo(cwd: str) -> None:
    """A new project folder may not be a repo (or has no commit to branch from);
    init it with a root commit so worktrees just work. No-op for a committed repo.

    Both probes decide a mutation (``init``, a root commit), so they run as ``_git_write``."""
    if _git_line(cwd, ["rev-parse", "--is-inside-work-tree"], run=_git_write) != "true":
        _git_ok(cwd, ["init"])
        needs_root = True
    else:
        needs_root = not _ref_exists(cwd, "HEAD", run=_git_write)
    if needs_root:
        _git_ok(cwd, ["-c", "user.email=hermes@localhost", "-c", "user.name=Hermes",
                      "commit", "--allow-empty", "-m", "Initial commit"])


def _unique_dir(base: str) -> str:
    candidates = itertools.chain([base], (f"{base}-{n}" for n in itertools.count(2)))
    return next(c for c in candidates if not os.path.exists(c))


def _remote_of_ref(cwd: str, name: str) -> str:
    """The remote a ref belongs to ("origin" for "origin/main"), or "" when ``name`` is not a
    remote-tracking ref here. Asks git rather than assuming "origin" (mirrors the Electron op).
    Only ``_worktree_for_existing`` asks, to decide its mutation: ``_git_write``."""
    if "/" not in name or _git_write(cwd, ["show-ref", "--verify", "--quiet", f"refs/remotes/{name}"])[0] != 0:
        return ""
    return name.split("/", 1)[0]


def _worktree_for_existing(root: str, raw_name: str, options: dict) -> dict:
    """Check out an existing local or remote-tracking branch into a worktree (or switch the
    main tree when it IS the trunk).

    "origin/feature" is a remote-tracking ref — `git worktree add <dir> origin/feature` detaches
    HEAD. Create a local branch of the same short name tracking it, like `git switch feature`
    does (Electron-op parity).
    """
    requested = _sanitize_branch(raw_name)
    if not requested:
        raise RuntimeError("Branch name is required.")
    # "origin/feature" is a remote-tracking ref, not a branch git can check out — `git worktree add <dir>
    # origin/feature` detaches HEAD. Create a local branch of the same short name that tracks the remote
    # ref, like `git switch feature` does for a branch on exactly one remote. (Parity with the Electron op;
    # a remote gateway serves this mirror, so the desktop's convert-a-branch flow must behave identically.
    # #81724)
    # Every probe here decides the mutation that follows (switch / worktree add), so all run as
    # ``_git_write``: a refused read must not turn into a different mutation.
    remote = _remote_of_ref(root, requested)
    fetched = False
    if not remote and "/" in requested and not _ref_exists(root, f"refs/heads/{requested}", run=_git_write):
        # A tag-pinned narrow clone has no tracking ref for any branch, so the ref-based reading
        # above misreads "origin/feature" as a local branch. When no such local branch exists
        # and the remote carries the branch, fetching it creates the ref; otherwise keep the
        # local-branch reading and its error.
        maybe_remote, maybe_branch = requested.split("/", 1)
        if _git_line(root, ["remote", "get-url", maybe_remote], run=_git_write) and _fetch_tracking_ref(
            root, maybe_remote, maybe_branch
        ):
            remote, fetched = maybe_remote, True
    existing = requested.split("/", 1)[1] if remote else requested
    if not remote and existing == _default_branch(root, run=_git_write):
        _git_ok(root, ["switch", existing])
        return {"path": root, "branch": existing, "repoRoot": root}
    # A new checkout of what git will check out needs room; switching the main tree does not.
    _check_disk_space(root, options, requested if remote else existing)
    target = _unique_dir(os.path.join(root, ".worktrees", _slugify(existing)))
    if remote:
        # Best-effort freshness: on failure (offline, branch gone) the last known ref is still
        # there to branch from.
        fetched = fetched or _fetch_tracking_ref(root, remote, existing)
        if _git_write(root, ["worktree", "add", "--track", "-b", existing, target, requested])[0] != 0:
            # `--track` needs remote.<remote>.fetch to map the ref back to a remote branch; a
            # narrow clone maps only its tag. Branch untracked, then register the branch and
            # wire upstream, but only for a branch the fetch just proved exists: a configured
            # refspec whose source is gone makes every later plain `git fetch` fail.
            _git_ok(root, ["worktree", "add", "-b", existing, target, requested])
            if fetched:
                _git_write(root, ["remote", "set-branches", "--add", remote, existing])
                _git_write(root, ["branch", f"--set-upstream-to={requested}", existing])
    else:
        _git_ok(root, ["worktree", "add", target, existing])
    return {"path": target, "branch": existing, "repoRoot": root}


class WorktreeLowDisk(RuntimeError):
    """A fresh checkout refused for lack of free space; ``ignoreDiskSpace`` creates it anyway."""

    def __init__(self, shortfall):
        from hermes_cli.worktree_space import shortfall_summary
        super().__init__(shortfall_summary(shortfall))
        self.shortfall = shortfall


def _check_disk_space(root: str, options: dict, ref: str) -> None:
    from hermes_cli.worktree_space import worktree_space_shortfall
    shortfall = None if options.get("ignoreDiskSpace") else worktree_space_shortfall(root, ref)
    if shortfall is not None:
        raise WorktreeLowDisk(shortfall)


def worktree_add(cwd: str, options: dict) -> dict:
    options = options or {}
    if not options.get("existingBranch") and options.get("base"):
        _revision_arg(str(options["base"]))  # before _ensure_repo may init a plain folder
    _ensure_repo(cwd)
    root = _main_root(cwd)
    if options.get("existingBranch"):
        result = _worktree_for_existing(root, options["existingBranch"], options)
        if result.get("path") != root:  # a new checkout, not a switch of the main tree
            from hermes_cli.worktree_registry import record_worktree_repo
            record_worktree_repo(root)
        return result

    _check_disk_space(root, options, str(options.get("base") or "HEAD"))
    slug = _slugify(options.get("name") or f"work-{os.urandom(4).hex()}")
    branch = _sanitize_branch(options.get("branch") or "") or f"hermes/{slug}"
    target = _unique_dir(os.path.join(root, ".worktrees", slug))
    args = ["worktree", "add", "-b", branch, target]
    if options.get("base"):
        base = str(options["base"])
        # Fetch just that branch so a stale remote-tracking ref is fresh; fetch failures
        # (offline / no remote) are ignored — git uses the local ref or raises a clear error
        # below if it is entirely missing.
        if base.startswith("origin/"):
            remote_branch = base[len("origin/"):]
            # `base` comes straight from the API, and inside a refspec a glob such as
            # "origin/*" would fetch every branch: only fetch valid branch names.
            if _git_write(root, ["check-ref-format", "--branch", remote_branch])[0] == 0:
                _fetch_tracking_ref(root, "origin", remote_branch)
            # Branching off a remote-tracking ref auto-wires upstream tracking; the user wants
            # a standalone local branch (Electron-op parity).
            args.append("--no-track")
        args += ["--end-of-options", base]
    code, _, err = _git_write(root, args)
    if code != 0:
        if "already exists" not in (err or "").lower():
            raise RuntimeError(err.strip() or "git worktree add failed")
        _git_ok(root, ["worktree", "add", target, branch])
    from hermes_cli.worktree_registry import record_worktree_repo
    record_worktree_repo(root)
    return {"path": target, "branch": branch, "repoRoot": root}


def worktree_remove(cwd: str, worktree_path: str, force: bool) -> dict:
    _git_ok(_main_root(cwd), ["worktree", "remove", *(["--force"] if force else []), worktree_path])
    return {"removed": worktree_path}


def _ref_names(cwd: str, *patterns: str, fmt: str = "%(refname:short)") -> list[str]:
    """Non-empty ``for-each-ref`` lines, newest commit first."""
    out = _git_out(cwd, ["for-each-ref", f"--format={fmt}", "--sort=-committerdate", *patterns])
    return [line.strip() for line in out.split("\n") if line.strip()]


def branch_list(cwd: str) -> list[dict]:
    """Branches for the convert-a-branch picker: local heads first, then remote-tracking
    refs with no local head yet (a teammate's branch without a manual checkout).

    Parity with the Electron op — a remote gateway serves this mirror for the same desktop UI (#81724).
    """
    locals_ = _ref_names(cwd, "refs/heads")
    if not locals_:
        return []
    path_by_branch = {t["branch"]: t["path"] for t in worktree_list(cwd) if t["branch"]}
    trunk = _default_branch(cwd)
    local_set = set(locals_)
    # "origin/HEAD" is a symbolic alias, not a branch; a remote branch tracked locally is
    # reachable via its head (checking out the remote ref detaches).
    remotes = [name for name in _ref_names(cwd, "refs/remotes")
               if not name.endswith("/HEAD") and name.split("/", 1)[-1] not in local_set]
    return [
        *({"name": name, "checkedOut": name in path_by_branch, "isDefault": bool(trunk and name == trunk),
           "isRemote": False, "worktreePath": path_by_branch.get(name)} for name in locals_),
        # Remote rows: no local checkout, and never the local trunk.
        *({"name": name, "checkedOut": False, "isDefault": False, "isRemote": True,
           "worktreePath": None} for name in remotes),
    ]


def branch_switch(cwd: str, branch: str) -> dict:
    target = _sanitize_branch(branch)
    if not target:
        raise RuntimeError("Branch name is required.")
    _git_ok(cwd, ["switch", target])
    return {"branch": target}


def base_branch_list(cwd: str) -> list[dict]:
    """Local heads + remote-tracking refs for the base-branch picker; the remote default
    (origin/HEAD) is flagged so the UI can preselect it."""
    lines = _ref_names(cwd, "refs/heads", "refs/remotes", fmt="%(refname:short)\t%(committerdate:iso)")
    if not lines:
        return []
    # origin/HEAD when a remote exists; else the local default so a no-remote repo still flags its trunk.
    default = _origin_head(cwd) or _default_branch(cwd)
    return [
        {"name": name, "isRemote": name.startswith("origin/"), "isDefault": bool(default and name == default)}
        for name in (line.split("\t")[0] for line in lines)
    ]
