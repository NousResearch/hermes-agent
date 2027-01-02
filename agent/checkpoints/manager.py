"""
Checkpoint Manager — Transparent filesystem snapshots via a single shared
shadow git store.

Creates automatic snapshots of working directories before file-mutating
operations (``write_file``, ``patch``, ``terminal`` with destructive flags),
triggered once per conversation turn.  Provides rollback to any previous
checkpoint.

This is NOT a tool — the LLM never sees it.  It's transparent infrastructure
controlled by the ``checkpoints`` config flag or ``--checkpoints`` CLI flag.

Storage layout (single shared store, git objects deduplicated across projects)
-----------------------------------------------------------------------------

    ~/.hermes/checkpoints/
        store/                          — single bare-ish git repo
            HEAD, config, objects/      — standard git internals (shared)
            refs/hermes/<hash16>        — per-project branch tip
            indexes/<hash16>            — per-project git index
            projects/<hash16>.json      — {workdir, created_at, last_touch}
            info/exclude                — default excludes (shared)
        .last_prune                     — auto-prune idempotency marker
        legacy-<timestamp>/             — archived pre-v2 per-project shadow
                                          repos (auto-migrated on first init)

Why a single store?
-------------------

The pre-v2 design kept a full shadow repo per working directory.  Each one
re-stored most of the project's files under its own ``objects/`` tree, with
zero sharing across worktrees of the same project.  A single user with a
dozen worktrees of the same repo burned ~40 MB each (~500 MB total) storing
the same blobs over and over.  A single shared store lets git's content-
addressable object DB deduplicate across projects and across turns, so adding
a new worktree costs near-zero.

The shadow store uses ``GIT_DIR`` + ``GIT_WORK_TREE`` + ``GIT_INDEX_FILE``
so no git state leaks into the user's project directory.

Auto-maintenance (``agent.checkpoints.maintenance``)
---------------------------------------------------

Shadow state accumulates over time.  ``prune_checkpoints`` deletes refs whose
recorded working directory no longer exists (orphan) or whose last touch is
older than ``retention_days`` (stale), then runs ``git gc --prune=now`` to
reclaim object storage.  A size-cap pass drops the oldest checkpoints per
project until total store size is under ``max_total_size_mb``.
"""

import contextlib
import hashlib
import json
import logging
import os
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath
from agent.checkpoints.candidates import count_candidates
from agent.checkpoints.user_ignores import checkout_tree, config_ignored
from hermes_constants import get_hermes_home
from hermes_cli._subprocess_compat import selected_git_env, windows_hide_flags
from hermes_platform.resolver.git import resolve_usable_git
from typing import Optional

from utils import env_int

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

def _resolve_checkpoint_base() -> Path:
    """Active profile's checkpoint root, resolved per call: under the multiplexed gateway one
    process serves every profile, so an import-time value would write every profile's
    code-edit checkpoints into the launch profile's store."""
    return get_hermes_home() / "checkpoints"

# Single shared store directory under the checkpoint base.
_STORE_DIRNAME = "store"
_REFS_PREFIX = "refs/hermes"
# Commit-body line carrying a snapshot's exact take time (listings read only the subject).
TAKEN_AT_TRAILER = "Hermes-Taken-At"
_INDEXES_DIRNAME = "indexes"
_PROJECTS_DIRNAME = "projects"
_LEDGERS_DIRNAME = "ledgers"
_LEGACY_PREFIX = "legacy-"
_PRUNE_MARKER_NAME = ".last_prune"

# Agent-write ledger cap: newest entries retained per project.
_LEDGER_MAX_ENTRIES = 2000

DEFAULT_EXCLUDES = [
    # Dependency / build output
    "node_modules/",
    "dist/",
    "build/",
    "target/",
    "out/",
    ".next/",
    ".nuxt/",
    # Caches
    "__pycache__/",
    "*.pyc",
    "*.pyo",
    ".cache/",
    ".pytest_cache/",
    ".mypy_cache/",
    ".ruff_cache/",
    "coverage/",
    ".coverage",
    # Virtualenvs
    ".venv/",
    "venv/",
    "env/",
    # VCS
    ".git/",
    ".hg/",
    ".svn/",
    # Worktrees (Hermes convention — don't recursively snapshot siblings)
    ".worktrees/",
    # Native / compiled binaries
    "*.so",
    "*.dylib",
    "*.dll",
    "*.o",
    "*.a",
    "*.jar",
    "*.class",
    "*.exe",
    "*.obj",
    # Media / large binaries
    "*.mp4",
    "*.mov",
    "*.mkv",
    "*.webm",
    "*.zip",
    "*.tar",
    "*.tar.gz",
    "*.tgz",
    "*.7z",
    "*.rar",
    "*.iso",
    # Secrets
    ".env",
    ".env.*",
    ".env.local",
    ".env.*.local",
    # OS junk
    ".DS_Store",
    "Thumbs.db",
    # Logs
    "*.log",
    # Hermes browser profiles (CDP / agent-browser user-data dirs): locked SQLite files and
    # hundreds of MB of cache that are never project state.
    "chrome_cdp_profile/",
    "agent-browser-chrome-*/",
    "claude-directsdk-*/",  # model-provider scratch dirs, deleted mid-run
]

# Git subprocess timeout (seconds).
_GIT_TIMEOUT: int = max(10, min(60, env_int("HERMES_CHECKPOINT_TIMEOUT", 30)))

# Max files to snapshot — skip huge directories to avoid slowdowns.
_MAX_FILES = 50_000

# Valid git commit hash pattern: 4–40 hex chars (short or full SHA-1/SHA-256).
_COMMIT_HASH_RE = re.compile(r'^[0-9a-fA-F]{4,64}$')


# ---------------------------------------------------------------------------
# Input validation helpers
# ---------------------------------------------------------------------------

def _validate_commit_hash(commit_hash: str) -> Optional[str]:
    """Validate a commit hash to prevent git argument injection.

    Returns an error string if invalid, None if valid.
    Values starting with '-' would be interpreted as git flags
    (e.g., '--patch', '-p') instead of revision specifiers.
    """
    if not commit_hash or not commit_hash.strip():
        return "Empty commit hash"
    if commit_hash.startswith("-"):
        return f"Invalid commit hash (must not start with '-'): {commit_hash!r}"
    if not _COMMIT_HASH_RE.match(commit_hash):
        return f"Invalid commit hash (expected 4-64 hex characters): {commit_hash!r}"
    return None


def _validate_file_path(file_path: str, working_dir: str) -> Optional[str]:
    """Return an error for empty, absolute or out-of-directory selections."""
    if not file_path or not file_path.strip():
        return "Empty file path"
    if os.path.isabs(file_path):
        return f"File path must be relative, got absolute path: {file_path!r}"
    abs_workdir = _normalize_path(working_dir)
    resolved = (abs_workdir / file_path).resolve()
    try:
        resolved.relative_to(abs_workdir)
    except ValueError:
        return f"File path escapes the working directory via traversal: {file_path!r}"
    return None


# ---------------------------------------------------------------------------
# Path / hash helpers
# ---------------------------------------------------------------------------

def _tree_has(candidate: str, tree_paths: set[str]) -> bool:
    name = candidate.rstrip("/")
    return bool(name) and name != "." and (name in tree_paths or any(p.startswith(name + "/") for p in tree_paths))


def _selection_from_cwd(file_path: str, cwd_dir: str, abs_dir: str, ls_tree_out: str) -> tuple[str, str]:
    """Return ``(fs_path, git_pathspec)`` at ``abs_dir`` for a subfolder selection."""
    if cwd_dir == abs_dir or file_path.startswith(":"):
        return file_path, file_path
    raw = file_path.replace("\\", "/")
    rel = Path(os.path.relpath(cwd_dir, abs_dir)).as_posix()
    esc_rel = re.sub(r"([*?\[])", r"[\1]", rel.replace("\\", "\\\\"))
    tree_paths = {record.split("\t", 1)[1] for record in ls_tree_out.split("\x00") if "\t" in record}
    if raw == "." or raw.startswith("./") or ".." in PurePosixPath(raw).parts:
        local = posixpath.normpath(raw)
        if local == ".." or local.startswith(("../", "/")):
            return "", ""
        target = (PurePosixPath(rel) / local).as_posix()
        return target, (f":(literal){target}" if local == "." or _tree_has(target, tree_paths) else f"{esc_rel}/{local}")
    text = PurePosixPath(raw).as_posix()
    if _tree_has(text, tree_paths):
        return text, f":(literal){text}"
    from_cwd = (PurePosixPath(rel) / text).as_posix()
    if _tree_has(from_cwd, tree_paths):
        return from_cwd, f":(literal){from_cwd}"
    return (from_cwd, f"{esc_rel}/{text}") if {"*", "?", "["} & set(text) else (text, text)


def _normalize_path(path_value: str) -> Path:
    return Path(path_value).expanduser().resolve()


def _project_hash(working_dir: str) -> str:
    """Deterministic per-project hash: sha256(abs_path)[:16]."""
    abs_path = str(_normalize_path(working_dir))
    return hashlib.sha256(abs_path.encode()).hexdigest()[:16]


def _store_path(base: Optional[Path] = None) -> Path:
    """Return the single shared shadow store path."""
    return (base or _resolve_checkpoint_base()) / _STORE_DIRNAME


def _store_has_head(store: Path) -> bool:
    return (store / "HEAD").exists()


def _index_path(store: Path, dir_hash: str) -> Path:
    return store / _INDEXES_DIRNAME / dir_hash


def _store_pathspecs(base: Path, working_dir) -> list[str]:
    """Pathspecs naming the checkpoint base and its ``store_lock`` file inside ``working_dir``.

    Empty when the base is outside the working directory (or is the working directory
    itself, where excluding ``.`` would stage nothing).
    """
    try:
        rel = _normalize_path(str(base)).relative_to(_normalize_path(str(working_dir)))
    except (OSError, ValueError):
        return []
    if not rel.parts:
        return []
    lock = rel.parent / f".{rel.name}.lock"
    return [rel.as_posix(), lock.as_posix()]


def _stage_all_args(base: Path, working_dir) -> list[str]:
    """``git add -A`` that never stages the checkpoint base itself.

    With HERMES_HOME (or a profile home) as the working directory the store sits inside
    the snapshotted tree: every snapshot then staged the previous one's packfiles and
    index, the store grew by about its own size per checkpoint, and the eventual
    ``add -A`` timeout left ``indexes/<hash>.lock`` behind. Exclude the base and its
    ``store_lock`` file by pathspec, which works at any nesting depth without rewriting
    the store's ``info/exclude``.
    """
    return ["add", "-A", *_exclude_store_args(base, working_dir)]


def _exclude_store_args(base: Path, working_dir) -> list[str]:
    """``-- :(exclude)<base> :(exclude)<lock>`` for git commands, or ``[]`` when not needed."""
    paths = _store_pathspecs(base, working_dir)
    return ["--", *(f":(exclude){p}" for p in paths)] if paths else []


def _unstage_store(store: Path, working_dir, index_file: Path) -> None:
    """Drop the base from an index re-seeded from a checkpoint taken before it was excluded.

    An exclude pathspec only stops ``add -A`` from staging new store paths; it leaves
    entries already in the index alone, so a project whose earlier snapshots captured
    the store would carry them into every later snapshot. ``--cached`` keeps the files on
    disk; ``-f`` is needed because a live store's index/ref files always differ from the
    copies the old snapshot recorded.
    """
    paths = _store_pathspecs(store.parent, working_dir)
    if paths:
        _run_git(
            ["rm", "--cached", "-r", "-f", "-q", "--ignore-unmatch", "--", *paths],
            store, working_dir, index_file=index_file,
        )


def _unstage_excluded(store: Path, working_dir, index_file: Path) -> Optional[int]:
    """Drop paths the store's excludes now cover from an index re-seeded from an older checkpoint.

    ``add -A`` honours ``info/exclude`` only for paths it is not already tracking, so a
    directory excluded after it was first captured (browser profiles) would otherwise stay in
    every later snapshot. Returns how many paths were dropped, or None on failure.
    """
    ok, out, _ = _run_git(
        ["ls-files", "--cached", "--ignored", "-z", f"--exclude-from={store / 'info' / 'exclude'}"],
        store, working_dir, index_file=index_file,
    )
    if not ok:
        return None
    paths = [p for p in out.split("\x00") if p]
    for i in range(0, len(paths), 200):
        ok, _, _ = _run_git(
            ["rm", "--cached", "-f", "-q", "--ignore-unmatch", "--", *paths[i:i + 200]],
            store, working_dir, index_file=index_file,
            extra_env={"GIT_LITERAL_PATHSPECS": "1"},
        )
        if not ok:
            return None
    return len(paths)


# ``projects/<hash>.json`` keys naming a tree sha that holds no path ``info/exclude`` (at
# that sha256) ignores. ``ls-files --ignored --exclude-from`` reads only the index entries and
# that file, so re-seeding the index from a commit with that tree makes ``_unstage_excluded``
# a no-op — and keying on the tree survives ``Pruner.trim`` rewriting commit SHAs at the limit.
_CLEAN_EXCLUDE_TREE = "clean_exclude_tree"
_CLEAN_EXCLUDE_HASH = "clean_exclude_hash"


def _read_project_meta(store: Path, dir_hash: str) -> dict:
    try:
        meta = json.loads(_project_meta_path(store, dir_hash).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return meta if isinstance(meta, dict) else {}


def _record_clean_exclude(store: Path, dir_hash: str, tree_sha: str, exclude_digest: str) -> None:
    meta = _read_project_meta(store, dir_hash)
    # Unreadable or partial metadata: writing back only the cache keys would erase workdir and
    # the parent identity, and orphan pruning would then delete this live project's ref.
    if "workdir" not in meta:
        return
    if meta.get(_CLEAN_EXCLUDE_TREE) == tree_sha and meta.get(_CLEAN_EXCLUDE_HASH) == exclude_digest:
        return
    meta[_CLEAN_EXCLUDE_TREE] = tree_sha
    meta[_CLEAN_EXCLUDE_HASH] = exclude_digest
    try:
        _project_meta_path(store, dir_hash).write_text(json.dumps(meta), encoding="utf-8")
    except OSError as exc:
        logger.debug("Could not record checkpoint exclude state for %s: %s", dir_hash, exc)


def _drop_excluded(
    store: Path, working_dir, index_file: Path, dir_hash: str,
    seeded_tree: Optional[str], exclude_digest: Optional[str],
) -> Optional[bool]:
    """Run :func:`_unstage_excluded` unless the index was seeded from a tree recorded clean.

    Returns whether the index is now exactly the clean tree of ``seeded_tree`` (the
    precondition for recording the next tree clean), or None when unstaging failed.
    """
    if seeded_tree and exclude_digest:
        meta = _read_project_meta(store, dir_hash)
        if (meta.get(_CLEAN_EXCLUDE_TREE) == seeded_tree
                and meta.get(_CLEAN_EXCLUDE_HASH) == exclude_digest):
            return True
    dropped = _unstage_excluded(store, working_dir, index_file)
    if dropped is None:
        return None
    clean = bool(seeded_tree) and dropped == 0
    if clean and exclude_digest:
        _record_clean_exclude(store, dir_hash, seeded_tree, exclude_digest)
    return clean


def _keeps_paths_clean(name_status_z: str) -> bool:
    """Whether a ``diff-index --name-status -z`` delta only modifies or deletes paths.

    An added path may be one a ``.gitignore`` negation let ``add -A`` stage although
    ``info/exclude`` ignores it, and a type change can turn a file into a gitlink that a
    directory pattern matches; either can make the new tree unclean.
    """
    return set(name_status_z.split("\x00")[0::2]) <= {"M", "D", ""}


def _size_exceeds(path: str, cap_bytes: int) -> bool:
    """The one size-cap predicate: an unstattable path is not claimed to be oversize."""
    try:
        return os.stat(path).st_size > cap_bytes
    except OSError:
        return False


def _ledger_path(store: Path, dir_hash: str) -> Path:
    return store / _LEDGERS_DIRNAME / f"{dir_hash}.json"


def _hash_file(path: Path) -> Optional[str]:
    """Streaming sha256 of a file's bytes. None if unreadable/missing."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _load_ledger(store: Path, dir_hash: str) -> dict[str, dict]:
    """Load the agent-write ledger: {relpath: {"sha256": ..., "ts": ...}}.

    The ledger records the content hash of every file the last successful
    ``write_file`` / ``patch`` produced, so restores can tell "Hermes wrote
    this" apart from "the user hand-edited this afterwards".
    """
    try:
        raw = _ledger_path(store, dir_hash).read_text(encoding="utf-8-sig")
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_ledger(store: Path, dir_hash: str, ledger: dict[str, dict]) -> None:
    """Persist the agent-write ledger, capped to the newest entries."""
    try:
        if len(ledger) > _LEDGER_MAX_ENTRIES:
            newest = sorted(
                ledger.items(),
                key=lambda kv: kv[1].get("ts", 0) if isinstance(kv[1], dict) else 0,
                reverse=True,
            )[:_LEDGER_MAX_ENTRIES]
            ledger = dict(newest)
        path = _ledger_path(store, dir_hash)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(ledger), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        logger.debug("Failed to save agent-write ledger for %s", dir_hash, exc_info=True)


def _ref_name(dir_hash: str) -> str:
    return f"{_REFS_PREFIX}/{dir_hash}"


def _gitlink_paths(ls_tree_z: str) -> list[str]:
    """Paths of gitlinks (nested repositories stored as a commit reference, not
    their files) in ``git ls-tree -r -z`` output."""
    return [
        record.split("\t", 1)[1]
        for record in ls_tree_z.split("\x00")
        if record.startswith("160000 commit ") and "\t" in record
    ]


def _uncaptured_note(nested_repos: list[str]) -> str:
    """Checkpoint-message suffix naming nested repositories whose files were
    not captured, so every /rollback listing discloses it."""
    shown = ", ".join(nested_repos[:3])
    more = f" (+{len(nested_repos) - 3})" if len(nested_repos) > 3 else ""
    return f" [nested git repos not captured: {shown}{more}]"


def _project_meta_path(store: Path, dir_hash: str) -> Path:
    return store / _PROJECTS_DIRNAME / f"{dir_hash}.json"


# ---------------------------------------------------------------------------
# Git env
# ---------------------------------------------------------------------------

def _git_env(
    store: Path,
    working_dir: str,
    index_file: Optional[Path] = None,
) -> dict:
    """Build env dict that redirects git to the shared store.

    The shared store is internal Hermes infrastructure — it must NOT inherit
    the user's global or system git config.  User-level settings like
    ``commit.gpgsign = true``, signing hooks, or credential helpers would
    either break background snapshots or, worse, spawn interactive prompts
    (pinentry GUI windows) mid-session every time a file is written.

    Isolation strategy:
    * ``GIT_CONFIG_GLOBAL=<os.devnull>`` — ignore ``~/.gitconfig`` (git 2.32+).
    * ``GIT_CONFIG_SYSTEM=<os.devnull>`` — ignore ``/etc/gitconfig`` (git 2.32+).
    * ``GIT_CONFIG_NOSYSTEM=1`` — legacy belt-and-suspenders for older git.

    ``index_file``, if given, forces git to use a per-project index under
    ``store/indexes/<hash>`` so projects don't race on a shared index.
    """
    normalized_working_dir = _normalize_path(working_dir)
    # git child with hand-isolated config env; exact preservation — a HOME
    # rewrite would change which ~/.gitconfig the isolation vars are hiding.
    from terminal_backends.local import build_subprocess_env

    env = selected_git_env(build_subprocess_env(scrub_secrets=False, inherit_profile_home=False))
    env["GIT_DIR"] = str(store)
    env["GIT_WORK_TREE"] = str(normalized_working_dir)
    env.pop("GIT_NAMESPACE", None)
    env.pop("GIT_ALTERNATE_OBJECT_DIRECTORIES", None)
    if index_file is not None:
        env["GIT_INDEX_FILE"] = str(index_file)
    else:
        env.pop("GIT_INDEX_FILE", None)
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_SYSTEM"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    return env


# A lock younger than this may belong to a git that has not flushed yet.
# Older locks are removed only when no live process still has the file open.
_STALE_LOCK_SECONDS = 60.0


def _index_lock_path(store: Path, index_file: Optional[Path]) -> Path:
    """Lock path for this git call: ``$GIT_INDEX_FILE.lock`` or ``$GIT_DIR/index.lock``."""
    if index_file is not None:
        return Path(str(index_file) + ".lock")
    return store / "index.lock"


def _lock_open_by_live_process(lock_path: Path) -> Optional[bool]:
    """Whether a live process has ``lock_path`` open.

    ``False`` means no open fd was found. ``True`` means one was. ``None``
    means this platform cannot prove it, so the caller must not unlink.
    """
    if sys.platform == "win32":
        # Windows refuses to unlink a file another process has open.
        return None
    proc_fd = Path("/proc") / "self" / "fd"
    if proc_fd.is_dir():
        target = os.path.realpath(lock_path)
        for pid_dir in Path("/proc").glob("[0-9]*"):
            try:
                fd_dir = pid_dir / "fd"
                if any(os.readlink(entry.path) == target for entry in os.scandir(fd_dir)):
                    return True
            except OSError:
                continue
        return False
    lsof = shutil.which("lsof") or next(
        (p for p in ("/usr/sbin/lsof", "/usr/bin/lsof") if os.path.isfile(p)),
        None,
    )
    if lsof is None:
        return None
    try:
        found = subprocess.run(
            [lsof, "-F", "p", "--", str(lock_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            stdin=subprocess.DEVNULL,
            check=False,
            creationflags=windows_hide_flags(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if any(line.startswith("p") and line[1:].strip() for line in found.stdout.splitlines()):
        return True
    if found.returncode not in (0, 1):
        return None
    return False


def _clear_stale_index_lock(store: Path, index_file: Optional[Path] = None) -> None:
    """Drop an ``index.lock`` left by a crashed git. Never drop one still held.

    Checkpoint git calls are serial per session, but a slow ``git add`` can
    hold its lock longer than ``_STALE_LOCK_SECONDS``. Age alone is not proof
    the writer is gone: a live fd (or an inconclusive probe) keeps the lock.
    """
    lock_path = _index_lock_path(store, index_file)
    try:
        mtime = lock_path.stat().st_mtime
    except FileNotFoundError:
        return
    except OSError:
        return
    age = time.time() - mtime
    if age < _STALE_LOCK_SECONDS:
        return
    held = _lock_open_by_live_process(lock_path)
    if held is True or (held is None and sys.platform != "win32"):
        logger.warning(
            "Leaving index.lock at %s (age=%.0fs); a live process may still hold it",
            lock_path,
            age,
        )
        return
    try:
        if lock_path.stat().st_mtime != mtime:
            return
        lock_path.unlink()
        logger.warning("Removed stale index.lock (age=%.0fs) at %s", age, lock_path)
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.warning("Failed to remove stale index.lock at %s: %s", lock_path, exc)


def _run_git(
    args: list[str],
    store: Path,
    working_dir: str,
    timeout: int = _GIT_TIMEOUT,
    allowed_returncodes: Optional[set[int]] = None,
    index_file: Optional[Path] = None,
    extra_env: Optional[dict[str, str]] = None,
) -> tuple[bool, str, str]:
    """Run a git command against the shared store.  Returns (ok, stdout, stderr).

    ``allowed_returncodes`` suppresses error logging for known/expected non-zero
    exits while preserving the normal ``ok = (returncode == 0)`` contract.
    Example: ``git diff --cached --quiet`` returns 1 when changes exist.
    """
    normalized_working_dir = _normalize_path(working_dir)
    if not normalized_working_dir.exists():
        msg = f"working directory not found: {normalized_working_dir}"
        logger.error("Git command skipped: %s (%s)", " ".join(["git"] + list(args)), msg)
        return False, "", msg
    if not normalized_working_dir.is_dir():
        msg = f"working directory is not a directory: {normalized_working_dir}"
        logger.error("Git command skipped: %s (%s)", " ".join(["git"] + list(args)), msg)
        return False, "", msg

    env = _git_env(store, str(normalized_working_dir), index_file=index_file)
    if extra_env:
        env.update(extra_env)
    git = resolve_usable_git(env)
    if git is None:
        return False, "", "git is not installed or not on PATH"
    cmd = [git, *args]
    allowed_returncodes = allowed_returncodes or set()
    # A crashed git leaves index.lock behind and every later checkpoint op
    # fails with "File exists". Only a lock no live process still holds is removed.
    _clear_stale_index_lock(store, index_file)

    try:
        # NUL-delimited git output contains literal filenames, not text lines.
        text_options = {} if "-z" in args else {"text": True, "encoding": "utf-8", "errors": "replace"}
        result = subprocess.run(
            cmd,
            capture_output=True,
            **text_options,
            timeout=timeout,
            env=env,
            cwd=str(normalized_working_dir),
            stdin=subprocess.DEVNULL,
            # Checkpoints fire several bare git calls per turn from the
            # console-less desktop/gateway backend; suppress the per-call
            # conhost flash on Windows (no-op on POSIX).
            creationflags=windows_hide_flags(),
            check=False,
        )
        ok = result.returncode == 0
        stdout = os.fsdecode(result.stdout) if "-z" in args else result.stdout.strip()
        stderr = result.stderr.decode("utf-8", errors="replace").strip() if "-z" in args else result.stderr.strip()
        if not ok and result.returncode not in allowed_returncodes:
            logger.error(
                "Git command failed: %s (rc=%d) stderr=%s",
                " ".join(cmd), result.returncode, stderr,
            )
        return ok, stdout, stderr
    except subprocess.TimeoutExpired:
        msg = f"git timed out after {timeout}s: {' '.join(cmd)}"
        logger.error(msg, exc_info=True)
        return False, "", msg
    except FileNotFoundError as exc:
        missing_target = getattr(exc, "filename", None)
        if missing_target == "git":
            logger.error("Git executable not found: %s", " ".join(cmd), exc_info=True)
            return False, "", "git not found"
        msg = f"working directory not found: {normalized_working_dir}"
        logger.error("Git command failed before execution: %s (%s)", " ".join(cmd), msg, exc_info=True)
        return False, "", msg
    except Exception as exc:
        logger.error("Unexpected git error running %s: %s", " ".join(cmd), exc, exc_info=True)
        return False, "", str(exc)


def _git_out(args: list[str], store: Path, working_dir: str, rc: Optional[set[int]] = None) -> str:
    """stdout of a successful git call, else ``""``."""
    ok, out, _ = _run_git(args, store, working_dir, allowed_returncodes=rc)
    return out if ok else ""


def _ref_tip(store: Path, working_dir: str, ref: str) -> Optional[str]:
    """Commit sha at ``ref``, or None when the ref does not exist (or lookup failed)."""
    return _ref_tip_and_tree(store, working_dir, ref)[1]


def _ref_tip_and_tree(
    store: Path, working_dir: str, ref: str,
) -> tuple[bool, Optional[str], Optional[str]]:
    """``(ok, commit_sha, tree_sha)`` at ``ref``.

    ``ok=True, None, None`` means the ref genuinely does not exist yet; ``ok=False``
    means git failed (timeout, I/O error), so the caller must abort rather than
    treating an existing ref as absent.
    """
    ok, out, _ = _run_git(
        ["for-each-ref", "--format=%(objectname) %(tree)", ref],
        store, working_dir,
    )
    if not ok:
        return False, None, None
    parts = out.split()
    if len(parts) == 2:
        return True, parts[0], parts[1]
    return True, None, None


def _unlink_quiet(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Store initialisation + legacy migration
# ---------------------------------------------------------------------------

def _migrate_legacy_store(base: Path) -> Optional[Path]:
    """Move pre-v2 per-project shadow repos into a ``legacy-<ts>/`` dir.

    The pre-v2 layout had one shadow git repo per working directory directly
    under the checkpoint base.  The v2 layout wants a single ``store/`` dir.
    Rather than delete the old data (users might want to recover), rename
    everything except our own v2 entries into ``legacy-<timestamp>/``.  The
    legacy dir is subject to the same retention sweep and can be manually
    cleared with ``hermes checkpoints clear-legacy``.

    Returns the legacy-archive path, or None if nothing to migrate.
    """
    if not base.exists():
        return None
    legacy_root: Optional[Path] = None
    # Reserved top-level entries managed by v2.
    reserved = {_STORE_DIRNAME, _PRUNE_MARKER_NAME}
    for child in list(base.iterdir()):
        name = child.name
        if name in reserved or name.startswith(_LEGACY_PREFIX):
            continue
        # Candidate: pre-v2 shadow repo (has HEAD) OR stray dir.  Either way
        # we archive it so v2 starts clean.
        if legacy_root is None:
            stamp = time.strftime("%Y%m%d-%H%M%S")
            legacy_root = base / f"{_LEGACY_PREFIX}{stamp}"
            try:
                legacy_root.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                logger.warning("Could not create legacy archive dir: %s", exc)
                return None
        dest = legacy_root / name
        try:
            shutil.move(str(child), str(dest))
        except OSError as exc:
            logger.warning("Could not archive legacy checkpoint %s: %s", child, exc)
    if legacy_root is not None:
        logger.info(
            "Migrated pre-v2 checkpoint repos to %s. "
            "Clear with `hermes checkpoints clear-legacy` when safe.",
            legacy_root,
        )
    return legacy_root


def _init_store(store: Path, working_dir: str) -> Optional[str]:
    """Initialise the shared shadow store if needed.  Returns error or None.

    Also performs one-time migration of pre-v2 per-directory shadow repos
    into ``legacy-<timestamp>/``.
    """
    base = store.parent
    # One-time legacy migration before we create the store.
    if not store.exists():
        try:
            base.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return f"Could not create checkpoint base: {exc}"
        # Only migrate if the base dir has pre-existing content that isn't
        # our own v2 layout.
        _migrate_legacy_store(base)

    if (store / "HEAD").exists():
        _write_default_excludes(store)  # a store made by an older build gets new excludes too
        return None

    store.mkdir(parents=True, exist_ok=True)
    (store / _INDEXES_DIRNAME).mkdir(exist_ok=True)
    (store / _PROJECTS_DIRNAME).mkdir(exist_ok=True)

    # ``git init --bare`` rejects GIT_WORK_TREE, so we can't use _run_git
    # here (which always sets GIT_DIR + GIT_WORK_TREE).  Use a raw
    # subprocess with just the config-isolation env vars.
    from terminal_backends.local import build_subprocess_env

    init_env = selected_git_env(build_subprocess_env(scrub_secrets=False, inherit_profile_home=False))
    init_env["GIT_CONFIG_GLOBAL"] = os.devnull
    init_env["GIT_CONFIG_SYSTEM"] = os.devnull
    init_env["GIT_CONFIG_NOSYSTEM"] = "1"
    # Drop any inherited GIT_* that would interfere.
    for k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_NAMESPACE",
              "GIT_ALTERNATE_OBJECT_DIRECTORIES"):
        init_env.pop(k, None)
    try:
        git = resolve_usable_git(init_env)
        if git is None:
            return "Shadow store init failed: git is not installed or not on PATH"
        result = subprocess.run(
            [git, "init", "--bare", str(store)],
            capture_output=True, text=True, encoding='utf-8', errors='replace',
            env=init_env, timeout=_GIT_TIMEOUT,
            stdin=subprocess.DEVNULL,
            creationflags=windows_hide_flags(),
            check=False,
        )
        if result.returncode != 0:
            return f"Shadow store init failed: {result.stderr.strip()}"
    except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
        return f"Shadow store init failed: {exc}"

    # Per-store config (isolated by env vars above, but belt-and-suspenders).
    # Use the base dir as the working_dir for config commands — it always
    # exists since we just created the store inside it.
    cfg_wd = str(base)
    _run_git(["config", "user.email", "hermes@local"], store, cfg_wd)
    _run_git(["config", "user.name", "Hermes Checkpoint"], store, cfg_wd)
    _run_git(["config", "commit.gpgsign", "false"], store, cfg_wd)
    _run_git(["config", "tag.gpgSign", "false"], store, cfg_wd)
    _run_git(["config", "gc.auto", "0"], store, cfg_wd)

    _write_default_excludes(store)

    logger.debug("Initialised checkpoint store at %s", store)
    return None


def _write_default_excludes(store: Path) -> None:
    """(Re)write the store's ``info/exclude`` when it differs from :data:`DEFAULT_EXCLUDES`."""
    exclude = store / "info" / "exclude"
    text = "\n".join(DEFAULT_EXCLUDES) + "\n"
    try:
        if exclude.is_file() and exclude.read_text(encoding="utf-8-sig") == text:
            return
        exclude.parent.mkdir(exist_ok=True)
        exclude.write_text(text, encoding="utf-8")
    except OSError as exc:
        logger.debug("Could not write checkpoint excludes: %s", exc)


def _volume_evidence(workdir: Path) -> dict:
    """Record the identity of ``workdir``'s parent while the project is live.

    ``(st_dev, st_ino)`` of the parent directory, captured at a moment when
    the workdir itself is reachable, identifies the *directory* — not just
    the path.  A mount point resolves to the mounted filesystem's root while
    the volume is attached and to the underlying (underlay) directory after
    unmount: same path, different directory, different ``(st_dev, st_ino)``.
    Orphan pruning uses this to distinguish "the project was deleted out of
    the directory we knew" from "a different directory is now visible at
    that path because the volume is detached".

    Returns ``{}`` when the workdir is not currently reachable, when the
    filesystem does not provide a usable directory identity (a zero
    ``st_dev`` or ``st_ino`` — e.g. Windows filesystems without file IDs and
    some network shares), or when the probe fails — callers treat all of
    these as "no evidence recorded" and orphan pruning stays conservative
    for the project (never classified as orphan; retention still applies).
    """
    try:
        if not workdir.exists():
            return {}
        st = workdir.parent.stat()
        if not st.st_dev or not st.st_ino:
            return {}
        return {
            "workdir_parent_dev": st.st_dev,
            "workdir_parent_ino": st.st_ino,
        }
    except OSError:
        return {}


def _register_project(store: Path, working_dir: str) -> None:
    """Create or update ``projects/<hash>.json`` with workdir + timestamps."""
    dir_hash = _project_hash(working_dir)
    meta_path = _project_meta_path(store, dir_hash)
    now = time.time()
    meta: dict = {"workdir": str(_normalize_path(working_dir)),
                  "created_at": now, "last_touch": now}
    evidence = _volume_evidence(_normalize_path(working_dir))
    if evidence:
        meta.update(evidence)
    if meta_path.exists():
        try:
            existing = json.loads(meta_path.read_text(encoding="utf-8-sig"))
            if isinstance(existing, dict):
                meta["created_at"] = existing.get("created_at", now)
                if not evidence:
                    # Fresh probe failed — keep the previously recorded
                    # parent identity rather than dropping it. Stale evidence
                    # only makes pruning MORE conservative (mismatch => not
                    # an orphan).
                    for key in ("workdir_parent_dev", "workdir_parent_ino"):
                        if key in existing:
                            meta[key] = existing[key]
        except (OSError, ValueError):
            pass
    try:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    except OSError as exc:
        logger.debug("Could not write project metadata %s: %s", meta_path, exc)


def _touch_project(store: Path, working_dir: str) -> None:
    """Update last_touch for a project, preserving created_at."""
    dir_hash = _project_hash(working_dir)
    meta_path = _project_meta_path(store, dir_hash)
    if not meta_path.exists():
        _register_project(store, working_dir)
        return
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    meta["workdir"] = str(_normalize_path(working_dir))
    meta["last_touch"] = time.time()
    meta.setdefault("created_at", meta["last_touch"])
    # Refresh the parent-directory identity while the project is observably
    # live — a remount can legitimately change it (new device, new inode).
    # On probe failure the previous evidence is kept: stale evidence can only
    # make pruning MORE conservative (mismatch => not an orphan).
    evidence = _volume_evidence(_normalize_path(working_dir))
    if evidence:
        meta.update(evidence)
    try:
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    except OSError as exc:
        logger.debug("Could not update project metadata %s: %s", meta_path, exc)


def _touch_or_forget_project(store: Path, working_dir: str) -> None:
    """Bookkeeping for a refused directory: with snapshots it is still in use, so retention must
    keep them; without any, the registration came from a build that wrote it before the size check."""
    dir_hash = _project_hash(working_dir)
    ok, has_snapshot, _ = _run_git(["for-each-ref", _ref_name(dir_hash)], store, working_dir)
    if ok and not has_snapshot:
        _unlink_quiet(_project_meta_path(store, dir_hash))
    else:
        _touch_project(store, working_dir)


def _list_projects(store: Path) -> list[dict]:
    """Return all registered projects under the store."""
    projects_dir = store / _PROJECTS_DIRNAME
    if not projects_dir.exists():
        return []
    out: list[dict] = []
    for meta_path in projects_dir.glob("*.json"):
        dir_hash = meta_path.stem
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(meta, dict):
            continue
        meta["_hash"] = dir_hash
        out.append(meta)
    return out


def _pre_v2_shadow_repos(base: Path) -> list[dict]:
    """Return pre-v2 per-project shadow repos still directly under ``base``.

    Pre-v2 layout kept one shadow git repo per working directory directly
    under the checkpoint base (identified by a ``HEAD`` file).  This is the
    single source of truth for that scan so a preview built from it (e.g.
    ``store_status``) always matches what ``prune_checkpoints`` deletes.
    """
    out: list[dict] = []
    if not base.exists():
        return out
    for child in base.iterdir():
        if not child.is_dir():
            continue
        if child.name == _STORE_DIRNAME or child.name.startswith(_LEGACY_PREFIX):
            continue
        if not (child / "HEAD").exists():
            continue
        workdir: Optional[str] = None
        marker_unreadable = False
        wd_marker = child / "HERMES_WORKDIR"
        if wd_marker.exists():
            try:
                workdir = wd_marker.read_text(encoding="utf-8-sig").strip()
            except (OSError, UnicodeDecodeError):
                # The marker is there, we just could not read it. That is
                # not evidence the project is gone — never delete on it.
                workdir = None
                marker_unreadable = True
        out.append({
            "path": child,
            "workdir": workdir,
            "exists": bool(workdir) and Path(workdir).exists(),
            "marker_unreadable": marker_unreadable,
        })
    return out


def _dir_file_count(path: str, *, fresh: bool = False) -> int:
    """Count checkpoint candidates, pruning the default excludes; stops at the first one past the limit."""
    try:
        root = str(_normalize_path(path))
    except OSError:
        return 0
    return count_candidates(root, tuple(DEFAULT_EXCLUDES), _MAX_FILES, fresh=fresh)


def _too_broad(abs_dir: str) -> bool:
    """``/``, the user's home and every ancestor of it: never a project, always huge."""
    home = Path.home().resolve()
    return Path(abs_dir) in {Path("/"), home, *home.parents}


def _dir_size_bytes(path: Path) -> int:
    """Best-effort recursive size in bytes.  Returns 0 on error."""
    total, pending = 0, [str(path)]
    while pending:
        with contextlib.suppress(OSError), os.scandir(pending.pop()) as entries:
            for entry in entries:
                with contextlib.suppress(OSError):
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(entry.path)
                    elif entry.is_file():
                        total += entry.stat().st_size
    return total


# ---------------------------------------------------------------------------
# CheckpointManager
# ---------------------------------------------------------------------------

class CheckpointManager:
    """Manages automatic filesystem checkpoints.

    Designed to be owned by AIAgent.  Call ``new_turn()`` at the start of
    each conversation turn and ``ensure_checkpoint(dir, reason)`` before
    any file-mutating tool call.  The manager deduplicates so at most one
    snapshot is taken per directory per turn.

    Parameters
    ----------
    enabled : bool
        Master switch (from config / CLI flag).
    max_snapshots : int
        Keep at most this many checkpoints per directory.
    max_total_size_mb : int
        Hard ceiling on total store size.  Oldest checkpoints per project
        are dropped when the store exceeds this after a commit.
    max_file_size_mb : int
        Skip adding any single file larger than this to a checkpoint.
        (Implemented via pre-stage pathspec excludes + a post-stage size check.)
    """

    def __init__(
        self,
        enabled: bool = False,
        max_snapshots: int = 20,
        max_total_size_mb: int = 500,
        max_file_size_mb: int = 10,
    ):
        self.enabled = enabled
        self.max_snapshots = max(1, int(max_snapshots))
        self.max_total_size_mb = max(0, int(max_total_size_mb))
        self.max_file_size_mb = max(0, int(max_file_size_mb))
        self._checkpointed_dirs: set[str] = set()

    # ------------------------------------------------------------------
    # Turn lifecycle
    # ------------------------------------------------------------------

    def new_turn(self) -> None:
        """Reset per-turn dedup.  Call at the start of each agent iteration."""
        self._checkpointed_dirs.clear()

    def unsupported_backend_reason(self, task_id: str = "default") -> Optional[str]:
        """Explain why host checkpoints are off limits for a container-backed session.

        Classifies the task's backend at call time (nothing is remembered), so /rollback is
        refused before the first mutation and follows a backend change within the session."""
        from terminal_backends.workspace_paths import container_backend_for_task
        backend = container_backend_for_task(task_id)
        if backend is None:
            return None
        return (
            f"Checkpoints are not taken for terminal.backend={backend}: "
            "file paths belong to the container, not this host."
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def record_agent_write(self, file_path: str) -> None:
        """Record the content hash of a file Hermes just successfully wrote.

        Feeds the agent-write ledger used by :meth:`restore` in safe mode:
        at restore time, a file whose current content no longer matches the
        recorded hash was hand-edited by the user after Hermes last touched
        it, and is skipped instead of clobbered.

        Never raises — the ledger is best-effort bookkeeping.
        """
        if not self.enabled:
            return
        try:
            from agent.checkpoints.pruning import store_lock

            path = _normalize_path(file_path)
            digest = _hash_file(path)
            if digest is None:
                return
            with store_lock(_resolve_checkpoint_base()):
                store = _store_path()
                dir_hash = self._ledger_key(str(path))
                ledger = _load_ledger(store, dir_hash)
                ledger[str(path)] = {"sha256": digest, "ts": time.time()}
                _save_ledger(store, dir_hash, ledger)
        except Exception as exc:
            logger.debug("record_agent_write failed for %s: %s", file_path, exc)

    def _safe_restore_plan(self, working_dir: str, commit_hash: str) -> dict:
        """Classify files changed since ``commit_hash`` for a safe restore.

        Returns ``{"success", "restore": [rel...], "skipped": [rel...],
        "error"?}`` where ``restore`` lists files whose current content
        still matches what Hermes last wrote (per the agent-write ledger)
        and ``skipped`` lists files the user hand-edited after Hermes'
        last write or that Hermes never wrote at all.
        """
        hash_err = _validate_commit_hash(commit_hash)
        if hash_err:
            return {"success": False, "error": hash_err}

        abs_dir = str(_normalize_path(working_dir))
        store = _store_path()
        if not (store / "HEAD").exists():
            return {"success": False, "error": "No checkpoints exist for this directory"}

        dir_hash = _project_hash(abs_dir)
        index_file = _index_path(store, dir_hash)

        # Stage the current tree so the name-only diff sees new files too.
        _run_git(_stage_all_args(store.parent, abs_dir), store, abs_dir,
                 timeout=_GIT_TIMEOUT * 2, index_file=index_file)
        ok, names_out, err = _run_git(
            ["diff", "--name-only", "-z", commit_hash, "--cached",
             *_exclude_store_args(store.parent, abs_dir)],
            store, abs_dir, index_file=index_file,
        )
        # Reset the index back to the project ref so it doesn't drift.
        _run_git(["read-tree", _ref_name(dir_hash)], store, abs_dir,
                 index_file=index_file, allowed_returncodes={128})
        if not ok:
            return {"success": False, "error": f"Could not compute changed files: {err}"}

        # Read the same marker-walked project key as record_agent_write.
        ledger = _load_ledger(store, self._ledger_key(abs_dir))
        if not ledger:
            # No agent-write ledger yet (pre-existing store, or Hermes has
            # not written any files here since the ledger was introduced).
            # Signal callers to fall back to a full restore rather than
            # skipping every file.
            return {"success": True, "restore": [], "skipped": [],
                    "ledger_empty": True}
        restore: list[str] = []
        skipped: list[str] = []
        changed = [rel for rel in names_out.split("\x00") if rel]
        ignored = config_ignored(abs_dir, changed)
        for rel in changed:
            if rel in ignored:  # left alone, but not reported as a hand-edit that --all would restore
                continue
            abs_path = Path(abs_dir) / rel
            entry = ledger.get(str(abs_path))
            recorded = entry.get("sha256") if isinstance(entry, dict) else None
            if recorded is None:
                # Hermes never wrote this file (or the ledger predates it) —
                # do not touch it in safe mode.
                skipped.append(rel)
                continue
            current = _hash_file(abs_path)
            if current is None:
                # File deleted since Hermes wrote it: restoring it back is
                # safe — its last content was Hermes-authored.
                restore.append(rel)
            elif current == recorded:
                restore.append(rel)
            else:
                skipped.append(rel)
        return {"success": True, "restore": restore, "skipped": skipped}

    def ensure_checkpoint(self, working_dir: str, reason: str = "auto") -> bool:
        """Take a checkpoint if enabled and not already done this turn.

        Returns True if a checkpoint was taken, False otherwise.
        Never raises — all errors are silently logged. Never in a hosted scope: the working
        directory is the agent's sandbox's, not this host's.
        """
        from tools.context import host_feature_enabled
        if not self.enabled or not host_feature_enabled("checkpoints"):
            return False

        abs_dir = str(_normalize_path(working_dir))

        # Skip root, home, and other overly broad directories
        if _too_broad(abs_dir):
            logger.debug("Checkpoint skipped: directory too broad (%s)", abs_dir)
            return False

        if abs_dir in self._checkpointed_dirs:
            return False

        self._checkpointed_dirs.add(abs_dir)

        try:
            from agent.checkpoints.pruning import store_lock

            # Counted before the lock, which never waits: a slow walk under it cost every
            # other session its snapshot.
            oversized = _dir_file_count(abs_dir) > _MAX_FILES
            with store_lock(_resolve_checkpoint_base()):
                return self._take(abs_dir, reason, oversized=oversized)
        except Exception as e:
            logger.debug("Checkpoint failed (non-fatal): %s", e)
            return False

    def list_checkpoints(self, working_dir: str) -> list[dict]:
        """List available checkpoints for a directory (most recent first)."""
        abs_dir = self.checkpoint_dir_for(working_dir)
        store = _store_path()

        if not (store / "HEAD").exists():
            return []

        ref = _ref_name(_project_hash(abs_dir))
        ok, stdout, _ = _run_git(
            ["log", ref, "--format=%H|%h|%aI|%s", "-n", str(self.max_snapshots)],
            store, abs_dir,
            allowed_returncodes={128, 129},
        )

        if not ok or not stdout:
            return []

        results: list[dict] = []
        for line in stdout.splitlines():
            parts = line.split("|", 3)
            if len(parts) == 4:
                entry = {
                    "hash": parts[0],
                    "short_hash": parts[1],
                    "timestamp": parts[2],
                    "reason": parts[3],
                    "files_changed": 0,
                    "insertions": 0,
                    "deletions": 0,
                }
                stat_ok, stat_out, _ = _run_git(
                    ["diff", "--shortstat", f"{parts[0]}~1", parts[0]],
                    store, abs_dir,
                    allowed_returncodes={128, 129},
                )
                if stat_ok and stat_out:
                    self._parse_shortstat(stat_out, entry)
                results.append(entry)
        return results

    def list_all_checkpoints(self) -> list[dict]:
        """List checkpoints across every registered project (most recent first).

        Surgical reapply of PR #10633 by @nightq (#10505) onto the v2
        single-store layout: iterate ``projects/<hash>.json`` metadata via
        ``_list_projects`` instead of the pre-v2 per-shadow-dir scan. Each
        entry carries the extra ``workdir`` key so callers can label which
        project a checkpoint belongs to.
        """
        store = _store_path()
        if not (store / "HEAD").exists():
            return []
        results: list[dict] = []
        for meta in _list_projects(store):
            workdir = meta.get("workdir") or ""
            if not workdir:
                continue
            for entry in self.list_checkpoints(workdir):
                entry["workdir"] = workdir
                results.append(entry)
        results.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
        return results

    @staticmethod
    def _parse_shortstat(stat_line: str, entry: dict) -> None:
        """Parse git --shortstat output into entry dict."""
        m = re.search(r'(\d+) file', stat_line)
        if m:
            entry["files_changed"] = int(m.group(1))
        m = re.search(r'(\d+) insertion', stat_line)
        if m:
            entry["insertions"] = int(m.group(1))
        m = re.search(r'(\d+) deletion', stat_line)
        if m:
            entry["deletions"] = int(m.group(1))

    def diff(self, working_dir: str, commit_hash: str) -> dict:
        """Show diff between a checkpoint and the current working tree."""
        from agent.checkpoints.pruning import PruneError, store_lock

        try:
            with store_lock(_resolve_checkpoint_base()):
                return self._diff(working_dir, commit_hash)
        except (PruneError, OSError) as exc:
            return {"success": False, "error": str(exc)}

    def _diff(self, working_dir: str, commit_hash: str) -> dict:
        hash_err = _validate_commit_hash(commit_hash)
        if hash_err:
            return {"success": False, "error": hash_err}

        abs_dir = self.checkpoint_dir_for(working_dir)
        store = _store_path()

        if not (store / "HEAD").exists():
            return {"success": False, "error": "No checkpoints exist for this directory"}

        ok, _, _err = _run_git(
            ["cat-file", "-t", commit_hash], store, abs_dir,
        )
        if not ok:
            return {"success": False, "error": f"Checkpoint '{commit_hash}' not found"}

        dir_hash = _project_hash(abs_dir)
        index_file = _index_path(store, dir_hash)

        # Stage current state into the per-project index to compare.
        _run_git(_stage_all_args(store.parent, abs_dir), store, abs_dir,
                 timeout=_GIT_TIMEOUT * 2, index_file=index_file)

        # A checkpoint taken before the store was excluded may still contain it; never
        # report the store as a change against such a checkpoint.
        store_excludes = _exclude_store_args(store.parent, abs_dir)
        ok_stat, stat_out, _ = _run_git(
            ["diff", "--stat", commit_hash, "--cached", *store_excludes],
            store, abs_dir, index_file=index_file,
        )
        ok_diff, diff_out, _ = _run_git(
            ["diff", commit_hash, "--cached", "--no-color", *store_excludes],
            store, abs_dir, index_file=index_file,
        )

        # Reset staged tree back to the project's last checkpoint so the
        # index doesn't drift out of sync with the ref.
        ref = _ref_name(dir_hash)
        _run_git(["read-tree", ref], store, abs_dir,
                 index_file=index_file,
                 allowed_returncodes={128})

        if not ok_stat and not ok_diff:
            return {"success": False, "error": "Could not generate diff"}

        return {
            "success": True,
            "stat": stat_out if ok_stat else "",
            "diff": diff_out if ok_diff else "",
        }

    def session_diff(self, working_dir: str) -> dict:
        """Show the cumulative diff of everything changed in this directory.

        This powers ``/diff session``.  It answers "what has Hermes changed
        here?" by diffing the *earliest retained checkpoint* — the snapshot
        taken before the first recorded edit — against the current working
        tree.  Because checkpoints are captured just before each file-mutating
        tool call, that baseline is the pre-edit state, so the diff covers the
        first edit and everything after it.

        Note: checkpoints are a persistent per-project ref, so the earliest
        *retained* checkpoint may predate the current session (or, after
        pruning, postdate its true start).  It is an approximation of "what
        Hermes changed", not an exact per-session ledger.

        Returns the same shape as :meth:`diff` (``{"success", "stat",
        "diff"}``).  When no checkpoints exist yet — nothing has been edited —
        the call still *succeeds* with empty output and ``"empty": True`` so
        callers can show a friendly "no changes" message rather than an error.
        """
        checkpoints = self.list_checkpoints(working_dir)
        if not checkpoints:
            return {"success": True, "stat": "", "diff": "", "empty": True}

        baseline = checkpoints[-1].get("hash") or ""
        result = self.diff(working_dir, baseline)
        if result.get("success"):
            result.setdefault("baseline", baseline)
            if not result.get("stat") and not result.get("diff"):
                result["empty"] = True
        return result

    def restore(
        self,
        working_dir: str,
        commit_hash: str,
        file_path: str | None = None,
        safe: bool = False,
    ) -> dict:
        """Restore files to a checkpoint state.

        ``file_path`` is relative to the chat's cwd; a name as ``/rollback diff`` prints it wins.

        With ``safe=True`` (full-directory restores only), files the user
        hand-edited after Hermes' last write — per the agent-write ledger —
        are left untouched, and only Hermes-authored changes are reverted.
        The result gains ``skipped_user_edits`` listing the preserved paths,
        ``skipped_oversize`` listing paths kept because the size cap excluded
        them from every checkpoint, and — only when a delete failed —
        ``failed_deletes`` listing paths that could not be removed.
        """
        from agent.checkpoints.pruning import PruneError, store_lock
        from tools.context import host_feature_refusal
        if refusal := host_feature_refusal("checkpoints", "Checkpoint restore"):
            return {"success": False, "error": refusal}

        try:
            with store_lock(_resolve_checkpoint_base()):
                return self._restore(working_dir, commit_hash, file_path, safe)
        except (PruneError, OSError) as exc:
            return {"success": False, "error": str(exc)}

    def _restore(self, working_dir: str, commit_hash: str, file_path: str | None, safe: bool) -> dict:
        hash_err = _validate_commit_hash(commit_hash)
        if hash_err:
            return {"success": False, "error": hash_err}

        # ``file_path`` is validated against the chat's cwd, then resolved onto the checkpoint's names.
        cwd_dir = str(_normalize_path(working_dir))
        abs_dir = self.checkpoint_dir_for(working_dir)

        store = _store_path()

        if not (store / "HEAD").exists():
            return {"success": False, "error": "No checkpoints exist for this directory"}

        ok, _, err = _run_git(
            ["cat-file", "-t", commit_hash], store, abs_dir,
        )
        if not ok:
            return {"success": False, "error": f"Checkpoint '{commit_hash}' not found",
                    "debug": err or None}

        ok, tree_out, err = _run_git(
            ["ls-tree", "-r", "-z", commit_hash], store, abs_dir,
        )
        if not ok:
            return {"success": False, "error": f"Could not inspect checkpoint: {err}"}
        git_spec = file_path
        if file_path:
            selected, git_spec = _selection_from_cwd(file_path, cwd_dir, abs_dir, tree_out)
            path_err = _validate_file_path(file_path, cwd_dir) or _validate_file_path(selected, abs_dir)
            if path_err:
                return {"success": False, "error": path_err}
            file_path = selected
        nested_repos = _gitlink_paths(tree_out)
        selected_paths: Optional[list[str]] = None
        if nested_repos:
            blocked_repos = nested_repos
            if file_path:
                # Select by the path as recorded in the checkpoint, not by
                # where it points now: a captured file later replaced by a
                # symlink into a nested repo is still recoverable. Resolved
                # confinement is enforced separately by _validate_file_path.
                root_path = Path(abs_dir)
                requested_path = Path(os.path.normpath(root_path / file_path))
                try:
                    requested_rel = requested_path.relative_to(root_path)
                except ValueError:
                    requested_rel = Path(file_path)
                requested_parts = tuple(requested_rel.parts)

                def _scope_intersects_nested_repo(repo_path: str) -> bool:
                    repo_parts = tuple(PurePosixPath(repo_path).parts)
                    return (
                        requested_parts[:len(repo_parts)] == repo_parts
                        or repo_parts[:len(requested_parts)] == requested_parts
                    )

                blocked_repos = [
                    repo for repo in nested_repos
                    if _scope_intersects_nested_repo(repo)
                ]

                # Literal paths below a gitlink have no tree entry to match.
                # Keep the explicit refusal above, but let Git resolve all
                # other selections exactly as checkout does (glob, icase,
                # top, exclude, literal, etc.). ls-tree lacks that pathspec
                # support. A disposable index avoids touching the project's
                # index, refs or files before we know rollback is possible.
                if not blocked_repos:
                    with tempfile.TemporaryDirectory(prefix="restore-inspect-", dir=store) as scratch:
                        inspect_index = Path(scratch) / "index"
                        ok, _, err = _run_git(
                            ["read-tree", commit_hash], store, abs_dir,
                            index_file=inspect_index,
                        )
                        if ok:
                            ok, selected, err = _run_git(
                                ["ls-files", "--stage", "--error-unmatch", "-z", "--", git_spec or file_path],
                                store, abs_dir, index_file=inspect_index,
                            )
                        if not ok:
                            return {"success": False, "error": f"Could not inspect restore selection: {err}"}
                    blocked_repos = [
                        record.split("\t", 1)[1]
                        for record in selected.split("\x00")
                        if record.startswith("160000 ") and "\t" in record
                    ]
                    store_paths = _store_pathspecs(store.parent, abs_dir)
                    selected_paths = [
                        path for record in selected.split("\x00") if "\t" in record
                        for path in [record.split("\t", 1)[1]]
                        if not any(path == sp or path.startswith(sp + "/") for sp in store_paths)
                    ]
                    if not selected_paths:
                        # An exclusion-only spec can match nothing. Checkout
                        # with no paths would switch the store's HEAD instead
                        # of restoring files, so refuse before the snapshot.
                        return {
                            "success": False,
                            "error": f"Restore selection matched no files in checkpoint: {file_path}",
                        }

            if blocked_repos:
                paths = ", ".join(blocked_repos)
                return {
                    "success": False,
                    "error": (
                        "Checkpoint contains nested git repositories that were not captured "
                        f"({paths}); rollback was not performed"
                    ),
                    "nested_repositories": blocked_repos,
                }

        skipped_user_edits: list[str] = []
        kept_oversize: list[str] = []
        failed_deletes: list[str] = []
        restore_paths: Optional[list[str]] = None
        if safe and not file_path:
            plan = self._safe_restore_plan(abs_dir, commit_hash)
            if not plan.get("success"):
                return {"success": False, "error": plan.get("error", "Safe-restore plan failed")}
            if plan.get("ledger_empty"):
                restore_paths = None
                _, git_spec = _selection_from_cwd(".", cwd_dir, abs_dir, tree_out)
            else:
                restore_paths = plan["restore"]
                skipped_user_edits = plan["skipped"]
                if not restore_paths:
                    return {
                        "success": True,
                        "restored_to": commit_hash[:8],
                        "reason": "nothing to restore (all changed files were user-edited)",
                        "directory": abs_dir,
                        "restored_files": [],
                        "skipped_user_edits": skipped_user_edits,
                        "skipped_oversize": [],
                    }

        # Take a pre-rollback snapshot so you can undo the undo.  Counted afresh: on a filesystem
        # whose directory timestamps do not move, a remembered refusal would lose the user's edits.
        self._take(abs_dir, f"pre-rollback snapshot (restoring to {commit_hash[:8]})",
                   oversized=_dir_file_count(abs_dir, fresh=True) > _MAX_FILES, prune=False)

        dir_hash = _project_hash(abs_dir)
        index_file = _index_path(store, dir_hash)

        if restore_paths is not None:
            # Split into files present in the checkpoint (checkout) and
            # Hermes-created files absent from it (delete to restore state).
            checkout_targets: list[str] = []
            delete_targets: list[str] = []
            for rel in restore_paths:
                ok_in_commit, _, _ = _run_git(
                    ["cat-file", "-e", f"{commit_hash}:{rel}"],
                    store, abs_dir, allowed_returncodes={1, 128},
                )
                if ok_in_commit:
                    checkout_targets.append(rel)
                elif self._exceeds_size_cap(Path(abs_dir) / rel):
                    # Absent from the checkpoint because ``max_file_size_mb``
                    # kept it out (_drop_oversize_from_index), not because
                    # Hermes created it. Deleting it would not restore a prior
                    # state — no checkpoint holds one — it would destroy the
                    # only copy. The ledger records a content hash, not whether
                    # a write created or modified the file, so an oversize path
                    # cannot be proven agent-created; leaving it costs a stale
                    # file, deleting it costs the file.
                    kept_oversize.append(rel)
                else:
                    delete_targets.append(rel)
            for rel in delete_targets:
                try:
                    target = Path(abs_dir) / rel
                    if target.is_file() or target.is_symlink():
                        target.unlink()
                except OSError as exc:
                    logger.warning(
                        "Safe restore: could not remove %s: %s", rel, exc,
                    )
                    failed_deletes.append(rel)
            if not checkout_targets:
                ok, _stdout, err = True, "", ""
            else:
                ok, _stdout, err = _run_git(
                    ["checkout", commit_hash, "--", *checkout_targets],
                    store, abs_dir, timeout=_GIT_TIMEOUT * 2,
                    index_file=index_file,
                    # Exact names from the plan: read as globs, `a[12].txt` would also
                    # check out `a1.txt`, the user edit the plan just chose to keep.
                    extra_env={"GIT_LITERAL_PATHSPECS": "1"},
                )
        elif selected_paths is not None:
            # Check out exactly the entries inspected above. Re-evaluating
            # file_path here could select something else: _take() has just
            # restaged the project index, and attribute pathspecs read
            # .gitattributes from it. A NUL-separated literal pathspec file
            # keeps long selections off the command line.
            with tempfile.TemporaryDirectory(prefix="restore-select-", dir=store) as scratch:
                spec_file = Path(scratch) / "pathspec"
                spec_file.write_bytes(b"".join(os.fsencode(p) + b"\0" for p in selected_paths))
                ok, _stdout, err = _run_git(
                    ["checkout", commit_hash, f"--pathspec-from-file={spec_file}",
                     "--pathspec-file-nul"],
                    store, abs_dir, timeout=_GIT_TIMEOUT * 2,
                    index_file=index_file,
                    extra_env={"GIT_LITERAL_PATHSPECS": "1"},
                )
        else:
            ok, err = checkout_tree(commit_hash, file_path, git_spec or ".", tree_out, store, abs_dir, index_file)

        if not ok:
            return {"success": False, "error": f"Restore failed: {err}",
                    "debug": err or None}

        ok2, reason_out, _ = _run_git(
            ["log", "--format=%s", "-1", commit_hash], store, abs_dir,
        )
        reason = reason_out if ok2 else "unknown"

        result = {
            "success": True,
            "restored_to": commit_hash[:8],
            "reason": reason,
            "directory": abs_dir,
        }
        if file_path:
            result["file"] = file_path
        if restore_paths is not None:
            # Only what was actually acted on. A kept oversize path was not
            # restored (and a failed unlink left the file in place), and
            # reporting either as restored is how the data loss above stayed
            # silent: the user was told "Restored" for a file that had just
            # been unlinked.
            not_restored = set(kept_oversize) | set(failed_deletes)
            result["restored_files"] = [
                rel for rel in restore_paths if rel not in not_restored
            ]
            result["skipped_user_edits"] = skipped_user_edits
            result["skipped_oversize"] = kept_oversize
            if failed_deletes:
                result["failed_deletes"] = failed_deletes
        # The selected tree was needed until checkout completed. Only now may
        # the safety snapshot's count/size budget make that tree unreachable.
        self._prune(store, abs_dir, _ref_name(dir_hash))
        return result

    def _ledger_key(self, path: str) -> str:
        """Agent-write ledger key: hash of the marker-walked project dir, for writer and reader alike."""
        return _project_hash(self.get_working_dir_for_path(path))

    def get_working_dir_for_path(self, file_path: str) -> str:
        """Resolve a file path to its working directory for checkpointing."""
        path = _normalize_path(file_path)
        return self.checkpoint_dir_for(str(path if path.is_dir() else path.parent))

    def checkpoint_dir_for(self, directory: str) -> str:
        """The project directory a chat's ``cwd`` is checkpointed under: the same nearest-marker
        resolution creation files a snapshot under (``get_working_dir_for_path``)."""
        candidate = _normalize_path(directory)

        # An explicitly checkpointed root owns its ledger even when an
        # ancestor carries a project marker; otherwise the nearest marker wins.
        roots = [Path(meta["workdir"]) for meta in _list_projects(_store_path()) if meta.get("workdir")]
        owners = [root for root in roots if candidate.is_relative_to(root)]
        if owners:
            return str(max(owners, key=lambda root: len(root.parts)))
        markers = {".git", "pyproject.toml", "package.json", "Cargo.toml",
                    "go.mod", "Makefile", "pom.xml", ".hg", "Gemfile"}
        home = Path.home().resolve()
        broad = {home, *home.parents}
        check = candidate
        while check != check.parent and check not in broad:
            if any((check / m).exists() for m in markers):
                return str(check)
            check = check.parent

        return str(candidate)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _take(self, working_dir: str, reason: str, *, oversized: bool, prune: bool = True) -> bool:
        """Take a snapshot.  Returns True on success."""
        store = _store_path()

        err = _init_store(store, working_dir)
        if err:
            logger.debug("Checkpoint store init failed: %s", err)
            return False

        dir_hash = _project_hash(working_dir)
        index_file = _index_path(store, dir_hash)
        ref = _ref_name(dir_hash)

        # Quick size guard — don't try to snapshot enormous directories, nor register them as
        # projects: a registered root claims every write below it, so none would get a snapshot.
        if oversized:
            logger.debug("Checkpoint skipped: >%d files in %s", _MAX_FILES, working_dir)
            _touch_or_forget_project(store, working_dir)
            return False
        _touch_project(store, working_dir)

        # One read of the ref under store_lock: nothing else can move it before update-ref.
        ok_ref, ref_commit, ref_tree = _ref_tip_and_tree(store, working_dir, ref)
        if not ok_ref:
            logger.debug("Checkpoint ref lookup failed for %s", working_dir)
            return False
        seeded = self._seed_index(store, working_dir, index_file, ref_commit)
        exclude_digest = _hash_file(store / "info" / "exclude")

        # Drop entries the old tree carries but this build excludes BEFORE staging: ``add -A``
        # re-reads every tracked path, and a locked browser-profile file would fail it each time.
        _unstage_store(store, working_dir, index_file)
        clean = _drop_excluded(store, working_dir, index_file, dir_hash,
                               ref_tree if seeded else None, exclude_digest)
        if clean is None:
            logger.debug("Checkpoint could not drop newly excluded paths from the index")
            return False
        ok, err, oversize = self._stage_with_oversize_preflight(store, working_dir, index_file)
        if not ok:
            logger.debug("Checkpoint git-add failed: %s", err)
            return False
        # A preflight-flagged file may have shrunk since: re-stat so only paths still over the
        # cap lose their entry, exactly as safe restore will judge them.
        if not self._drop_oversize_from_index(
                store, working_dir, index_file, self._still_oversize(working_dir, oversize)):
            logger.debug("Checkpoint oversize index cleanup failed")
            return False

        changes = self._staged_changes(store, working_dir, index_file, ref_commit)
        if changes is None:
            logger.debug("Checkpoint could not list staged changes in %s", working_dir)
            return False
        if not changes:
            logger.debug("Checkpoint skipped: no changes in %s", working_dir)
            return False
        has_ref = ref_commit is not None
        clean = clean and has_ref and _keeps_paths_clean(changes)

        # Write tree from per-project index.
        ok_tree, tree_sha, err = _run_git(
            ["write-tree"], store, working_dir,
            index_file=index_file,
        )
        if not ok_tree or not tree_sha:
            logger.debug("Checkpoint write-tree failed: %s", err)
            return False

        # A nested repository is stored as a gitlink, not its files: say so in
        # the checkpoint itself rather than only when a rollback is refused.
        ok_ls, tree_out, _ = _run_git(["ls-tree", "-r", "-z", tree_sha], store, working_dir)
        nested_repos = _gitlink_paths(tree_out) if ok_ls else []
        if nested_repos:
            logger.info("Checkpoint of %s does not capture nested git repositories: %s",
                        working_dir, ", ".join(nested_repos))
            # Listings read the subject (%s), which ends at the first blank
            # line, so keep a multiline reason (a terminal command) on one
            # line or the note falls outside every listing.
            reason = " ".join(
                line.strip() for line in reason.splitlines() if line.strip()
            ) + _uncaptured_note(nested_repos)

        # Build commit (parent = current ref tip, if any). The body's exact take time lets a whole-tree
        # /rollback tell a turn after the snapshot from one before it in the same git second.
        message = f"{reason}\n\n{TAKEN_AT_TRAILER}: {time.time():.6f}"
        commit_args = ["commit-tree", tree_sha, "-m", message, "--no-gpg-sign"]
        if has_ref:
            commit_args = ["commit-tree", tree_sha, "-p", ref_commit, "-m", message, "--no-gpg-sign"]
        ok_commit, new_sha, err = _run_git(
            commit_args, store, working_dir,
            index_file=index_file,
        )
        if not ok_commit or not new_sha:
            logger.debug("Checkpoint commit-tree failed: %s", err)
            return False

        # A zero old ID of the store's width (SHA-1 or SHA-256) makes the first write create-only.
        update_args = ["update-ref", ref, new_sha, ref_commit if has_ref else "0" * len(new_sha)]
        ok_update, _, err = _run_git(
            update_args, store, working_dir,
        )
        if not ok_update:
            logger.debug("Checkpoint update-ref failed: %s", err)
            return False

        logger.debug("Checkpoint taken in %s: %s (%s)", working_dir, reason, new_sha[:8])
        if clean and exclude_digest:
            _record_clean_exclude(store, dir_hash, tree_sha, exclude_digest)

        # Count and size budgets share one failure boundary.
        if prune:
            self._prune(store, working_dir, ref)

        return True

    def _staged_changes(
        self, store: Path, working_dir: str, index_file: Path, ref_commit: Optional[str],
    ) -> Optional[str]:
        """What the staged index would commit, after dropping files that grew past the cap during add.

        With a ref: ``diff-index --name-status -z`` against it (not HEAD — HEAD names a branch a
        bare store lacks, so every path would read as new). Without one: ``ls-files --cached -z``.
        Only those changed paths are stat'd on disk — the size safe restore will judge them by —
        so a normal warm take spawns nothing extra. Returns ``""`` when nothing is left to
        commit and None when a listing failed: an unchecked tree must not be committed.
        """
        if ref_commit is None:
            args = ["ls-files", "--cached", "-z"]
        else:
            args = ["diff-index", "--cached", "--no-renames", "--name-status", "-z", ref_commit]
        ok, listing, _ = _run_git(args, store, working_dir, index_file=index_file)
        if not ok:
            return None
        if ref_commit is None:
            paths = [p for p in listing.split("\x00") if p]
        else:
            fields = listing.split("\x00")
            paths = [p for status, p in zip(fields[0::2], fields[1::2]) if status != "D"]
        late = self._still_oversize(working_dir, paths)
        if not late:
            return listing
        if not self._drop_oversize_from_index(store, working_dir, index_file, late):
            return None
        if ref_commit is None:
            dropped = set(late)
            return "\x00".join(p for p in paths if p not in dropped)
        ok, listing, _ = _run_git(args, store, working_dir, index_file=index_file)
        return listing if ok else None

    def _still_oversize(self, working_dir: str, paths: list[str]) -> list[str]:
        """The subset of ``paths`` over ``max_file_size_mb`` on disk right now."""
        cap = self.max_file_size_mb * 1024 * 1024
        if cap <= 0 or not paths:
            return []
        root = str(_normalize_path(working_dir))
        return [rel for rel in paths if _size_exceeds(os.path.join(root, rel), cap)]

    @staticmethod
    def _seed_index(store: Path, working_dir: str, index_file: Path, ref_commit: Optional[str]) -> bool:
        """Seed the per-project index from the last checkpoint so the diff/commit machinery
        sees only changes since then; on first call start from an empty index so ``git add -A``
        produces a clean tree. Returns whether the index now holds exactly ``ref_commit``'s tree."""
        if not index_file.exists():
            index_file.parent.mkdir(parents=True, exist_ok=True)
            return False
        if ref_commit is None:
            _unlink_quiet(index_file)
            return False
        # Reset index to current ref tip to avoid accumulating stale paths.
        ok, _, _ = _run_git(
            ["read-tree", ref_commit],
            store, working_dir,
            index_file=index_file,
            allowed_returncodes={128},
        )
        return ok

    def _exceeds_size_cap(self, path: Path) -> bool:
        """Whether *path* is larger than ``max_file_size_mb``.

        The same test :meth:`_drop_oversize_from_index` applies when building a
        checkpoint, so "excluded from the checkpoint" and "refused deletion at
        restore" agree on one definition. A cap of 0 disables it, and an
        unstattable path is not claimed to be oversize.
        """
        cap = self.max_file_size_mb * 1024 * 1024
        return cap > 0 and _size_exceeds(str(path), cap)

    def _stage_with_oversize_preflight(
        self, store: Path, working_dir: str, index_file: Path, *, _retry: bool = True,
    ) -> tuple[bool, str, list[str]]:
        """Stage the worktree without opening files already over the size cap.

        Also returns the tracked paths left out for size: ``add -A`` keeps their old
        entries, which the caller drops once a re-stat shows they are still over the cap.
        """
        add_args = _stage_all_args(store.parent, working_dir)
        oversize_pathspec: Optional[Path] = None
        tracked_oversize: list[str] = []
        if self.max_file_size_mb > 0:
            listed = self._oversize_paths_for_staging(store, working_dir, index_file)
            if listed is None:
                return False, "oversize preflight failed", []
            oversize, tracked_oversize = listed
            if oversize:
                # git refuses command-line pathspecs beside --pathspec-from-file, so the
                # store self-exclusion rides in the same file.
                oversize_pathspec = self._write_oversize_pathspec(
                    oversize + _store_pathspecs(store.parent, working_dir))
                add_args = ["add", "-A", f"--pathspec-from-file={oversize_pathspec}",
                            "--pathspec-file-nul"]
        try:
            # LC_ALL=C keeps the vanished-path wording matched below in English.
            ok, _, err = _run_git(
                add_args, store, working_dir, extra_env={"LC_ALL": "C"},
                timeout=_GIT_TIMEOUT * 2, index_file=index_file)
        finally:
            # Removed per attempt so a retry never reuses a stale pathspec file.
            if oversize_pathspec is not None:
                _unlink_quiet(oversize_pathspec)
        # A path deleted under the scan is gone for good, so stage once more.
        if not ok and _retry and ("No such file" in err or "Not a directory" in err):
            return self._stage_with_oversize_preflight(
                store, working_dir, index_file, _retry=False)
        return ok, err, tracked_oversize

    def _oversize_paths_for_staging(
        self, store: Path, working_dir: str, index_file: Path,
    ) -> Optional[tuple[list[str], list[str]]]:
        """Return (all, tracked) paths over the size cap that Git must not open for staging."""
        ok, stdout, _ = _run_git(
            ["ls-files", "-t", "--cached", "--others", "--exclude-standard", "-z"],
            store, working_dir, index_file=index_file,
        )
        if not ok:
            return None
        root = str(_normalize_path(working_dir))
        cap = self.max_file_size_mb * 1024 * 1024
        oversize: list[str] = []
        tracked: list[str] = []
        # Each record is "<tag> <path>"; "?" tags an untracked path.
        for record in stdout.split("\x00"):
            rel = record[2:]
            if rel and _size_exceeds(os.path.join(root, rel), cap):
                oversize.append(rel)
                if record[0] != "?":
                    tracked.append(rel)
        return oversize, tracked

    @staticmethod
    def _write_oversize_pathspec(paths: list[str]) -> Path:
        """Write NUL-delimited literal excludes suitable for ``git add``."""
        fd, raw_path = tempfile.mkstemp(prefix="hermes-checkpoint-", suffix=".pathspec")
        path = Path(raw_path)
        try:
            with os.fdopen(fd, "wb") as handle:
                for rel in paths:
                    handle.write(os.fsencode(f":(exclude,top,literal){rel}"))
                    handle.write(b"\0")
        except Exception:
            _unlink_quiet(path)
            raise
        return path

    def _drop_oversize_from_index(
        self, store: Path, working_dir: str, index_file: Path, oversize: list[str],
    ) -> bool:
        """Remove ``oversize`` (paths found over ``max_file_size_mb`` on disk) from the index.

        Lets the agent keep snapshotting source code while refusing to
        swallow generated assets (datasets, model weights, logs, videos). Every caller
        applies the on-disk predicate safe restore consults: a threshold that
        drifted between the two would make a file both absent from the checkpoint and
        not recognised as capped at restore, which is precisely the deletion it prevents.
        """
        if not oversize:
            return True
        logger.debug(
            "Checkpoint: dropping %d oversize file(s) (>%d MB) from index",
            len(oversize), self.max_file_size_mb,
        )
        BATCH = 200
        for i in range(0, len(oversize), BATCH):
            ok, _, _ = _run_git(
                ["update-index", "--force-remove", "--", *oversize[i:i + BATCH]],
                store, working_dir, index_file=index_file,
            )
            if not ok:
                return False
        return True

    def _prune(self, store: Path, working_dir: str, ref: str) -> None:
        """Checkpoint-take path: snapshot-count budget plus one size round, gc deferred to the
        periodic prune — a repack here held the tool call for the whole gc on a large store.
        No further size round runs until that prune has reclaimed the last one."""
        from agent.checkpoints.pruning import Pruner, PruneError

        pruner = Pruner(_run_git, store, working_dir, _GIT_TIMEOUT, _dir_size_bytes, _REFS_PREFIX)
        try:
            pruner.trim(ref, self.max_snapshots)
            if pruner.drop_one_round(self.max_total_size_mb * 1024 * 1024):
                logger.warning("Checkpoint store exceeded checkpoints.max_total_size_mb (%d MB): dropped "
                               "the oldest snapshot of every project; the next prune reclaims the space",
                               self.max_total_size_mb)
        except (PruneError, OSError) as exc:
            logger.warning("Checkpoint pruning stopped: %s", exc)


def format_checkpoint_list(checkpoints: list[dict], directory: str) -> str:
    """Format checkpoint list for display to user."""
    if not checkpoints:
        return f"No checkpoints found for {directory}"

    lines = [f"📸 Checkpoints for {directory}:\n"]
    for i, cp in enumerate(checkpoints, 1):
        ts = cp["timestamp"]
        if "T" in ts:
            ts = ts.split("T")[1].split("+")[0].split("-")[0][:5]
            date = cp["timestamp"].split("T")[0]
            ts = f"{date} {ts}"

        files = cp.get("files_changed", 0)
        ins = cp.get("insertions", 0)
        dele = cp.get("deletions", 0)
        if files:
            stat = f"  ({files} file{'s' if files != 1 else ''}, +{ins}/-{dele})"
        else:
            stat = ""

        # Label per-project entries when showing the cross-project view
        # (workdir key only present on list_all_checkpoints results).
        workdir = cp.get("workdir", "")
        if workdir and directory == "all directories":
            workdir_short = Path(workdir).name or workdir
            lines.append(
                f"  {i}. {cp['short_hash']}  {ts}  [{workdir_short}]  {cp['reason']}{stat}"
            )
        else:
            lines.append(f"  {i}. {cp['short_hash']}  {ts}  {cp['reason']}{stat}")

    lines.append("\n  /rollback <N>             restore to checkpoint N")
    lines.append("  /rollback diff <N>        preview changes since checkpoint N")
    lines.append("  /rollback <N> <file>      restore a single file from checkpoint N")
    return "\n".join(lines)
