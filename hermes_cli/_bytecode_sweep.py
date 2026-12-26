"""Stdlib-only checkout bytecode sweep and parallel precompilation.

Shared between ``hermes_cli/update_cmd_maint.py`` and the pre-``--prepared``
step in ``hermes_cli/update_completion.py``. Keeping this module strictly
stdlib-only lets ``update_completion.py`` invoke it with
``project_python -I -S -B`` right after ``pm.sync_venv``, warming source-adjacent
``__pycache__`` before ``--prepared`` starts without ever importing checkout
code against stale bytecode.

Two separate stamps live in the checkout root:
- ``.bytecode-fingerprint``: revision-only (``git:<ref>:<sha>``). Records that
  stale ``__pycache__`` for older revisions was cleared and dropped directories
  were pruned. Shared across Python ABIs so alternating interpreters on one
  checkout do not wipe each other's bytecode at launch.
- ``.bytecode-compiled``: ``<cache_tag>:<revision>``. Written only after
  precompilation succeeds for a clean tree, so a launch-time sweep or an
  interrupted compile never causes ``hermes update`` to skip precompilation.
"""

from __future__ import annotations

from contextlib import suppress
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Callable

BYTECODE_FINGERPRINT_FILE = ".bytecode-fingerprint"
BYTECODE_COMPILED_FILE = ".bytecode-compiled"
BYTECODE_COMPILE_SKIP_DIRS = frozenset({"tests", "evals", "venv", "node_modules"})
_CLEAR_SKIP_DIRS = frozenset({"venv", ".venv", "node_modules", ".git", ".worktrees"})
_OBJECT_ID_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")

_PARALLEL_COMPILE_SCRIPT = """\
import compileall, concurrent.futures, functools, os, sys
if __name__ == "__main__":
    paths = [p for p in os.fsdecode(sys.stdin.buffer.read()).split("\\0") if p]
    workers = min(os.cpu_count() or 1, max(1, len(paths) // 4))
    fn = functools.partial(compileall.compile_file, force=True, quiet=2)
    if workers <= 1:
        results = [fn(p) for p in paths]
    else:
        chunksize = max(1, len(paths) // (workers * 4))
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(fn, paths, chunksize=chunksize))
    raise SystemExit(0 if all(results) else 1)
"""


def _windows_hide_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0


def _is_object_id(value: str) -> bool:
    return bool(_OBJECT_ID_RE.fullmatch(value or ""))


def _read_packed_ref(common_dir: Path, ref: str) -> str | None:
    packed = common_dir / "packed-refs"
    try:
        lines = packed.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    except OSError:
        return None
    for line in lines:
        if not line or line.startswith("#") or line.startswith("^"):
            continue
        parts = line.split(" ", 1)
        if len(parts) == 2 and parts[1].strip() == ref:
            return parts[0].strip()
    return None


def read_git_revision_fingerprint(repo_root: Path) -> str | None:
    """Return a cheap revision-only checkout fingerprint without spawning git."""
    git_dir = repo_root / ".git"
    try:
        if git_dir.is_file():
            for line in git_dir.read_text(encoding="utf-8-sig", errors="replace").splitlines():
                key, _, value = line.partition(":")
                if key.strip() == "gitdir" and value.strip():
                    git_dir = (repo_root / value.strip()).resolve()
                    break
        common_dir = git_dir
        commondir_file = git_dir / "commondir"
        if commondir_file.exists():
            try:
                rel = commondir_file.read_text(encoding="utf-8-sig", errors="replace").strip()
                if rel:
                    common_dir = (git_dir / rel).resolve()
            except OSError:
                pass
        head = (git_dir / "HEAD").read_text(encoding="utf-8-sig", errors="replace").strip()
        if head.startswith("ref:"):
            ref = head.split(":", 1)[1].strip()
            for candidate in (git_dir, common_dir):
                ref_file = candidate / ref
                if ref_file.exists():
                    return f"git:{ref}:{ref_file.read_text(encoding='utf-8-sig', errors='replace').strip()}"
            packed_sha = _read_packed_ref(common_dir, ref)
            if packed_sha:
                return f"git:{ref}:{packed_sha}"
            return f"git:{ref}:unresolved"
        return f"git:HEAD:{head}"
    except OSError:
        return None


def read_stamp(root: Path, filename: str) -> str:
    try:
        return (root / filename).read_text(encoding="utf-8-sig").strip()
    except OSError:
        return ""


def write_stamp(root: Path, filename: str, value: str) -> None:
    if not value:
        return
    stamp_path = root / filename
    tmp_path = stamp_path.with_name(stamp_path.name + ".tmp")
    tmp_path.write_text(value, encoding="utf-8")
    tmp_path.replace(stamp_path)


def clear_compiled_stamp(root: Path) -> None:
    """Drop ``.bytecode-compiled`` before clearing ``__pycache__`` so it never outlives the cache."""
    with suppress(OSError):
        (root / BYTECODE_COMPILED_FILE).unlink()


def clear_bytecode_cache(root: Path) -> int:
    """Remove all ``__pycache__`` directories under *root*."""
    removed = 0
    for dirpath, dirnames, _ in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _CLEAR_SKIP_DIRS]
        if os.path.basename(dirpath) == "__pycache__":
            try:
                shutil.rmtree(dirpath)
                removed += 1
            except OSError:
                pass
            dirnames.clear()
    return removed


def prune_dropped_directories(
    root: Path,
    recorded_fingerprint: str,
    *,
    git_unusable: bool = False,
) -> int:
    """Remove directories left empty by files dropped since *recorded_fingerprint*."""
    since = recorded_fingerprint.rpartition(":")[2]
    if not _is_object_id(since) or git_unusable:
        return 0
    git = ["git", "-C", str(root)]
    try:
        known = subprocess.run(
            [*git, "cat-file", "-e", f"{since}^{{commit}}"],
            capture_output=True, stdin=subprocess.DEVNULL, timeout=60,
            creationflags=_windows_hide_flags(), check=False,
        )
        if known.returncode != 0:
            return 0
        listed = subprocess.run(
            [*git, "diff", "--name-only", "--no-renames", "--diff-filter=D", "-z", since, "HEAD"],
            capture_output=True, stdin=subprocess.DEVNULL, timeout=60,
            creationflags=_windows_hide_flags(), check=False,
        )
    except subprocess.SubprocessError as exc:
        raise OSError(f"could not list the files dropped since {since[:10]}: {exc}") from exc
    if listed.returncode != 0:
        raise OSError(f"could not list the files dropped since {since[:10]}: git exited {listed.returncode}")
    real_root = root.resolve()
    directories = {
        parent
        for name in os.fsdecode(listed.stdout).split("\0")
        if name
        for parent in (root / name).parents
        if parent != root and parent.is_relative_to(root)
    }
    removed = 0
    for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
        try:
            if directory.resolve() == real_root / directory.relative_to(root):
                directory.rmdir()
                removed += 1
        except OSError:
            pass
    return removed


def has_dirty_python_files(root: Path) -> bool:
    """True when local edits or an autostash pop left modified or untracked Python files."""
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain", "-z", "--", "*.py"],
            cwd=root, stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=True,
            creationflags=_windows_hide_flags(),
        )
    except (OSError, subprocess.SubprocessError):
        return True
    return bool(result.stdout)


def changed_python_files(root: Path, recorded: str) -> list[Path] | None:
    """Return both sides of moved/changed Python files since *recorded*, or ``None`` for a full sweep."""
    since = recorded.rpartition(":")[2]
    if not recorded.startswith("git:") or not _is_object_id(since):
        return None
    try:
        result = subprocess.run(
            ["git", "diff", "--name-only", "--no-renames", "-z", f"{since}^{{commit}}", "HEAD", "--", "*.py"],
            cwd=root, stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=True,
            creationflags=_windows_hide_flags(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return [root / path for path in os.fsdecode(result.stdout).split("\0") if path]


def invalidate_changed_bytecode(root: Path, changes: list[Path]) -> list[str]:
    targets: list[str] = []
    real_root = root.resolve()
    for path in changes:
        relative = path.relative_to(root)
        cache = path.parent / "__pycache__"
        if cache.resolve() != real_root / relative.parent / "__pycache__":
            continue
        if cache.is_dir():
            for entry in cache.iterdir():
                if entry.name.startswith(path.stem + ".") and entry.suffix == ".pyc":
                    entry.unlink()
            with suppress(OSError):
                cache.rmdir()
        top = relative.parts[0]
        if (
            not top.startswith(".")
            and top not in BYTECODE_COMPILE_SKIP_DIRS
            and (len(relative.parts) == 1 or (root / top / "__init__.py").is_file())
            and not path.is_symlink()
            and path.is_file()
        ):
            targets.append(str(path))
    return targets


def _full_compile_targets(root: Path) -> list[str]:
    return [
        str(entry)
        for entry in sorted(root.iterdir())
        if not entry.name.startswith(".") and not entry.is_symlink() and (
            (entry.is_file() and entry.suffix == ".py")
            or (entry.is_dir() and entry.name not in BYTECODE_COMPILE_SKIP_DIRS
                and (entry / "__init__.py").is_file())
        )
    ]


def compile_checkout_bytecode(root: Path, changed: list[str] | None = None) -> bool:
    """Precompile runtime Python modules in *root* with the active interpreter.

    For full-tree compiles (``changed is None``), directory targets use stdlib
    ``compileall -j 0`` directly. For incremental file lists of 8+ paths, a
    child ``ProcessPoolExecutor`` compiles in parallel because stdlib
    ``compileall`` ignores ``-j`` on individual file arguments. Skipped on
    Windows to avoid Defender AV overhead/locks on bulk ``.pyc`` writes.
    """
    if sys.platform == "win32":
        return False
    try:
        if changed is not None:
            if not changed:
                return True
            if len(changed) < 8:
                result = subprocess.run(
                    [sys.executable, "-I", "-m", "compileall", "-f", "-qq", *changed],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    timeout=120, check=False,
                )
            else:
                result = subprocess.run(
                    [sys.executable, "-I", "-c", _PARALLEL_COMPILE_SCRIPT],
                    input=os.fsencode("\0".join(changed)),
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    timeout=120, check=False,
                )
            return result.returncode == 0
        targets = _full_compile_targets(root)
        if not targets:
            return False
        result = subprocess.run(
            [sys.executable, "-I", "-m", "compileall", "-f", "-qq", "-j", "1" if len(targets) < 8 else "0", *targets],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=120, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def refresh_checkout_bytecode(
    root: Path,
    *,
    clear_fn: Callable[[Path], int] = clear_bytecode_cache,
    prune_fn: Callable[[Path, str], int] = prune_dropped_directories,
    record_swept_fn: Callable[[], None] | None = None,
    changed_fn: Callable[[Path, str], list[Path] | None] = changed_python_files,
    compile_fn: Callable[[Path, list[str] | None], bool] = compile_checkout_bytecode,
    fingerprint_fn: Callable[[Path], str | None] = read_git_revision_fingerprint,
) -> bool:
    """Sweep stale bytecode, prune dropped dirs, and precompile runtime modules.

    Returns ``True`` when the checkout's runtime bytecode is compiled and up to
    date for the active interpreter (always ``False`` on Windows).
    """
    raw_current = fingerprint_fn(root) or ""
    # Reftable or broken checkouts can produce ``git:<ref>:unresolved``; never treat an unresolved
    # ref as a pinned commit or early-return on it (always full-sweep and skip the compiled stamp).
    current = raw_current if _is_object_id(raw_current.rpartition(":")[2]) else ""
    compiled_stamp = f"{sys.implementation.cache_tag}:{current}" if current else ""
    recorded_swept = read_stamp(root, BYTECODE_FINGERPRINT_FILE)
    recorded_compiled = read_stamp(root, BYTECODE_COMPILED_FILE)
    dirty = has_dirty_python_files(root) if current else True

    if (
        current
        and not dirty
        and recorded_swept == current
        and (sys.platform == "win32" or recorded_compiled == compiled_stamp)
    ):
        return sys.platform != "win32"

    # Drop any prior compiled stamp before mutating __pycache__ so a failed,
    # timed-out, or interrupted sweep never leaves a stale stamp behind.
    clear_compiled_stamp(root)
    targets: list[str] | None = None
    already_swept_for_head = bool(current and not dirty and recorded_swept == current)
    if not already_swept_for_head:
        can_incremental = (
            bool(current)
            and not dirty
            and (sys.platform == "win32" or recorded_compiled == f"{sys.implementation.cache_tag}:{recorded_swept}")
        )
        changes = changed_fn(root, recorded_swept) if can_incremental else None
        if changes is None:
            removed = clear_fn(root)
            if removed:
                print(f"  ✓ Cleared {removed} stale __pycache__ director{'y' if removed == 1 else 'ies'}")
        else:
            targets = invalidate_changed_bytecode(root, changes)
        if pruned := prune_fn(root, recorded_swept):
            print(f"  ✓ Removed {pruned} director{'y' if pruned == 1 else 'ies'} the new version no longer has")
        if record_swept_fn is not None:
            record_swept_fn()
        elif current:
            with suppress(OSError):
                write_stamp(root, BYTECODE_FINGERPRINT_FILE, current)

    compiled_ok = compile_fn(root, targets)
    if compiled_ok:
        if targets is None or targets:
            print("  ✓ Precompiled checkout bytecode")
        if compiled_stamp and not dirty:
            with suppress(OSError):
                write_stamp(root, BYTECODE_COMPILED_FILE, compiled_stamp)
    return compiled_ok


def main() -> int:
    if len(sys.argv) != 2:
        return 2
    root = Path(sys.argv[1]).resolve()
    try:
        return 0 if refresh_checkout_bytecode(root) else 1
    except (OSError, subprocess.SubprocessError):
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
