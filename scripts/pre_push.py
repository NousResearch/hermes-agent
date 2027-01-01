#!/usr/bin/env python3
"""Fast changed-files-only pre-push check: ruff, oxlint, tsrs, and diff/path-scoped guards.

Runs only the checks relevant to files changed in the pushed range (destination remote SHA when
available from git hook stdin, else merge-base with ``origin/main``), executing Python and
TypeScript lanes in parallel so clean-HEAD pushes stay fast while catching broken diffs before CI.
Dirty or non-HEAD pushes materialize an isolated snapshot and run both the pushed commit's
``scripts/check`` and the same workspace JS/TS lint + typecheck lane.

Usage:
    python scripts/pre_push.py                  # diff merge-base(origin/main, HEAD)..HEAD
    python scripts/pre_push.py --from-stdin     # read git pre-push refs from stdin (hook mode)
    python scripts/pre_push.py --base origin/main --head HEAD
    python scripts/pre_push.py --dry-run        # print planned checks without running
"""

from __future__ import annotations

import argparse
import ast
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Event

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from pm.filesystem import is_junction
from scripts.code_health import gitio
from scripts.code_health.guard_runner import SCOPED_PY_GUARD_SCRIPTS
from scripts.code_health.ruff_runner import resolve_ruff
from scripts.code_health.scope import (
    JS_EXTS as _JS_EXTS,
    PATH_ARG_LIMIT as _PATH_ARG_LIMIT,
    RUFF_SUFFIXES,
    detached_spawn_py_files as _detached_spawn_py_files,
    footgun_py_files as _footgun_py_files,
    full_guard_triggers as _full_guard_triggers,
    ruff_needs_full,
    select_fast_guards as _select_fast_guards,
)

# scripts/check and guard_runner allow 900s per external check; leave room for setup and reporting.
_CHECK_TIMEOUT = 1200.0
_TERM_GRACE_SECONDS = 0.5
_DRAIN_TIMEOUT_SECONDS = 3.0
_POLL_SECONDS = 0.2
_ARCHIVE_SUFFIXES = (".tar.gz", ".tgz")
_EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
# Blocking checks in scripts/check that the fast pre-push path covers (scoped or trigger-gated).
# Any check in scripts/check outside this set (e.g. `ty`) is reported via `not run: ...`.
_COVERED_CHECK_NAMES = frozenset(
    {
        "footguns",
        "shebangs",
        "no-tmp",
        "detached-spawns",
        "install-root",
        "config-writers",
        "config-readers",
        "profile-create-entry",
        "tool-discovery",
        "packaged-imports",
        "os-marker-fakes",
        "agents-md",
        "shims",
        "case-collisions",
        "line-endings",
        "dockerfile-downloads",
        "lazy-deps",
        "profile-archives",
        "desktop-design-tokens",
        "backend-imports",
        "blob-size",
        "ruff",
        "health",
    }
)


@dataclass(frozen=True)
class WorkspaceSpec:
    name: str
    root: str
    lint_roots: tuple[str, ...]
    diff_scoped_oxlint: bool
    dependents: tuple[str, ...] = ()


# Longest root prefix first so ui-tui/packages/hermes-ink matches before ui-tui.
# Package typecheck commands stay owned by each workspace's package.json (`pnpm run typecheck`).
WORKSPACES: tuple[WorkspaceSpec, ...] = (
    WorkspaceSpec(
        name="hermes-ink",
        root="ui-tui/packages/hermes-ink",
        lint_roots=("src/",),
        diff_scoped_oxlint=False,
        dependents=("ui-tui",),
    ),
    WorkspaceSpec(
        name="bootstrap-installer",
        root="apps/bootstrap-installer",
        lint_roots=("src/",),
        diff_scoped_oxlint=False,
    ),
    WorkspaceSpec(
        name="desktop",
        root="apps/desktop",
        lint_roots=("src/", "electron/", "e2e/"),
        diff_scoped_oxlint=True,
    ),
    WorkspaceSpec(
        name="shared",
        root="apps/shared",
        lint_roots=("src/",),
        diff_scoped_oxlint=False,
        dependents=("desktop", "web", "ui-tui"),
    ),
    WorkspaceSpec(
        name="ui-tui",
        root="ui-tui",
        lint_roots=("src/",),
        diff_scoped_oxlint=True,
    ),
    WorkspaceSpec(
        name="web",
        root="web",
        lint_roots=("",),
        diff_scoped_oxlint=True,
    ),
    WorkspaceSpec(
        name="tests-js",
        root="tests-js",
        lint_roots=("",),
        diff_scoped_oxlint=False,
    ),
)
_WORKSPACE_BY_NAME: dict[str, WorkspaceSpec] = {ws.name: ws for ws in WORKSPACES}


@dataclass(frozen=True)
class CheckJob:
    label: str
    argv: tuple[str, ...]
    cwd: Path
    timeout: float = 300.0


def _is_zero_sha(sha: str | None) -> bool:
    return bool(sha) and set(sha) <= {"0"}


def _is_ancestor(repo: Path, ancestor: str, descendant: str) -> bool:
    proc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor, descendant],
        cwd=repo,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=30,
        check=False,
    )
    return proc.returncode == 0


def _try_default_base(repo: Path, tip: str) -> str | None:
    """Merge-base with ``origin/main`` (or ``main`` when distinct from ``tip``)."""
    mb = gitio.git(repo, "merge-base", tip, "origin/main", check=False).strip()
    if mb:
        return mb
    mb = gitio.git(repo, "merge-base", tip, "main", check=False).strip()
    if mb and mb != tip:
        return mb
    return None


def _resolve_push_base(
    repo: Path,
    base_override: str | None,
    local_sha: str,
    remote_sha: str | None = None,
) -> str:
    """Resolve the comparison base for pushing ``local_sha`` to a destination at ``remote_sha``."""
    if base_override:
        return gitio.resolve_rev(repo, base_override)
    if remote_sha and not _is_zero_sha(remote_sha):
        remote_commit = gitio.commit_or_none(repo, remote_sha)
        if remote_commit:
            if remote_commit == local_sha or _is_ancestor(repo, remote_commit, local_sha):
                return remote_commit
            mb = gitio.git(repo, "merge-base", local_sha, remote_commit, check=False).strip() or None
            default = _try_default_base(repo, local_sha)
            if default and default != local_sha and (not mb or _is_ancestor(repo, mb, default)):
                return default
            if mb and mb != local_sha:
                return mb
    default = _try_default_base(repo, local_sha)
    if default:
        return default
    parent = gitio.commit_or_none(repo, f"{local_sha}^1")
    return parent or _EMPTY_TREE


def _changed_files(repo: Path, base: str, head: str) -> list[str]:
    """Return all changed paths between ``base`` and ``head``, including rename sources."""
    out = gitio.git(repo, "diff", "--name-status", "-M", "--diff-filter=ACMRD", "-z", "--no-color", base, head)
    fields = out.split("\0")
    paths: set[str] = set()
    i = 0
    while i < len(fields) and fields[i]:
        code = fields[i][0]
        if code in "RC":
            old, new = fields[i + 1], fields[i + 2]
            if code == "R" and old:
                paths.add(old.replace("\\", "/"))
            if new:
                paths.add(new.replace("\\", "/"))
            i += 3
            continue
        path = fields[i + 1]
        if path:
            paths.add(path.replace("\\", "/"))
        i += 2
    return sorted(paths)


def _workspace_for(rel: str) -> WorkspaceSpec | None:
    for ws in WORKSPACES:
        if rel.startswith(ws.root + "/"):
            return ws
    return None


def _in_lint_roots(ws_rel: str, lint_roots: tuple[str, ...]) -> bool:
    return any(root == "" or ws_rel.startswith(root) for root in lint_roots)


def _find_oxlint_bin(repo: Path) -> Path | None:
    candidate = repo / "node_modules" / "oxlint" / "bin" / "oxlint"
    return candidate if candidate.is_file() else None


def _expand_dependents(workspaces: set[WorkspaceSpec]) -> set[WorkspaceSpec]:
    expanded = set(workspaces)
    queue = list(workspaces)
    while queue:
        ws = queue.pop()
        for dep_name in ws.dependents:
            dep = _WORKSPACE_BY_NAME.get(dep_name)
            if dep is not None and dep not in expanded:
                expanded.add(dep)
                queue.append(dep)
    return expanded


def _has_js_workspace_changes(changed: list[str]) -> bool:
    for rel in changed:
        ws = _workspace_for(rel)
        if ws is None:
            continue
        ws_rel = rel[len(ws.root) + 1 :]
        if Path(rel).suffix in _JS_EXTS or ws_rel.startswith("tsconfig") or ws_rel == "package.json":
            return True
    return False


def _worktree_is_clean(repo: Path, *, allow_untracked: bool) -> bool:
    args = ("status", "--porcelain", "--untracked-files=no") if allow_untracked else ("status", "--porcelain")
    return not gitio.git(repo, *args, check=False).strip()


_DISK_WALKING_FULL_GUARDS = frozenset(
    {
        "footguns",
        "install-root",
        "config-writers",
        "config-readers",
        "profile-create-entry",
        "backend-imports",
        "os-marker-fakes",
        "desktop-design-tokens",
        "agents-md",
        "dockerfile-downloads",
    }
)


def _needs_strict_clean(repo: Path, changed: list[str]) -> bool:
    """Return True when untracked files could affect the fast lane (JS workspaces or disk-walking full guards)."""
    if _has_js_workspace_changes(changed):
        return True
    existing_sorted = sorted(p for p in changed if (repo / p).is_file())
    py_files = [p for p in existing_sorted if p.endswith(".py")]
    full_triggers = _full_guard_triggers(changed, py_files, existing_sorted, repo)
    extra_full = [name for name, triggered in full_triggers.items() if triggered and name != "shebangs"]
    guards = _select_fast_guards(changed, full_shebangs=full_triggers["shebangs"], extra_full=extra_full)
    # A whole-tree ruff (config, pin or ignore-file edit) would lint untracked scratch .py too.
    return bool(_DISK_WALKING_FULL_GUARDS.intersection(guards)) or ruff_needs_full(changed)


def _scripts_check_names(repo: Path) -> list[str]:
    """Read guard/check names declared in ``scripts/check`` without executing it."""
    check_path = repo / "scripts/check"
    if not check_path.is_file():
        return []
    try:
        tree = ast.parse(check_path.read_text(encoding="utf-8-sig"), filename=str(check_path))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return []
    names: list[str] = []
    for node in tree.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Dict):
            continue
        if not any(isinstance(t, ast.Name) and t.id in {"_GUARDS", "_DIFF_GUARDS"} for t in node.targets):
            continue
        for key in node.value.keys:
            if isinstance(key, ast.Constant) and isinstance(key.value, str) and key.value not in names:
                names.append(key.value)
    return names


def _omitted_checks(repo: Path, changed: list[str], scheduled_guards: set[str] | None = None) -> list[str]:
    """Blocking CI checks intentionally omitted from the fast pre-push path."""
    if not changed:
        return []
    ran = scheduled_guards or set()
    has_py = any(p.endswith(".py") for p in changed)
    omitted: list[str] = []
    # `ty` (PR lint.yml / scripts/check ty gate) is intentionally kept out of the <3s fast path.
    if has_py and "ty" not in ran:
        omitted.append("ty")
    for name in _scripts_check_names(repo):
        if name == "ty" and not has_py:
            continue
        if name not in _COVERED_CHECK_NAMES and name not in ran and name not in omitted:
            omitted.append(name)
    return omitted


def _plan_scoped_guard_jobs(
    repo: Path,
    existing_sorted: list[str],
    py_files: list[str],
    base: str,
    head: str,
    full_triggers: dict[str, bool],
    changed: list[str] | None = None,
) -> list[CheckJob]:
    jobs: list[CheckJob] = []

    blob_script = repo / "scripts/ci/check_blob_size.py"
    if blob_script.is_file():
        blob_argv = [sys.executable, str(blob_script), "--repo", str(repo), "--head", head]
        if base != _EMPTY_TREE:
            blob_argv.extend(["--base", base])
        jobs.append(CheckJob("blob-size (--head)", tuple(blob_argv), repo))

    # Delegate to --base so check_no_tmp_literals keeps its directory exclusions and _BASELINE.
    if (repo / "scripts/check_no_tmp_literals.py").is_file():
        no_tmp_argv = [sys.executable, str(repo / "scripts/check_no_tmp_literals.py")]
        if base != _EMPTY_TREE:
            no_tmp_argv.extend(["--base", base])
        jobs.append(CheckJob("no-tmp (--base)", tuple(no_tmp_argv), repo))

    line_endings_script = repo / "scripts/ci/check_line_endings.py"
    if line_endings_script.is_file():
        le_argv = [sys.executable, str(line_endings_script), "--root", str(repo)]
        if base != _EMPTY_TREE:
            le_argv.extend(["--base", base])
        jobs.append(CheckJob("line-endings (--base)", tuple(le_argv), repo))

    # Check every changed existing file (extensionless scripts, embedded payloads, etc.) via
    # check_bash_shebangs.py's own rules instead of narrowing to .sh/.bash filenames.
    shebang_script = repo / "scripts/check_bash_shebangs.py"
    if existing_sorted and not full_triggers["shebangs"] and shebang_script.is_file():
        jobs.append(
            CheckJob(
                "shebangs (changed files)",
                (sys.executable, str(shebang_script), "--root", str(repo), "--", *existing_sorted),
                repo,
            )
        )

    footgun_script = repo / "scripts/check-windows-footguns.py"
    footgun_files = _footgun_py_files(existing_sorted)
    if footgun_files and not full_triggers["footguns"] and footgun_script.is_file():
        jobs.append(
            CheckJob(
                "footguns (changed .py)",
                (sys.executable, str(footgun_script), "--", *footgun_files),
                repo,
            )
        )

    detached_script = repo / "scripts/check_detached_spawns.py"
    detached_files = _detached_spawn_py_files(py_files)
    if detached_files and not full_triggers["detached-spawns"] and detached_script.is_file():
        jobs.append(
            CheckJob(
                "detached-spawns (changed .py)",
                (sys.executable, str(detached_script), "--", *detached_files),
                repo,
            )
        )

    runner = repo / "scripts/code_health/guard_runner.py"
    scoped_names = [
        name
        for name, script_rel in SCOPED_PY_GUARD_SCRIPTS.items()
        if not full_triggers[name] and (repo / script_rel).is_file()
    ]
    # shims also runs when the only .py change is a deletion (a removed shim has no file to pass).
    # Not on .py-free pushes: its stray scan reads untracked files, which a clean-HEAD push ignores.
    any_py = py_files or any(p.endswith(".py") for p in changed or ())
    if scoped_names and (py_files or ("shims" in scoped_names and any_py)) and runner.is_file():
        jobs.append(
            CheckJob(
                f"py guards ({','.join(scoped_names)})",
                (
                    sys.executable,
                    str(runner),
                    "--root",
                    str(repo),
                    "--only",
                    ",".join(scoped_names),
                    "--",
                    *py_files,
                ),
                repo,
                timeout=_CHECK_TIMEOUT,
            )
        )
    return jobs


def _plan_js_jobs(
    repo: Path,
    changed: list[str],
    existing: set[str],
    base: str,
    *,
    has_js_tools: bool | None,
    oxlint_bin: Path | None,
) -> tuple[list[CheckJob], list[str]]:
    touched_js: dict[WorkspaceSpec, list[str]] = {}
    touched_ts_ws: set[WorkspaceSpec] = set()
    for rel in changed:
        ws = _workspace_for(rel)
        if ws is None:
            continue
        ws_rel = rel[len(ws.root) + 1 :]
        if Path(rel).suffix in _JS_EXTS:
            # Deletions and rename sources still trigger workspace typecheck so broken imports fail.
            touched_ts_ws.add(ws)
            if rel in existing and _in_lint_roots(ws_rel, ws.lint_roots):
                touched_js.setdefault(ws, []).append(ws_rel)
        elif ws_rel.startswith("tsconfig") or ws_rel == "package.json":
            touched_ts_ws.add(ws)

    typecheck_ws = _expand_dependents(touched_ts_ws)
    if not typecheck_ws and not touched_js:
        return [], []

    tools_ok = (
        shutil.which("node") is not None and shutil.which("pnpm") is not None
        if has_js_tools is None
        else has_js_tools
    )
    oxlint = _find_oxlint_bin(repo) if oxlint_bin is None else oxlint_bin
    if not tools_ok or oxlint is None:
        return [], ["JS/TS checks skipped (node, pnpm, or root node_modules not installed; run `just js-install`)"]

    jobs: list[CheckJob] = []
    oxlint_check_script = repo / "scripts/ci/oxlint-check.mjs"
    for ws in WORKSPACES:
        ws_dir = repo / ws.root
        if ws in touched_js:
            ws_files = sorted(touched_js[ws])
            if ws.diff_scoped_oxlint and oxlint_check_script.is_file():
                cmd = ("node", str(oxlint_check_script), "--base", base, *ws_files)
            else:
                # A push touching only files the workspace config ignores (generated contracts) selects none.
                cmd = ("node", str(oxlint), "--deny-warnings", "--no-error-on-unmatched-pattern", *ws_files)
            jobs.append(CheckJob(f"oxlint ({ws.name}, {len(ws_files)} file(s))", cmd, ws_dir))
        if ws in typecheck_ws:
            jobs.append(CheckJob(f"typecheck ({ws.name})", ("pnpm", "--dir", ws.root, "run", "typecheck"), repo))
    return jobs, []


def _committed_archive_offenders(changed: list[str], existing: set[str]) -> list[str]:
    return [p for p in changed if p in existing and p.casefold().endswith(_ARCHIVE_SUFFIXES)]


def plan_checks(
    repo: Path,
    changed: list[str],
    base: str,
    head: str,
    *,
    ruff_cmd: list[str] | None = None,
    has_js_tools: bool | None = None,
    oxlint_bin: Path | None = None,
) -> tuple[list[CheckJob], list[str]]:
    """Plan changed-files-only checks and return ``(jobs, skipped_notes)``."""
    if not changed:
        return [], []
    existing_sorted = sorted(p for p in changed if (repo / p).is_file())
    existing_set = set(existing_sorted)
    py_files = [p for p in existing_sorted if p.endswith(".py")]
    full_triggers = _full_guard_triggers(changed, py_files, existing_sorted, repo)

    jobs: list[CheckJob] = []
    ruff_files = [p for p in existing_sorted if p.endswith(RUFF_SUFFIXES)]
    if ruff_needs_full(changed) or ruff_files:
        ruff = [*(ruff_cmd if ruff_cmd is not None else resolve_ruff(repo)), "check", "--config", str(repo / "ruff.toml")]
        if ruff_needs_full(changed):  # a config, pin or ignore-file edit reaches every file
            jobs.append(CheckJob("ruff (whole tree)", (*ruff, "."), repo))
        else:
            jobs.append(CheckJob("ruff (changed .py)", (*ruff, "--force-exclude", "--", *ruff_files), repo))

    jobs.extend(_plan_scoped_guard_jobs(repo, existing_sorted, py_files, base, head, full_triggers, changed))

    extra_full = [name for name, triggered in full_triggers.items() if triggered and name != "shebangs"]
    guards = _select_fast_guards(changed, full_shebangs=full_triggers["shebangs"], extra_full=extra_full)
    if guards and (repo / "scripts/check").is_file():
        guards_argv = [sys.executable, str(repo / "scripts/check"), "--only", ",".join(guards)]
        if base != _EMPTY_TREE:
            guards_argv.extend(["--base", base])
        jobs.append(CheckJob(f"fast guards ({','.join(guards)})", tuple(guards_argv), repo, timeout=_CHECK_TIMEOUT))

    js_jobs, notes = _plan_js_jobs(
        repo, changed, existing_set, base, has_js_tools=has_js_tools, oxlint_bin=oxlint_bin
    )
    jobs.extend(js_jobs)
    return jobs, notes


def _output_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value


def _timeout_result(job: CheckJob, stdout: str, stderr: str, t0: float) -> tuple[CheckJob, int, str, float]:
    output = f"{job.label} timed out after {job.timeout:g}s\n{stdout}{stderr}".strip()
    return job, 124, output, time.monotonic() - t0


def _communicate(proc: subprocess.Popen, timeout: float, cancelled: Event | None) -> tuple[str, str]:
    """Read output up to the job deadline; main-thread interrupts wake workers between polls."""
    if cancelled is None:
        return proc.communicate(timeout=timeout)
    deadline = time.monotonic() + timeout
    while not cancelled.is_set():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(proc.args, timeout)
        try:
            return proc.communicate(timeout=min(_POLL_SECONDS, remaining))
        except subprocess.TimeoutExpired:
            continue
    raise CancelledError


def _drain_after_stop(proc: subprocess.Popen) -> tuple[str, str]:
    try:
        stdout, stderr = proc.communicate(timeout=_DRAIN_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired as exc:
        return _output_text(exc.output), _output_text(exc.stderr)
    return _output_text(stdout), _output_text(stderr)


def _killpg(pgid: int, sig: int) -> None:
    # POSIX-only; callers are the POSIX job helpers.
    os.killpg(pgid, sig)  # windows-footgun: ok - POSIX-only caller  # ty: ignore[missing-attribute]


def _posix_group_alive(pgid: int) -> bool:
    try:
        _killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _stop_posix_job(proc: subprocess.Popen) -> None:
    # The runner created the session, so pgid == proc.pid. Keep that id: once the leader exits
    # it is no longer discoverable by pid, but the group remains reserved while descendants live.
    pgid = proc.pid
    try:
        _killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + _TERM_GRACE_SECONDS
    while time.monotonic() < deadline:
        if proc.poll() is not None and not _posix_group_alive(pgid):
            return
        time.sleep(0.02)
    try:
        _killpg(pgid, getattr(signal, "SIGKILL", signal.SIGTERM))
    except ProcessLookupError:
        pass


def _run_job_posix(
    job: CheckJob, env: dict[str, str] | None, cancelled: Event | None
) -> tuple[CheckJob, int, str, float]:
    t0 = time.monotonic()
    proc = subprocess.Popen(
        list(job.argv),
        cwd=job.cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    )
    try:
        stdout, stderr = _communicate(proc, job.timeout, cancelled)
    except BaseException as exc:
        _stop_posix_job(proc)
        stdout, stderr = _drain_after_stop(proc)
        if isinstance(exc, subprocess.TimeoutExpired):
            return _timeout_result(job, stdout, stderr, t0)
        raise
    try:
        _killpg(proc.pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    except ProcessLookupError:
        pass
    return job, proc.returncode, (stdout + stderr).strip(), time.monotonic() - t0


def _run_job_windows(
    job: CheckJob, env: dict[str, str] | None, cancelled: Event | None
) -> tuple[CheckJob, int, str, float]:
    import _winapi  # type: ignore[import-not-found]

    from hermes_cli import update_lock

    t0 = time.monotonic()
    # Bind the suspended launcher before it runs, so nothing it starts can leave the job.
    # Closing the handle kills the whole tree, including after an intermediate launcher exits.
    job_handle = update_lock.new_kill_on_close_job(0)
    proc: subprocess.Popen | None = None
    try:
        proc = subprocess.Popen(
            list(job.argv),
            cwd=job.cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=update_lock.CREATE_SUSPENDED,
        )
        update_lock.assign_to_job(job_handle, proc)
        update_lock.resume_suspended_child(proc)
        stdout, stderr = _communicate(proc, job.timeout, cancelled)
        return job, proc.returncode, (stdout + stderr).strip(), time.monotonic() - t0
    except BaseException as exc:
        if proc is not None:
            _winapi.CloseHandle(job_handle)  # ty: ignore[missing-attribute]
            job_handle = 0
            try:
                proc.kill()
            except OSError:
                pass
            stdout, stderr = _drain_after_stop(proc)
            if isinstance(exc, subprocess.TimeoutExpired):
                return _timeout_result(job, stdout, stderr, t0)
        raise
    finally:
        if job_handle:
            _winapi.CloseHandle(job_handle)  # ty: ignore[missing-attribute]


def _run_job(
    job: CheckJob, env: dict[str, str] | None = None, *, cancelled: Event | None = None
) -> tuple[CheckJob, int, str, float]:
    if sys.platform == "win32":
        return _run_job_windows(job, env, cancelled)
    return _run_job_posix(job, env, cancelled)


def _execute_jobs(
    jobs: list[CheckJob],
    *,
    dry_run: bool = False,
    env: dict[str, str] | None = None,
    t_start: float | None = None,
) -> int:
    start = time.monotonic() if t_start is None else t_start
    if dry_run:
        for job in jobs:
            print(f"{job.label}: {' '.join(job.argv)}")
        return 0
    workers = min(len(jobs), max(os.cpu_count() or 1, 2))
    cancelled = Event()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            results = list(pool.map(lambda j: _run_job(j, env=env, cancelled=cancelled), jobs))
        finally:
            # Ctrl-C interrupts the main thread while it waits on the pool; tell workers to
            # stop their checks now so executor shutdown does not wait out their full timeouts.
            cancelled.set()
    failed = [r for r in results if r[1] != 0]
    for job, code, output, elapsed in results:
        tag = "FAIL" if code != 0 else "ok"
        print(f"  [{tag:4s}] {elapsed:5.2f}s  {job.label}")
        if code != 0 and output:
            print(output)
            print()
    total = time.monotonic() - start
    status = "FAILED: " + ", ".join(r[0].label for r in failed) if failed else "ok"
    print(f"pre-push: {len(results)} check(s) in {total:.2f}s ({status})")
    return 1 if failed else 0


def _run_for_diff(
    repo: Path,
    base: str,
    head: str,
    *,
    explicit_files: list[str] | None = None,
    changed_override: list[str] | None = None,
    dry_run: bool = False,
    env: dict[str, str] | None = None,
) -> int:
    t_start = time.monotonic()
    if explicit_files is not None:
        changed = sorted({f.replace("\\", "/") for f in explicit_files})
    elif changed_override is not None:
        changed = changed_override
    else:
        changed = _changed_files(repo, base, head)
    existing_set = {p for p in changed if (repo / p).is_file()}
    archives = _committed_archive_offenders(changed, existing_set)
    if archives:
        for path in archives:
            print(f"pre-push: forbidden profile archive in pushed diff: {path}", file=sys.stderr)
        return 1

    jobs, notes = plan_checks(repo, changed, base, head)
    for note in notes:
        print(f"pre-push: {note}", file=sys.stderr)
    omitted = _omitted_checks(repo, changed)
    if not jobs:
        print(f"pre-push: 0 checks needed ({len(changed)} changed file(s))")
        if omitted:
            print(f"pre-push: not run: {', '.join(omitted)} (run `just check` for full suite)")
        return 0
    rc = _execute_jobs(jobs, dry_run=dry_run, env=env, t_start=t_start)
    if omitted:
        print(f"pre-push: not run: {', '.join(omitted)} (run `just check` for full suite)")
    return rc


def _symlink_path(target: Path, link: Path, *, is_dir: bool) -> None:
    try:
        os.symlink(target, link, target_is_directory=is_dir)
    except OSError:
        if sys.platform == "win32" and is_dir:
            import _winapi  # type: ignore[import-not-found]

            _winapi.CreateJunction(str(target), str(link))
            return
        raise


def _is_link(path: Path) -> bool:
    return path.is_symlink() or is_junction(path)


def _mirror_nm_entry(entry: Path, dest: Path, repo_resolved: Path, repo_nm: Path, tree_dir: Path) -> None:
    if dest.exists() or _is_link(dest):
        return
    resolved = entry.resolve()
    # Workspace links (including Windows directory junctions, e.g. @hermes/shared -> apps/shared)
    # must point into the snapshot tree so typecheck evaluates the pushed commit's code.
    if _is_link(entry):
        try:
            rel = resolved.relative_to(repo_resolved)
        except ValueError:
            rel = None
        if rel is not None and not resolved.is_relative_to(repo_nm):
            snap_target = tree_dir / rel
            if snap_target.exists():
                _symlink_path(snap_target, dest, is_dir=snap_target.is_dir())
                return
    _symlink_path(resolved, dest, is_dir=resolved.is_dir())


def _link_node_modules_into_snapshot(repo: Path, tree_dir: Path) -> None:
    """Link root and workspace ``node_modules`` into ``tree_dir``, redirecting workspace links."""
    repo_resolved = repo.resolve()
    repo_nm = (repo_resolved / "node_modules").resolve()
    if repo_nm.is_dir() and not (tree_dir / "node_modules").exists():
        _symlink_path(repo_nm, tree_dir / "node_modules", is_dir=True)
    for ws in WORKSPACES:
        src_nm = repo_resolved / ws.root / "node_modules"
        ws_dir = tree_dir / ws.root
        if not src_nm.is_dir() or not ws_dir.is_dir():
            continue
        dst_nm = ws_dir / "node_modules"
        dst_nm.mkdir(exist_ok=True)
        for entry in src_nm.iterdir():
            if entry.name.startswith("@") and entry.is_dir() and not _is_link(entry):
                scope_dst = dst_nm / entry.name
                scope_dst.mkdir(exist_ok=True)
                for scoped in entry.iterdir():
                    _mirror_nm_entry(scoped, scope_dst / scoped.name, repo_resolved, repo_nm, tree_dir)
            else:
                _mirror_nm_entry(entry, dst_nm / entry.name, repo_resolved, repo_nm, tree_dir)


def _run_snapshot_js_lane(
    repo: Path,
    tree_dir: Path,
    git_dir: str,
    index_file: Path,
    base: str,
    changed: list[str],
    *,
    dry_run: bool = False,
) -> int:
    if not _has_js_workspace_changes(changed):
        return 0
    _link_node_modules_into_snapshot(repo, tree_dir)
    existing_in_tree = {p for p in changed if (tree_dir / p).is_file()}
    js_jobs, notes = _plan_js_jobs(
        tree_dir, changed, existing_in_tree, base, has_js_tools=None, oxlint_bin=None
    )
    for note in notes:
        print(f"pre-push: {note}", file=sys.stderr)
    if not js_jobs:
        return 0
    js_env = {
        **os.environ,
        "GIT_DIR": git_dir,
        "GIT_WORK_TREE": str(tree_dir),
        "GIT_INDEX_FILE": str(index_file),
    }
    return _execute_jobs(js_jobs, dry_run=dry_run, env=js_env)


def _judge_commit_snapshot(
    repo: Path, local_sha: str, *, base: str | None = None, dry_run: bool = False
) -> int:
    """Materialize ``local_sha`` and run both its ``scripts/check --commit`` and the JS/TS lane."""
    git_dir = gitio.git(repo, "rev-parse", "--absolute-git-dir").strip()
    effective_base = base or _resolve_push_base(repo, None, local_sha, None)
    changed = _changed_files(repo, effective_base, local_sha)
    with tempfile.TemporaryDirectory(prefix="hermes-prepush-snap-") as tmp:
        tree_dir = Path(tmp) / "tree"
        tree_dir.mkdir()
        index_file = Path(tmp) / "index"
        snap_env = {**os.environ, "GIT_DIR": git_dir, "GIT_INDEX_FILE": str(index_file)}
        for git_args in (
            ["git", "read-tree", local_sha],
            ["git", "checkout-index", "-a", "-f", f"--prefix={tree_dir.as_posix()}/"],
        ):
            step = subprocess.run(
                git_args, cwd=repo, env=snap_env, capture_output=True, text=True,
                stdin=subprocess.DEVNULL, timeout=300, check=False,
            )
            if step.returncode != 0:
                print(f"pre-push: {' '.join(git_args)} failed: {step.stderr.strip()}", file=sys.stderr)
                return 2
        check_script = tree_dir / "scripts" / "check"
        if not check_script.is_file():
            if _has_js_workspace_changes(changed):
                _link_node_modules_into_snapshot(repo, tree_dir)
            tree_env = {
                **os.environ,
                "GIT_DIR": git_dir,
                "GIT_WORK_TREE": str(tree_dir),
                "GIT_INDEX_FILE": str(index_file),
            }
            return _run_for_diff(
                tree_dir, effective_base, local_sha, changed_override=changed, dry_run=dry_run, env=tree_env
            )
        check_rc = 0
        check_argv = [sys.executable, str(check_script)]
        if base is not None and base != _EMPTY_TREE:
            check_argv.extend(["--base", base])
        check_argv.extend(["--commit", local_sha])
        if dry_run:
            print(f"snapshot check: {' '.join(check_argv)}")
        else:
            run_env = {k: v for k, v in os.environ.items() if k not in ("GIT_INDEX_FILE", "GIT_WORK_TREE")}
            run_env["GIT_DIR"] = git_dir
            job = CheckJob("snapshot check", tuple(check_argv), tree_dir, timeout=_CHECK_TIMEOUT)
            _, check_rc, output, _ = _run_job(job, env=run_env)
            if output:
                print(output)
        js_rc = _run_snapshot_js_lane(repo, tree_dir, git_dir, index_file, effective_base, changed, dry_run=dry_run)
        return check_rc if check_rc != 0 else js_rc


def _run_from_git_stdin(repo: Path, *, base_override: str | None = None, dry_run: bool = False) -> int:
    """Judge every ref pushed via git pre-push stdin, falling back to snapshot for non-HEAD/dirty trees."""
    raw_lines = [line.strip() for line in sys.stdin.read().splitlines() if line.strip()]
    if not raw_lines:
        return 0
    head_sha = gitio.commit_or_none(repo, "HEAD")
    clean_cache: dict[bool, bool] = {}

    def _is_clean(allow_untracked: bool) -> bool:
        if allow_untracked not in clean_cache:
            clean_cache[allow_untracked] = _worktree_is_clean(repo, allow_untracked=allow_untracked)
        return clean_cache[allow_untracked]

    status = 0
    for line in raw_lines:
        parts = line.split()
        if len(parts) < 2:
            continue
        local_sha = parts[1]
        remote_sha = parts[3] if len(parts) >= 4 else None
        if _is_zero_sha(local_sha):
            continue
        probe = subprocess.run(
            ["git", "cat-file", "-e", f"{local_sha}:scripts/check"],
            cwd=repo,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
        if probe.returncode != 0:
            continue
        base = _resolve_push_base(repo, base_override, local_sha, remote_sha)
        if base == local_sha:
            continue
        if local_sha == head_sha:
            changed = _changed_files(repo, base, local_sha)
            allow_untracked = not _needs_strict_clean(repo, changed)
            if _is_clean(allow_untracked):
                if _run_for_diff(repo, base, local_sha, changed_override=changed, dry_run=dry_run) != 0:
                    status = 1
                continue
        if _judge_commit_snapshot(repo, local_sha, base=base, dry_run=dry_run) != 0:
            status = 1
    return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--base", default=None, help="base revision (default: merge-base with origin/main)")
    parser.add_argument("--head", default="HEAD", help="head revision (default: HEAD)")
    parser.add_argument("--files", nargs="*", default=None, help="explicit repo-relative files instead of git diff")
    parser.add_argument("--from-stdin", action="store_true", help="read git pre-push ref lines from stdin")
    parser.add_argument("--dry-run", action="store_true", help="print planned checks without running them")
    args = parser.parse_args(argv)

    repo = args.repo.resolve()
    # git exports GIT_DIR without GIT_WORK_TREE to hooks run from a linked worktree, and a check
    # that runs git from a workspace subdirectory (oxlint-check.mjs) then takes that subdirectory
    # as the top level and diffs the whole repo against it.
    if os.environ.get("GIT_DIR") and not os.environ.get("GIT_WORK_TREE"):
        os.environ["GIT_WORK_TREE"] = str(repo)
    try:
        if args.from_stdin:
            return _run_from_git_stdin(repo, base_override=args.base, dry_run=args.dry_run)
        head = gitio.resolve_rev(repo, args.head)
        base = _resolve_push_base(repo, args.base, head, None)
        head_sha = gitio.commit_or_none(repo, "HEAD")
        if args.files is not None:
            if head != head_sha:
                print(
                    "pre-push: --files checks working-tree paths and cannot be combined with --head != HEAD",
                    file=sys.stderr,
                )
                return 2
            return _run_for_diff(repo, base, head, explicit_files=args.files, dry_run=args.dry_run)
        if head == head_sha:
            changed = _changed_files(repo, base, head)
            allow_untracked = not _needs_strict_clean(repo, changed)
            if _worktree_is_clean(repo, allow_untracked=allow_untracked):
                return _run_for_diff(repo, base, head, changed_override=changed, dry_run=args.dry_run)
        return _judge_commit_snapshot(repo, head, base=base, dry_run=args.dry_run)
    except RuntimeError as exc:
        print(f"pre-push: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
