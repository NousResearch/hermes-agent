#!/usr/bin/env python3
"""Fast changed-files-only pre-push check: ruff, oxlint, tsrs, and diff-scoped guards.

Runs only the checks relevant to files changed between ``--base`` (default: merge-base with
``origin/main``) and ``--head`` (default: ``HEAD``), executing Python and TypeScript lanes in
parallel so pre-push stays under 9 seconds while catching broken diffs before CI.

Usage:
    python scripts/pre_push.py                  # diff merge-base(origin/main, HEAD)..HEAD
    python scripts/pre_push.py --from-stdin     # read git pre-push refs from stdin (hook mode)
    python scripts/pre_push.py --base origin/main --head HEAD
    python scripts/pre_push.py --dry-run        # print planned checks without running
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from scripts.code_health import gitio
from scripts.code_health.ruff_runner import resolve_ruff

_JS_EXTS = frozenset({".js", ".cjs", ".mjs", ".ts", ".tsx"})
_ARCHIVE_SUFFIXES = (".tar.gz", ".tgz")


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


def _resolve_base(repo: Path, base: str | None, head: str) -> str:
    if base:
        return gitio.resolve_rev(repo, base)
    return gitio.default_base(repo, head)


def _changed_files(repo: Path, base: str, head: str) -> list[str]:
    """Return all added, copied, modified, renamed, or deleted paths between ``base`` and ``head``."""
    out = gitio.git(repo, "diff", "--name-only", "--diff-filter=ACMRD", "-z", base, head)
    return sorted({p.replace("\\", "/") for p in out.split("\0") if p})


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


def _select_fast_guards(changed: list[str]) -> list[str]:
    # Only git-tracked / diff-scoped guards run on the live checkout; disk-walking archive checks
    # are replaced by checking the pushed paths directly so ignored local archives do not block.
    guards: list[str] = ["blob-size", "case-collisions"]
    has_py = any(p.endswith(".py") for p in changed)
    has_ts = any(Path(p).suffix in _JS_EXTS for p in changed)
    if has_py or has_ts:
        guards.append("health")
    if has_py:
        guards.append("shims")
    if any(p.endswith((".sh", ".bash")) for p in changed):
        guards.append("shebangs")
    if any(Path(p).name.startswith("Dockerfile") for p in changed):
        guards.append("dockerfile-downloads")
    if any(Path(p).name == "AGENTS.md" for p in changed):
        guards.append("agents-md")
    if any(p.startswith("apps/desktop/") and p.endswith(".css") for p in changed):
        guards.append("desktop-design-tokens")
    return guards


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
            # Deletions still trigger workspace typecheck so broken imports fail pre-push.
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
                cmd = ("node", str(oxlint), "--deny-warnings", *ws_files)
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
    del head
    if not changed:
        return [], []
    existing_set = {p for p in changed if (repo / p).is_file()}

    jobs: list[CheckJob] = []
    py_files = [p for p in changed if p in existing_set and p.endswith(".py")]
    if py_files:
        ruff = ruff_cmd if ruff_cmd is not None else resolve_ruff(repo)
        jobs.append(CheckJob("ruff (changed .py)", (*ruff, "check", "--", *py_files), repo))

    # Delegate to --base so check_no_tmp_literals keeps its directory exclusions and _BASELINE.
    if (repo / "scripts/check_no_tmp_literals.py").is_file():
        jobs.append(
            CheckJob(
                "no-tmp (--base)",
                (sys.executable, str(repo / "scripts/check_no_tmp_literals.py"), "--base", base),
                repo,
            )
        )

    guards = _select_fast_guards(changed)
    if guards and (repo / "scripts/check").is_file():
        jobs.append(
            CheckJob(
                f"fast guards ({','.join(guards)})",
                (sys.executable, str(repo / "scripts/check"), "--only", ",".join(guards), "--base", base),
                repo,
            )
        )

    js_jobs, notes = _plan_js_jobs(
        repo, changed, existing_set, base, has_js_tools=has_js_tools, oxlint_bin=oxlint_bin
    )
    jobs.extend(js_jobs)
    return jobs, notes


def _run_job(job: CheckJob) -> tuple[CheckJob, int, str, float]:
    t0 = time.monotonic()
    proc = subprocess.run(
        list(job.argv),
        cwd=job.cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdin=subprocess.DEVNULL,
        timeout=300,
        check=False,
    )
    elapsed = time.monotonic() - t0
    return job, proc.returncode, (proc.stdout + proc.stderr).strip(), elapsed


def _run_for_diff(
    repo: Path, base: str, head: str, *, explicit_files: list[str] | None = None, dry_run: bool = False
) -> int:
    t_start = time.monotonic()
    changed = (
        sorted({f.replace("\\", "/") for f in explicit_files})
        if explicit_files is not None
        else _changed_files(repo, base, head)
    )
    existing_set = {p for p in changed if (repo / p).is_file()}
    archives = _committed_archive_offenders(changed, existing_set)
    if archives:
        for path in archives:
            print(f"pre-push: forbidden profile archive in pushed diff: {path}", file=sys.stderr)
        return 1

    jobs, notes = plan_checks(repo, changed, base, head)
    for note in notes:
        print(f"pre-push: {note}", file=sys.stderr)
    if not jobs:
        print(f"pre-push: 0 checks needed ({len(changed)} changed file(s))")
        return 0
    if dry_run:
        for job in jobs:
            print(f"{job.label}: {' '.join(job.argv)}")
        return 0

    workers = min(len(jobs), max(os.cpu_count() or 1, 2))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_run_job, jobs))

    failed = [r for r in results if r[1] != 0]
    for job, code, output, elapsed in results:
        tag = "FAIL" if code != 0 else "ok"
        print(f"  [{tag:4s}] {elapsed:5.2f}s  {job.label}")
        if code != 0 and output:
            print(output)
            print()

    total = time.monotonic() - t_start
    status = "FAILED: " + ", ".join(r[0].label for r in failed) if failed else "ok"
    print(f"pre-push: {len(results)} check(s) in {total:.2f}s ({status})")
    return 1 if failed else 0


def _judge_commit_snapshot(repo: Path, local_sha: str) -> int:
    """Materialize ``local_sha`` and run its own committed ``scripts/check --commit``."""
    git_dir = gitio.git(repo, "rev-parse", "--absolute-git-dir").strip()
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
        run_env = {k: v for k, v in os.environ.items() if k not in ("GIT_INDEX_FILE", "GIT_WORK_TREE")}
        run_env["GIT_DIR"] = git_dir
        proc = subprocess.run(
            [sys.executable, str(tree_dir / "scripts" / "check"), "--commit", local_sha],
            cwd=tree_dir,
            env=run_env,
            stdin=subprocess.DEVNULL,
            timeout=900,
            check=False,
        )
        return proc.returncode


def _run_from_git_stdin(repo: Path, *, base_override: str | None = None, dry_run: bool = False) -> int:
    """Judge every ref pushed via git pre-push stdin, falling back to snapshot for non-HEAD/dirty trees."""
    raw_lines = [line.strip() for line in sys.stdin.read().splitlines() if line.strip()]
    head_sha = gitio.commit_or_none(repo, "HEAD")
    is_clean = not gitio.git(repo, "status", "--porcelain", check=False).strip()
    if not raw_lines:
        if not head_sha:
            return 0
        if not is_clean:
            return _judge_commit_snapshot(repo, head_sha)
        base = _resolve_base(repo, base_override, head_sha)
        return _run_for_diff(repo, base, head_sha, dry_run=dry_run)

    status = 0
    for line in raw_lines:
        parts = line.split()
        if len(parts) < 2:
            continue
        local_sha = parts[1]
        if set(local_sha) <= {"0"}:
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
        if local_sha == head_sha and is_clean:
            base = _resolve_base(repo, base_override, local_sha)
            if _run_for_diff(repo, base, local_sha, dry_run=dry_run) != 0:
                status = 1
        else:
            if _judge_commit_snapshot(repo, local_sha) != 0:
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
    try:
        if args.from_stdin:
            return _run_from_git_stdin(repo, base_override=args.base, dry_run=args.dry_run)
        head = gitio.resolve_rev(repo, args.head)
        base = _resolve_base(repo, args.base, head)
        return _run_for_diff(repo, base, head, explicit_files=args.files, dry_run=args.dry_run)
    except RuntimeError as exc:
        print(f"pre-push: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
