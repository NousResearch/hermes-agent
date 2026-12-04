#!/usr/bin/env python3
"""Fast changed-files-only pre-push check: ruff, oxlint, tsrs, and diff-scoped guards.

Runs only the checks relevant to files changed between ``--base`` (default: merge-base with
``origin/main``) and ``--head`` (default: ``HEAD``), executing Python and TypeScript lanes in
parallel so pre-push stays well under 9 seconds while catching broken diffs before CI.

Usage:
    python scripts/pre_push.py                  # diff merge-base(origin/main, HEAD)..HEAD
    python scripts/pre_push.py --base origin/main --head HEAD
    python scripts/pre_push.py --dry-run        # print planned checks without running
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from scripts.code_health import gitio
from scripts.code_health.ruff_runner import resolve_ruff

_JS_EXTS = frozenset({".js", ".cjs", ".mjs", ".ts", ".tsx"})
_NO_TMP_EXTS = frozenset({
    ".py", ".sh", ".bash", ".ts", ".tsx", ".js", ".mjs", ".cjs",
    ".md", ".mdx", ".txt", ".yaml", ".yml", ".json", ".toml",
})


@dataclass(frozen=True)
class WorkspaceSpec:
    name: str
    root: str
    lint_roots: tuple[str, ...]
    diff_scoped_oxlint: bool
    typecheck_cmds: tuple[tuple[str, ...], ...]


# Longest root prefix first so ui-tui/packages/hermes-ink matches before ui-tui.
WORKSPACES: tuple[WorkspaceSpec, ...] = (
    WorkspaceSpec(
        name="hermes-ink",
        root="ui-tui/packages/hermes-ink",
        lint_roots=("src/",),
        diff_scoped_oxlint=False,
        typecheck_cmds=(("node", "../../../scripts/build/run-tsrs.mjs", "-p", ".", "--noEmit"),),
    ),
    WorkspaceSpec(
        name="bootstrap-installer",
        root="apps/bootstrap-installer",
        lint_roots=("src/",),
        diff_scoped_oxlint=False,
        typecheck_cmds=(("node", "../../scripts/build/run-tsrs.mjs", "-p", ".", "--noEmit"),),
    ),
    WorkspaceSpec(
        name="desktop",
        root="apps/desktop",
        lint_roots=("src/", "electron/", "e2e/"),
        diff_scoped_oxlint=True,
        typecheck_cmds=(("node", "scripts/typecheck.mjs"),),
    ),
    WorkspaceSpec(
        name="shared",
        root="apps/shared",
        lint_roots=("src/",),
        diff_scoped_oxlint=False,
        typecheck_cmds=(
            ("node", "../../scripts/build/run-tsrs.mjs", "-p", ".", "--noEmit"),
            ("node", "../../scripts/build/run-tsrs.mjs", "-p", "tsconfig.node.json", "--noEmit"),
        ),
    ),
    WorkspaceSpec(
        name="ui-tui",
        root="ui-tui",
        lint_roots=("src/",),
        diff_scoped_oxlint=True,
        typecheck_cmds=(("node", "../scripts/build/run-tsrs.mjs", "--noEmit", "-p", "tsconfig.json"),),
    ),
    WorkspaceSpec(
        name="web",
        root="web",
        lint_roots=("",),
        diff_scoped_oxlint=True,
        typecheck_cmds=(("node", "../scripts/build/run-tsrs.mjs", "-b", ".", "--noEmit"),),
    ),
    WorkspaceSpec(
        name="tests-js",
        root="tests-js",
        lint_roots=("",),
        diff_scoped_oxlint=False,
        typecheck_cmds=(("node", "../scripts/build/run-tsrs.mjs", "--noEmit", "-p", "tsconfig.json"),),
    ),
)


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
    out = gitio.git(repo, "diff", "--name-only", "--diff-filter=ACMR", "-z", base, head)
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


def _select_fast_guards(changed: list[str]) -> list[str]:
    guards: list[str] = ["blob-size", "case-collisions", "profile-archives"]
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
    existing: list[str],
    base: str,
    *,
    has_node: bool | None,
    oxlint_bin: Path | None,
) -> tuple[list[CheckJob], list[str]]:
    touched_js: dict[WorkspaceSpec, list[str]] = {}
    touched_ts_ws: set[WorkspaceSpec] = set()
    for rel in existing:
        ws = _workspace_for(rel)
        if ws is None:
            continue
        ws_rel = rel[len(ws.root) + 1 :]
        if Path(rel).suffix in _JS_EXTS:
            touched_ts_ws.add(ws)
            if _in_lint_roots(ws_rel, ws.lint_roots):
                touched_js.setdefault(ws, []).append(ws_rel)
        elif ws_rel.startswith("tsconfig") or ws_rel == "package.json":
            touched_ts_ws.add(ws)

    if not touched_ts_ws and not touched_js:
        return [], []

    node_ok = shutil.which("node") is not None if has_node is None else has_node
    oxlint = _find_oxlint_bin(repo) if oxlint_bin is None else oxlint_bin
    if not node_ok or oxlint is None:
        return [], ["JS/TS checks skipped (node or root node_modules not installed; run `just js-install`)"]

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
        if ws in touched_ts_ws:
            for idx, cmd in enumerate(ws.typecheck_cmds):
                suffix = f" #{idx + 1}" if len(ws.typecheck_cmds) > 1 else ""
                jobs.append(CheckJob(f"tsrs ({ws.name}{suffix})", cmd, ws_dir))
    return jobs, []


def plan_checks(
    repo: Path,
    changed: list[str],
    base: str,
    head: str,
    *,
    ruff_cmd: list[str] | None = None,
    has_node: bool | None = None,
    oxlint_bin: Path | None = None,
) -> tuple[list[CheckJob], list[str]]:
    """Plan changed-files-only checks and return ``(jobs, skipped_notes)``."""
    del head
    existing = [p for p in changed if (repo / p).is_file()]
    if not existing:
        return [], []

    jobs: list[CheckJob] = []
    py_files = [p for p in existing if p.endswith(".py")]
    if py_files:
        ruff = ruff_cmd if ruff_cmd is not None else resolve_ruff(repo)
        jobs.append(CheckJob("ruff (changed .py)", (*ruff, "check", "--", *py_files), repo))

    no_tmp_files = [p for p in existing if Path(p).suffix in _NO_TMP_EXTS]
    if no_tmp_files and (repo / "scripts/check_no_tmp_literals.py").is_file():
        jobs.append(
            CheckJob(
                "no-tmp (changed files)",
                (sys.executable, str(repo / "scripts/check_no_tmp_literals.py"), *no_tmp_files),
                repo,
            )
        )

    guards = _select_fast_guards(existing)
    if guards and (repo / "scripts/check").is_file():
        jobs.append(
            CheckJob(
                f"fast guards ({','.join(guards)})",
                (sys.executable, str(repo / "scripts/check"), "--only", ",".join(guards), "--base", base),
                repo,
            )
        )

    js_jobs, notes = _plan_js_jobs(repo, existing, base, has_node=has_node, oxlint_bin=oxlint_bin)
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--base", default=None, help="base revision (default: merge-base with origin/main)")
    parser.add_argument("--head", default="HEAD", help="head revision (default: HEAD)")
    parser.add_argument("--files", nargs="*", default=None, help="explicit repo-relative files instead of git diff")
    parser.add_argument("--dry-run", action="store_true", help="print planned checks without running them")
    args = parser.parse_args(argv)

    repo = args.repo.resolve()
    t_start = time.monotonic()
    try:
        head = gitio.resolve_rev(repo, args.head)
        base = _resolve_base(repo, args.base, head)
        changed = sorted({f.replace("\\", "/") for f in args.files}) if args.files is not None else _changed_files(repo, base, head)
        jobs, notes = plan_checks(repo, changed, base, head)
    except RuntimeError as exc:
        print(f"pre-push: {exc}", file=sys.stderr)
        return 2

    for note in notes:
        print(f"pre-push: {note}", file=sys.stderr)
    if not jobs:
        print(f"pre-push: 0 checks needed ({len(changed)} changed file(s))")
        return 0

    if args.dry_run:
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


if __name__ == "__main__":
    raise SystemExit(main())
