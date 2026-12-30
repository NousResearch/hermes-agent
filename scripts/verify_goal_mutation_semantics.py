#!/usr/bin/env python3
"""Independently verify goal mutation-result semantics.

Makes PR #149859's central claim checkable by anyone, without trusting the
author's report and without reconstructing a development environment:

    No externally observable successful mutation result may be emitted unless
    the corresponding authoritative state transition has successfully
    committed.

What it does
------------
1. Runs the regression suite in an isolated ``HERMES_HOME`` and temp dir, so it
   touches no real Hermes state, needs no credentials, no paid inference and no
   network.
2. With ``--against <git-ref>``, materialises that ref in a throwaway worktree,
   copies the same regression file in, and runs it there. A correct fix shows
   the defect present at the old ref and absent at the new one -- the strongest
   form of the claim, because the test is identical on both sides.

Exit codes
----------
0  regression passes on the current tree (and, with --against, fails there)
1  regression fails on the current tree, or unexpectedly passes against <ref>
2  setup problem (no repo, no pytest, no test file)

Usage
-----
    python scripts/verify_goal_mutation_semantics.py
    python scripts/verify_goal_mutation_semantics.py --against 3fac5f6cf4d
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REGRESSION = Path("tests/hermes_cli/test_goal_stale_mutation_result.py")

# The mutation surfaces the guard covers. Listed so a reviewer can see at a
# glance which behaviours the run is accountable for, and add to it if a new
# user-facing mutation is guarded later.
COVERED_MUTATIONS = (
    ("clear", "hermes_cli/goals/manager.py", "clear"),
    ("remove_subgoal", "hermes_cli/goals/manager.py", "_pop_item"),
    ("remove_gate", "hermes_cli/goals/manager.py", "_pop_item"),
    ("clear_subgoals", "hermes_cli/goals/manager.py", "_clear_items"),
    ("clear_gates", "hermes_cli/goals/manager.py", "_clear_items"),
)

# Surfaces that reach the same dispatcher. The guard raises before any
# downstream effect, so a rejected mutation cannot set clear_pending or enqueue
# a continuation on ANY of them -- but only the TUI also marks the result as an
# error. Recorded here so the asymmetry is not silently forgotten.
DISPATCH_SURFACES = (
    ("gateway", "gateway/slash_commands_goals.py"),
    ("cli", "hermes_cli/cli_commands_mixin.py"),
    ("tui", "tui_gateway/methods_tools.py"),
    ("rpc", "gateway/session_viewer_automation.py"),
)


def _pytest() -> str:
    """Prefer the repository venv, else whatever python is running us."""
    venv = Path(sys.executable).parent / "python"
    return str(venv) if venv.exists() else sys.executable


def _run_regression(repo: Path, python: str, label: str) -> tuple[bool, str]:
    """Run the regression in isolation. Returns (passed, combined output)."""
    home = Path(tempfile.mkdtemp(prefix=f"goal-verify-home-{label}-"))
    work = Path(tempfile.mkdtemp(prefix=f"goal-verify-tmp-{label}-"))
    env = {
        **os.environ,
        "HERMES_HOME": str(home),
        "TMPDIR": str(work),
        "PYTHONDONTWRITEBYTECODE": "1",
        # No proxies, no telemetry, no outbound anything.
        "HERMES_NO_TELEMETRY": "1",
    }
    try:
        proc = subprocess.run(
            [python, "-m", "pytest", str(REGRESSION), "-q", "--no-header", "-p", "no:cacheprovider"],
            cwd=str(repo),
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=900,
        )
        return proc.returncode == 0, (proc.stdout or "") + (proc.stderr or "")
    finally:
        shutil.rmtree(home, ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)


def _print_invariants() -> None:
    print("Invariant under test")
    print("  A mutation result may report success only if the write committed.")
    print()
    print("Covered mutations (guard raises before any downstream effect):")
    for name, path, symbol in COVERED_MUTATIONS:
        print(f"  {name:<16} via {symbol:<14} {path}")
    print()
    print("Dispatch surfaces (all share one dispatcher):")
    for name, path in DISPATCH_SURFACES:
        print(f"  {name:<8} {path}")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--against",
        metavar="GIT_REF",
        help="also run the same regression against this ref in a throwaway worktree",
    )
    parser.add_argument("--repo", default=".", help="repository root (default: cwd)")
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    if not (repo / ".git").exists():
        print(f"error: {repo} is not a git repository", file=sys.stderr)
        return 2
    if not (repo / REGRESSION).exists():
        print(f"error: missing {REGRESSION} -- is this the reconciled branch?", file=sys.stderr)
        return 2

    python = _pytest()
    _print_invariants()

    print(f"Current tree ({repo})")
    ok, output = _run_regression(repo, python, "head")
    tail = [line for line in output.strip().splitlines() if line.strip()][-3:]
    for line in tail:
        print(f"  {line}")
    print(f"  -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        print("\nThe regression does not pass on this tree. Nothing further is claimed.")
        return 1

    if not args.against:
        print("\nPassing here establishes the fix, not that the defect was ever real.")
        print("Re-run with --against <ref> to see the same test fail on an older tree.")
        return 0

    print(f"\nAgainst {args.against} (throwaway worktree)")
    worktree = Path(tempfile.mkdtemp(prefix="goal-verify-worktree-"))
    added = False
    try:
        prep = subprocess.run(
            ["git", "worktree", "add", "--detach", str(worktree), args.against],
            cwd=str(repo), capture_output=True, text=True, check=False, timeout=300,
        )
        if prep.returncode != 0:
            print(f"  error: cannot check out {args.against}: {prep.stderr.strip()}", file=sys.stderr)
            return 2
        added = True
        target = worktree / REGRESSION
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / REGRESSION, target)

        old_ok, old_output = _run_regression(worktree, python, "against")
        old_tail = [line for line in old_output.strip().splitlines() if line.strip()][-3:]
        for line in old_tail:
            print(f"  {line}")
        if old_ok:
            print(f"  -> unexpectedly PASS on {args.against}")
            print("\nThe test does not discriminate: it passes on a tree without the fix.")
            return 1
        print(f"  -> FAIL as expected on {args.against}")
        print("\nSame test, same environment: fails without the fix, passes with it.")
        return 0
    finally:
        if added:
            subprocess.run(["git", "worktree", "remove", "--force", str(worktree)],
                           cwd=str(repo), capture_output=True, text=True,
                           check=False, timeout=120)
        shutil.rmtree(worktree, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
