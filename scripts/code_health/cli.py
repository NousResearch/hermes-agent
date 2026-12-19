"""``python -m scripts.code_health`` / ``scripts/check``: the code-health ratchet."""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from scripts.code_health import basecache, gitio
from scripts.code_health.compare import compare
from scripts.code_health.config import RULES, in_scope, rule_applies
from scripts.code_health.measure import Measurer
from scripts.code_health.report import (
    apply_allows,
    format_findings,
    summarize_tree,
    verdict,
)
from scripts.code_health.ruff_runner import pinned_version, resolve_ruff
from scripts.code_health.ts_measure import resolve_typescript

_FOOTER = """
Each function and file has its own cap: its value on main if it is already over target,
otherwise the target. New code meets the target; existing code may only go down. Fix the code
(the `fix:` line is the repo's remedy); a genuine exception takes a reviewed comment on the line,
`# health: allow <RULE> -- <why>`. Rules and targets: scripts/code_health/config.py.
Reproduce locally: python scripts/check --only health (every lint check: python scripts/check;
on every push: python scripts/check --install-hook pre-push)."""

_SWITCH_FILE = "scripts/code_health/config.py"
_MODES = ("blocking", "advisory", "off")


def parse_switch(text: str) -> str:
    """The module-level ``ENFORCEMENT`` value (plain or annotated assignment; the last one wins,
    as at runtime). Missing, unparseable or unknown is "blocking", so no edit relaxes it by
    accident."""
    try:
        body = ast.parse(text).body
    except SyntaxError:
        return "blocking"
    found = None
    for node in body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == "ENFORCEMENT" for t in targets):
            found = node.value.value if isinstance(node.value, ast.Constant) else None
    return found if isinstance(found, str) and found in _MODES else "blocking"


def enforcement(repo: Path, rev: str) -> str:
    """The master switch as committed on ``rev``; a revision without one is blocking."""
    return parse_switch(gitio.read_file(repo, rev, _SWITCH_FILE) or "")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="code_health", description=__doc__)
    p.add_argument("--base", help="base revision (default: merge-base of HEAD with origin/main)")
    p.add_argument("--head", help="head commit or tree (default: the working tree, untracked included)")
    p.add_argument("--report", action="store_true", help="burn-down summary of the whole head tree")
    p.add_argument("--json", action="store_true", help="machine-readable findings")
    p.add_argument("--print-pins", action="store_true",
                   help="print the pinned ruff requirement (CI installs exactly this)")
    return p


def _resolve_context(
    repo: Path,
    base: str,
    head: str | None,
    *,
    needs_ruff: bool,
    needs_ts: bool,
    needs_env: bool,
    needs_fp: bool,
) -> tuple[list[str], set[str], frozenset[str], Path | None]:
    tasks: dict[str, Callable[[], Any]] = {}
    if needs_ruff:
        tasks["ruff"] = lambda: resolve_ruff(repo)
    if needs_env:
        tasks["env"] = lambda: basecache.known_env_names(repo, base)
    if needs_fp:
        tasks["fp_base"] = lambda: gitio.first_party_names(repo, base)
        tasks["fp_head"] = lambda: gitio.first_party_names(repo, head)
    if needs_ts:
        tasks["ts"] = lambda: resolve_typescript(repo)
    if len(tasks) <= 1:
        done: dict[str, Any] = {k: fn() for k, fn in tasks.items()}
    else:
        with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
            futs = {k: pool.submit(fn) for k, fn in tasks.items()}
            done = {k: fut.result() for k, fut in futs.items()}
    ruff: list[str] = done.get("ruff", [])  # type: ignore[assignment]
    known_env: set[str] = done.get("env", set())  # type: ignore[assignment]
    first_party: frozenset[str] = (
        done["fp_base"] | done["fp_head"]  # type: ignore[operator]
        if "fp_base" in done
        else frozenset()
    )
    ts_dir: Path | None = done.get("ts")  # type: ignore[assignment]
    return ruff, known_env, first_party, ts_dir


def _report(repo: Path, head: str | None) -> int:
    with ThreadPoolExecutor(max_workers=4) as pool:
        f_tracked = pool.submit(gitio.tracked_files, repo, head)
        f_ruff = pool.submit(resolve_ruff, repo)
        f_env = pool.submit(gitio.known_env_names, repo, head)
        f_fp = pool.submit(gitio.first_party_names, repo, head)
        paths = [p for p in f_tracked.result() if in_scope(p)]
        measurer = Measurer(repo, f_ruff.result(), known_env=f_env.result(), first_party=f_fp.result())
    print(summarize_tree(measurer.measure(head, paths)))
    return 0


def _skipped(why: str, as_json: bool) -> None:
    """A run that measured nothing: an empty findings list for --json, the reason for humans."""
    if as_json:
        print("[]")
    print(why, file=sys.stderr if as_json else sys.stdout)


def run(repo: Path, base: str, head: str | None, as_json: bool = False,
        switch_rev: str | None = None) -> int:
    """Judge ``head`` against ``base``; the ENFORCEMENT switch is read from ``switch_rev``
    (default: the base), never from the head under test."""
    started = time.monotonic()
    switch_rev = switch_rev or base
    mode = enforcement(repo, switch_rev)
    if mode == "off":
        _skipped(f"code health: off (ENFORCEMENT in {_SWITCH_FILE} on {switch_rev[:12]})", as_json)
        return 0
    changes = gitio.changed_files(repo, base, head)
    head_paths = sorted({c.new for c in changes if c.new and in_scope(c.new)})
    base_paths = sorted({c.old for c in changes if c.old and in_scope(c.old)})
    if not head_paths:
        _skipped("code health: no measured files changed", as_json)
        return 0
    # Base files are measured too: a deleted .py still needs ruff on the base side.
    all_paths = (*head_paths, *base_paths)
    needs_ruff = any(in_scope(p) == "py" for p in all_paths)
    needs_ts = any(in_scope(p) == "ts" for p in all_paths)
    head_rules = {r.id for r in RULES if any(rule_applies(r, p) for p in head_paths)}
    # Base measurements are cached per base commit (scripts/code_health/basecache.py), so keep
    # known_env and first_party complete whenever base files exist (never poison the cache with
    # empty context or partial rule sets).
    needs_env = "HX002" in head_rules or bool(base_paths)
    needs_fp = "HX018" in head_rules or bool(base_paths)
    ruff, known_env, first_party, ts_dir = _resolve_context(
        repo, base, head,
        needs_ruff=needs_ruff, needs_ts=needs_ts, needs_env=needs_env, needs_fp=needs_fp,
    )
    measurer = Measurer(repo, ruff, known_env=known_env, first_party=first_party, ts_dir=ts_dir)
    if base_paths:
        cache_key = basecache.engine_digest(repo, sorted(first_party))
        base_dir, found, missing = basecache.load_base(repo, base, base_paths, cache_key)
        if missing:
            # Caching enabled -> measure all rules on uncached base files so later runs with
            # wider head_rules reuse complete base hits; uncached runs can still filter.
            base_active = None if base_dir is not None else head_rules
            measured_base, head_m = measurer.measure_pair(
                base, missing, head, head_paths, active_rules=base_active,
            )
            basecache.store_base(base_dir, cache_key, measured_base)
            found.update(measured_base)
        else:
            head_m = measurer.measure(head, head_paths)
            basecache.store_base(base_dir, cache_key, {})
        base_m = {rel: found[rel] for rel in base_paths if rel in found}
    else:
        base_m = {}
        head_m = measurer.measure(head, head_paths)
    findings = compare(base_m, head_m, changes, gitio.module_moves(repo, head, changes))
    apply_allows(findings, head_m)
    blocking, advisory = verdict(findings)
    failed = bool(blocking) and mode == "blocking"
    if as_json:
        print(json.dumps([asdict(f) for f in findings], indent=2))
        return 1 if failed else 0
    body = format_findings(findings)
    if body:
        print(body)
    elapsed = time.monotonic() - started
    print(f"\ncode health: {len(head_paths)} files vs {base[:12]}: {blocking} blocking, "
          f"{advisory} advisory ({elapsed:.1f}s)")
    if blocking:
        print(_FOOTER)
    if blocking and not failed:
        print(f"\nadvisory mode (ENFORCEMENT in {_SWITCH_FILE}): not failing on the above.")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    repo = gitio.repo_root(Path.cwd())
    if args.print_pins:
        print(f"ruff=={pinned_version(repo)}")
        return 0
    try:
        head = gitio.resolve_tree(repo, args.head) if args.head else None
        if args.report:
            return _report(repo, head)
        if args.base:  # CI: the base is the target branch tip, which also holds the switch
            return run(repo, gitio.resolve_rev(repo, args.base), head, as_json=args.json)
        # Locally the base is the merge-base, which lags main; the switch comes from the main tip
        # so a flip on main reaches a branch without a rebase. The head never supplies it.
        tip = gitio.commit_or_none(repo, args.head) if args.head else None
        base = gitio.default_base(repo, tip or "HEAD")
        switch_rev = gitio.commit_or_none(repo, "origin/main") or base
        return run(repo, base, head, as_json=args.json, switch_rev=switch_rev)
    except RuntimeError as exc:
        print(f"code health: {exc}", file=sys.stderr)
        return 2
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        # A measuring tool (npm install of the pinned TypeScript, ...) failed: that is a broken
        # run, not a finding, so it must not exit 1 behind a traceback.
        print(f"code health: measurement tooling failed: {exc}", file=sys.stderr)
        return 2
