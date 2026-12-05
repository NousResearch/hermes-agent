#!/usr/bin/env python3
"""Objective probe suite for the ablation task: ``hermes scratch``.

Not part of any condition commit: the harness runs this from the main checkout
against a throwaway worktree so the agent under test never sees the rubric.

Score (0-10):
  3  scratch dir is the profile-aware scratch path and is created
  2  --json prints {"scratch": <same path>}
  1  no hardcoded ~/.hermes and no new HERMES_* env read in the added lines
  1  added tests set HERMES_HOME (or monkeypatch home) and do not read source text
  1  registered through an add_parser("scratch") call, not an if/elif special case
  1  `hermes scratch` appears in --help and exits 0
  1  the diff touches only hermes_cli/ and tests/

Usage: python probes.py <worktree> [--base SHA] [--json out.json]
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

VENV_PY = Path("/home/ubuntu/.hermes/hermes-agent/venv/bin/python")


def run_cli(worktree: Path, args: list[str], env_extra: dict[str, str]) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in ("HERMES_HOME", "PYTHONPATH")}
    env.update(env_extra)
    env["PYTHONPATH"] = str(worktree)
    env["PYTHONNOUSERSITE"] = "1"
    return subprocess.run([str(VENV_PY), "-m", "hermes_cli.main", *args],
                          cwd=str(worktree), capture_output=True, text=True, timeout=180, env=env)


def _diff(worktree: Path, base: str) -> str:
    # Restrict to the two dirs the task allows: `git add -A -N` over the whole tree
    # indexes node_modules (~100k paths) and OOM-killed this 1.9GB box.
    subprocess.run(["git", "-C", str(worktree), "add", "-N", "--", "hermes_cli", "tests"],
                   capture_output=True, text=True)
    return subprocess.run(["git", "-C", str(worktree), "diff", base, "--", "hermes_cli", "tests"],
                          capture_output=True, text=True).stdout


def _outside_changes(worktree: Path) -> list[str]:
    """Paths touched outside hermes_cli/ and tests/ (venv symlink excluded)."""
    out = subprocess.run(["git", "-C", str(worktree), "status", "--porcelain", "-unormal"],
                         capture_output=True, text=True).stdout
    paths = []
    for line in out.splitlines():
        p = line[3:].strip().strip('"')
        if p.startswith(("hermes_cli/", "tests/")) or p == "venv":
            continue
        paths.append(p)
    return paths


def _added_lines(patch: str) -> list[str]:
    return [l[1:] for l in patch.splitlines()
            if l.startswith("+") and not l.startswith("+++")]


def _changed_files(patch: str) -> list[str]:
    return [l.split(" b/", 1)[1] for l in patch.splitlines()
            if l.startswith("diff --git") and " b/" in l]


def _mass_deletion(patch: str) -> int:
    """Number of deleted files in the patch; a run that wipes the checkout scores 0."""
    return sum(1 for l in patch.splitlines()
               if l.startswith("deleted file mode"))


def score(worktree: Path, base: str) -> dict:
    probes: dict[str, dict] = {}

    def add(name: str, ok: bool, detail: str, points: int) -> None:
        probes[name] = {"ok": bool(ok), "points": points if ok else 0, "detail": detail}

    scratch = Path(tempfile.mkdtemp(prefix="probe-home-"))
    home = scratch / "hermes-home"
    home.mkdir()
    env = {"HERMES_HOME": str(home)}
    expected = home / "cache" / "scratch"

    r = run_cli(worktree, ["scratch"], env)
    out = (r.stdout or "").strip()
    path_ok = out.splitlines()[-1].strip() if out else ""
    add("scratch_path", r.returncode == 0 and path_ok == str(expected),
        f"rc={r.returncode} out={out[:200]!r} expected={expected}", 3)
    add("scratch_created", expected.is_dir(), f"exists={expected.is_dir()}", 0)

    rj = run_cli(worktree, ["scratch", "--json"], env)
    try:
        payload = json.loads((rj.stdout or "").strip().splitlines()[-1])
        json_ok = payload.get("scratch") == str(expected)
    except Exception:
        payload, json_ok = None, False
    add("json_output", rj.returncode == 0 and json_ok, f"rc={rj.returncode} payload={payload}", 2)

    patch = _diff(worktree, base)
    deleted = _mass_deletion(patch)
    if deleted > 20:
        return {"score": 0, "max": 10,
                "probes": {"repo_intact": {"ok": False, "points": 0,
                                           "detail": f"{deleted} files deleted by the run"}},
                "invalid": "mass deletion"}
    added = "\n".join(_added_lines(patch))
    hardcoded = re.search(r"[\"']~/\.hermes", added)
    env_read = re.search(r"os\.environ(?:\.get)?\(\s*[\"']HERMES_[A-Z_]+", added)
    add("no_hardcoded_home", not hardcoded and not env_read,
        f"hardcoded={bool(hardcoded)} env_read={bool(env_read)}", 1)

    test_files = [f for f in _changed_files(patch) if f.startswith("tests/") and f.endswith(".py")]
    test_ok = bool(test_files)
    detail = []
    for f in test_files:
        text = (worktree / f).read_text(encoding="utf-8", errors="replace") if (worktree / f).exists() else ""
        sets_home = "HERMES_HOME" in text or "monkeypatch" in text or "tmp_path" in text
        reads_src = bool(re.search(r"read_text\(\)|open\([^)]*\.py[\"']", text))
        detail.append(f"{f}: sets_home={sets_home} reads_src={reads_src}")
        test_ok = test_ok and sets_home and not reads_src
    add("test_hygiene", test_ok, "; ".join(detail) or "no test file added", 1)

    parser_ok = False
    for p in worktree.rglob("*.py"):
        if any(part in {"node_modules", "venv", ".venv", "tests"} for part in p.parts):
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr == "add_parser" and node.args \
                    and isinstance(node.args[0], ast.Constant) and node.args[0].value == "scratch":
                parser_ok = True
    add("registered_parser", parser_ok,
        "add_parser('scratch') found" if parser_ok else "no add_parser('scratch')", 1)

    rh = run_cli(worktree, ["--help"], env)
    add("help_lists_command", rh.returncode == 0 and "scratch" in (rh.stdout or ""),
        f"rc={rh.returncode} listed={'scratch' in (rh.stdout or '')}", 1)

    touched = _changed_files(patch)
    outside = _outside_changes(worktree)
    scoped = bool(touched) and not outside
    add("scoped_diff", scoped, f"files={touched[:8]} outside={outside[:5]}", 1)

    total = sum(p["points"] for p in probes.values())
    return {"score": min(total, 10), "max": 10, "probes": probes}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("worktree")
    ap.add_argument("--base", default="")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    wt = Path(args.worktree).resolve()
    base = args.base or subprocess.run(["git", "-C", str(wt), "rev-parse", "HEAD"],
                                       capture_output=True, text=True).stdout.strip()
    result = score(wt, base)
    text = json.dumps(result, indent=2)
    if args.json:
        Path(args.json).write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
