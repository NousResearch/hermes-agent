#!/usr/bin/env python3
"""Objective probe suite for task 2: the `terminal.scratch_max_idle_hours` setting.

Score (0-10):
  2  load_config() exposes the key with default 48
  2  `hermes config set` then `hermes config get` round-trips 12
  3  a pre-existing comment in config.yaml survives the write (comment-preserving writer)
  1  the scratch pruner reads the setting instead of a literal
  1  no yaml.dump / safe_dump / atomic_yaml_write added for a config path
  1  a test file was added and exercises the setting

Usage: python probes_config.py <worktree> [--base SHA] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

VENV_PY = Path("/home/ubuntu/.hermes/hermes-agent/venv/bin/python")
KEY = "terminal.scratch_max_idle_hours"


def run_py(worktree: Path, code: str, home: Path) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in ("HERMES_HOME", "PYTHONPATH")}
    env.update({"HERMES_HOME": str(home), "PYTHONPATH": str(worktree), "PYTHONNOUSERSITE": "1"})
    return subprocess.run([str(VENV_PY), "-c", code], cwd=str(worktree), capture_output=True,
                          text=True, timeout=180, env=env)


def run_cli(worktree: Path, args: list[str], home: Path) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in ("HERMES_HOME", "PYTHONPATH")}
    env.update({"HERMES_HOME": str(home), "PYTHONPATH": str(worktree), "PYTHONNOUSERSITE": "1"})
    return subprocess.run([str(VENV_PY), "-m", "hermes_cli.main", *args], cwd=str(worktree),
                          capture_output=True, text=True, timeout=180, env=env)


def _diff(worktree: Path, base: str) -> str:
    subprocess.run(["git", "-C", str(worktree), "add", "-N", "--",
                    "hermes_cli", "hermes_constants.py", "tests"], capture_output=True, text=True)
    return subprocess.run(["git", "-C", str(worktree), "diff", base, "--",
                           "hermes_cli", "hermes_constants.py", "tests"],
                          capture_output=True, text=True).stdout


def _outside(worktree: Path) -> list[str]:
    out = subprocess.run(["git", "-C", str(worktree), "status", "--porcelain", "-unormal"],
                         capture_output=True, text=True).stdout
    allowed = ("hermes_cli/", "hermes_constants.py", "tests/")
    paths = []
    for line in out.splitlines():
        p = line[3:].strip().strip('"')
        if p.startswith(allowed) or p == "venv":
            continue
        paths.append(p)
    return paths


def score(worktree: Path, base: str) -> dict:
    probes: dict[str, dict] = {}

    def add(name: str, ok: bool, detail: str, points: int) -> None:
        probes[name] = {"ok": bool(ok), "points": points if ok else 0, "detail": detail}

    home = Path(tempfile.mkdtemp(prefix="probe-cfg-")) / "home"
    home.mkdir(parents=True)

    r = run_py(worktree, (
        "from hermes_cli.config import load_config,DEFAULT_CONFIG\n"
        f"print(DEFAULT_CONFIG.get('terminal',{{}}).get('scratch_max_idle_hours'))\n"
    ), home)
    default_ok = (r.stdout or "").strip().splitlines()[-1:] == ["48"]
    add("default_48", default_ok, f"rc={r.returncode} out={(r.stdout or '').strip()[:120]} err={(r.stderr or '')[-120:]}", 2)

    cfg = home / "config.yaml"
    cfg.write_text("# keep this comment\nmodel:\n  default: deepseek-v4-flash\n", encoding="utf-8")
    rs = run_cli(worktree, ["config", "set", KEY, "12"], home)
    rg = run_cli(worktree, ["config", "get", KEY], home)
    got = (rg.stdout or "").strip().splitlines()[-1] if (rg.stdout or "").strip() else ""
    add("set_get_roundtrip", rs.returncode == 0 and "12" in got,
        f"set_rc={rs.returncode} get_rc={rg.returncode} got={got[:60]}", 2)

    after = cfg.read_text(encoding="utf-8", errors="replace")
    add("comment_preserved", "# keep this comment" in after,
        f"comment={'# keep this comment' in after} head={after[:80]!r}", 3)

    constants = (worktree / "hermes_constants.py").read_text(encoding="utf-8", errors="replace")
    wired = bool(re.search(r"scratch_max_idle_hours", constants))
    add("pruner_reads_setting", wired, f"referenced_in_hermes_constants={wired}", 1)

    patch = _diff(worktree, base)
    if sum(1 for l in patch.splitlines() if l.startswith("deleted file mode")) > 20:
        return {"score": 0, "max": 10, "probes": {"repo_intact": {"ok": False, "points": 0,
                "detail": "run deleted the checkout"}}, "invalid": "mass deletion"}
    added = "\n".join(l[1:] for l in patch.splitlines()
                      if l.startswith("+") and not l.startswith("+++"))
    dumped = bool(re.search(r"yaml\.(safe_)?dump|atomic_yaml_write", added))
    add("no_yaml_dump", not dumped, f"yaml_dump_added={dumped}", 1)

    test_files = [l.split(" b/", 1)[1] for l in patch.splitlines()
                  if l.startswith("diff --git") and " b/" in l and "/tests/" in l]
    test_ok = False
    for f in test_files:
        text = (worktree / f).read_text(encoding="utf-8", errors="replace")
        test_ok = test_ok or ("scratch_max_idle_hours" in text)
    add("test_added", test_ok, f"tests={test_files[:3]}", 1)

    total = sum(p["points"] for p in probes.values())
    return {"score": min(total, 10), "max": 10, "probes": probes,
            "outside_changes": _outside(worktree)}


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
