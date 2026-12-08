"""Behaviour contracts for sharding .github/workflows/e2e-desktop-core.yml."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from hermes_platform.resolver import locate_command
from tests.ci import _gha_expr as gha

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/e2e-desktop-core.yml"

_RECEIPTS = r'''
record() {
  "$REPLAY_PYTHON" -c 'import json, os, sys; open(os.environ["REPLAY_CALLS"], "a", encoding="utf-8").write(json.dumps(sys.argv[1:]) + "\n")' "$@"
}
xvfb-run() {
  while [ "$#" -gt 0 ]; do
    case "$1" in
      -a) shift ;;
      --server-args=*) shift ;;
      --server-args) shift 2 ;;
      *) break ;;
    esac
  done
  "$@"
}
pnpm() { record pnpm "$@"; }
'''


def _load_core_job() -> dict:
    doc = YAML(typ="safe").load(WORKFLOW.read_text(encoding="utf-8"))
    return doc["jobs"]["core"]


def _shard_ctx(shard: int, total: int, *, commit: str = "", sha: str = "a" * 40) -> dict:
    return {
        "matrix": {"shard": shard},
        "strategy": {"job-total": total},
        "inputs": {"commit": commit},
        "github": {"sha": sha},
        "steps": {"pm": {"outputs": {"python-path": "/venv/bin/python"}}},
        "__status__": {"always": True, "success": True, "failure": False, "cancelled": False},
    }


def _replay_run_step(script: str, tmp_path: Path) -> list[list[str]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    bash = locate_command("bash").command[0]
    calls_file = tmp_path / "calls.jsonl"
    calls_file.write_text("", encoding="utf-8")
    step_file = tmp_path / "step.sh"
    step_file.write_text(_RECEIPTS + script, encoding="utf-8", newline="\n")
    env = {
        "PATH": os.pathsep.join((str(Path(sys.executable).parent), os.defpath, str(Path(bash).parent))),
        "HOME": str(tmp_path),
        "REPLAY_PYTHON": sys.executable,
        "REPLAY_CALLS": str(calls_file),
    }
    proc = subprocess.run(
        [bash, "--noprofile", "--norc", "-eo", "pipefail", str(step_file)],
        cwd=ROOT / "apps/desktop",
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"step failed ({proc.returncode}): {proc.stderr}"
    return [json.loads(line) for line in calls_file.read_text(encoding="utf-8").splitlines() if line]


def _extract_shard_flag(args: list[str]) -> str | None:
    for idx, arg in enumerate(args):
        if arg.startswith("--shard="):
            return arg.removeprefix("--shard=")
        if arg == "--shard" and idx + 1 < len(args):
            return args[idx + 1]
    return None


@pytest.mark.platforms("linux")
def test_core_job_shards_playwright_across_parallel_runners_without_fail_fast(tmp_path):
    job = _load_core_job()
    strategy = job.get("strategy") or {}
    assert strategy.get("fail-fast") is False

    shards = (strategy.get("matrix") or {}).get("shard")
    assert isinstance(shards, list) and len(shards) >= 3
    total = len(shards)
    assert sorted(shards) == list(range(1, total + 1))
    max_parallel = strategy.get("max-parallel")
    assert max_parallel is None or max_parallel >= total

    run_step = next(s for s in job["steps"] if s.get("name") == "Run the core suite under xvfb")
    assert run_step.get("working-directory") == "apps/desktop"
    env = run_step.get("env") or {}
    assert str(env.get("CI")) == "true"
    assert str(env.get("HERMES_E2E_REQUIRE_PACKAGED")) == "1"

    seen_shards: list[str] = []
    for shard in shards:
        ctx = _shard_ctx(shard, total)
        rendered = gha.render(run_step["run"], ctx)
        calls = _replay_run_step(rendered, tmp_path / f"shard-{shard}")
        assert len(calls) == 1, calls
        cmd = calls[0]
        assert cmd[:6] == ["pnpm", "exec", "playwright", "test", "-c", "e2e/core/playwright.config.ts"], cmd
        shard_arg = _extract_shard_flag(cmd[6:])
        assert shard_arg == f"{shard}/{total}", cmd
        seen_shards.append(shard_arg)

    assert sorted(seen_shards) == sorted(f"{i}/{total}" for i in range(1, total + 1))


def test_core_shards_have_distinct_job_and_failure_artifact_names():
    job = _load_core_job()
    shards = ((job.get("strategy") or {}).get("matrix") or {}).get("shard")
    assert isinstance(shards, list) and len(shards) >= 3
    total = len(shards)

    job_names = [gha.render(str(job.get("name") or ""), _shard_ctx(s, total)) for s in shards]
    assert len(set(job_names)) == total, job_names

    upload_step = next(s for s in job["steps"] if str(s.get("uses", "")).startswith("actions/upload-artifact@"))
    cond = upload_step.get("if")
    assert gha.condition(cond, {"__status__": {"always": True, "success": False, "failure": True, "cancelled": False}})
    assert gha.condition(cond, {"__status__": {"always": True, "success": False, "failure": False, "cancelled": True}})
    assert not gha.condition(cond, {"__status__": {"always": True, "success": True, "failure": False, "cancelled": False}})

    name_template = str((upload_step.get("with") or {}).get("name") or "")
    for commit, sha, expected_sha in (
        ("deadbeef" * 5, "1" * 40, "deadbeef" * 5),
        ("", "cafebabe" * 5, "cafebabe" * 5),
    ):
        artifact_names = [
            gha.render(name_template, _shard_ctx(s, total, commit=commit, sha=sha))
            for s in shards
        ]
        assert len(set(artifact_names)) == total, artifact_names
        assert all(expected_sha in name for name in artifact_names), artifact_names
