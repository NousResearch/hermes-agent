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


def _shard_ctx(shard: int, total: int, *, commit: str = "", sha: str = "a" * 40, specs: str = "",
               selected: str = "") -> dict:
    return {
        "matrix": {"shard": shard},
        "strategy": {"job-total": total},
        "inputs": {"commit": commit, "specs": specs, "app_run_id": ""},
        "github": {"sha": sha},
        "steps": {"pm": {"outputs": {"python-path": "/venv/bin/python"}}, "specs": {"outputs": {"list": selected}},
                  "run": {"outputs": {}}},
        "__status__": {"always": True, "success": True, "failure": False, "cancelled": False},
    }


def _replay(step: dict, ctx: dict, tmp_path: Path) -> tuple[list[list[str]], dict[str, str]]:
    """Run a step's real script with pnpm recorded; return (pnpm calls, its GITHUB_OUTPUT)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    bash = locate_command("bash").command[0]
    calls_file = tmp_path / "calls.jsonl"
    calls_file.write_text("", encoding="utf-8")
    output_file = tmp_path / "output"
    output_file.write_text("", encoding="utf-8")
    step_file = tmp_path / "step.sh"
    step_file.write_text(_RECEIPTS + gha.render(step["run"], ctx), encoding="utf-8", newline="\n")
    env = {
        "PATH": os.pathsep.join((str(Path(sys.executable).parent), os.defpath, str(Path(bash).parent))),
        "HOME": str(tmp_path),
        "REPLAY_PYTHON": sys.executable,
        "REPLAY_CALLS": str(calls_file),
        "GITHUB_OUTPUT": str(output_file),
        **{k: gha.to_string(gha.render(v, ctx)) for k, v in (step.get("env") or {}).items()},
    }
    proc = subprocess.run(
        [bash, "--noprofile", "--norc", "-eo", "pipefail", str(step_file)],
        cwd=ROOT / step.get("working-directory", "."),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"step failed ({proc.returncode}): {proc.stderr}"
    calls = [json.loads(line) for line in calls_file.read_text(encoding="utf-8").splitlines() if line]
    outputs = dict(line.split("=", 1) for line in output_file.read_text(encoding="utf-8").splitlines() if line)
    return calls, outputs


def _step(job: dict, name: str) -> dict:
    return next(s for s in job["steps"] if s.get("name") == name)


def _shards(job: dict, specs: str = "") -> list[int]:
    return gha.render(job["strategy"]["matrix"]["shard"], {"inputs": {"specs": specs}})


def _playwright_specs(job: dict, ctx: dict, tmp_path: Path) -> list[str]:
    _calls, outputs = _replay(_step(job, "Select this shard's specs"), ctx, tmp_path / "select")
    ctx["steps"]["specs"]["outputs"]["list"] = outputs["list"]
    calls, _ = _replay(_step(job, "Run the core suite under xvfb"), ctx, tmp_path / "run")
    assert len(calls) == 1, calls
    cmd = calls[0]
    assert cmd[:6] == ["pnpm", "exec", "playwright", "test", "-c", "e2e/core/playwright.config.ts"], cmd
    # Reporter and quarantine flags do not select files. A second --shard would
    # partition the already-balanced list again and silently lose specs.
    args = iter(cmd[6:])
    specs = []
    for arg in args:
        if arg == "--grep-invert":
            assert next(args, None), cmd
        elif not arg.startswith("--reporter="):
            assert arg.endswith(".spec.ts"), cmd
            specs.append(arg)
    assert specs, cmd
    return specs


@pytest.mark.platforms("linux")
def test_every_core_spec_runs_in_exactly_one_parallel_shard(tmp_path):
    job = _load_core_job()
    assert job["strategy"].get("fail-fast") is False
    shards = _shards(job)
    total = len(shards)
    assert total >= 3 and shards == list(range(1, total + 1))
    run_step = _step(job, "Run the core suite under xvfb")
    assert run_step.get("working-directory") == "apps/desktop"
    env = run_step.get("env") or {}
    assert str(env.get("CI")) == "true"
    assert str(env.get("HERMES_E2E_REQUIRE_PACKAGED")) == "1"

    ran: list[str] = []
    for shard in shards:
        ran += _playwright_specs(job, _shard_ctx(shard, total), tmp_path / f"shard-{shard}")

    suite = sorted(p.relative_to(ROOT / "apps/desktop").as_posix()
                   for p in (ROOT / "apps/desktop/e2e/core").glob("*.spec.ts"))
    assert sorted(ran) == suite


@pytest.mark.platforms("linux")
def test_a_dispatch_with_specs_runs_only_those_in_one_shard(tmp_path):
    job = _load_core_job()
    wanted = "e2e/core/no-idle-reap.spec.ts e2e/core/boot-lifecycle.spec.ts"
    assert _shards(job, wanted) == [1]

    ran = _playwright_specs(job, _shard_ctx(1, 1, specs=wanted), tmp_path)

    assert ran == wanted.split()


def test_core_shards_have_distinct_job_and_failure_artifact_names():
    job = _load_core_job()
    shards = _shards(job)
    total = len(shards)

    job_names = [gha.render(str(job.get("name") or ""), _shard_ctx(s, total)) for s in shards]
    assert len(set(job_names)) == total, job_names

    upload_step = _step(job, "Upload failure artifacts")
    cond = upload_step.get("if")
    status = {"always": True, "success": False, "failure": True, "cancelled": False}
    assert gha.condition(cond, {**_shard_ctx(1, total), "__status__": status})
    assert gha.condition(cond, {**_shard_ctx(1, total), "__status__": {**status, "failure": False, "cancelled": True}})
    green = _shard_ctx(1, total)
    assert not gha.condition(cond, green)
    # A spec that failed once and passed re-run alone keeps its first attempt's traces.
    green["steps"]["run"]["outputs"]["flaky"] = "true"
    assert gha.condition(cond, green)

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
