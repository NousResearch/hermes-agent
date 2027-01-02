"""Behaviour contracts for sharding .github/workflows/e2e-desktop-core.yml."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from hermes_platform.resolver import locate_command
from scripts.ci import playwright_shards
from scripts.ci.desktop_core_deflake import MAX_CORE_E2E_DEFLAKE_SPECS
from tests.ci import _gha_expr as gha

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/e2e-desktop-core.yml"
DEFLAKE_RUN_STEP = "Stress-run touched core specs under xvfb (--repeat-each=5)"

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


def _load_deflake_job() -> dict:
    doc = YAML(typ="safe").load(WORKFLOW.read_text(encoding="utf-8"))
    return doc["jobs"]["deflake"]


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


def _replay(
    step: dict,
    ctx: dict,
    tmp_path: Path,
    *,
    expect_success: bool = True,
    root: Path = ROOT,
) -> tuple[list[list[str]], dict[str, str], str]:
    """Replay a workflow step and collect pnpm calls, Actions outputs and diagnostics."""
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
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
        **{k: gha.to_string(gha.render(v, ctx)) for k, v in (step.get("env") or {}).items()},
    }
    proc = subprocess.run(
        [bash, "--noprofile", "--norc", "-eo", "pipefail", str(step_file)],
        cwd=root / step.get("working-directory", "."),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if expect_success:
        assert proc.returncode == 0, f"step failed ({proc.returncode}): {proc.stderr}"
    else:
        assert proc.returncode != 0, "step unexpectedly succeeded"
    calls = [json.loads(line) for line in calls_file.read_text(encoding="utf-8").splitlines() if line]
    outputs = dict(line.split("=", 1) for line in output_file.read_text(encoding="utf-8").splitlines() if line)
    return calls, outputs, proc.stdout + proc.stderr


def _playwright_selects(args: list[str], desktop: Path) -> set[str]:
    """The core specs under ``desktop`` that ``playwright test <args>`` runs (Playwright 1.65).

    The CLI turns each positional argument into a file filter with ``forceRegExp``
    (playwright/lib/common/index.js): ``/body/flags`` is that regex, anything else is
    ``new RegExp(arg, "gi")``; either is searched in the spec's absolute path.
    """
    filters = []
    for arg in args:
        # JavaScript's dot also excludes the Unicode line and paragraph separators.
        literal = re.fullmatch(r"/([^\r\n\u2028\u2029]*)/([gi]*)", arg)
        if literal:
            filters.append(re.compile(literal[1], re.IGNORECASE if "i" in literal[2] else 0))
        else:
            filters.append(re.compile(arg, re.IGNORECASE))
    return {
        spec.relative_to(desktop).as_posix()
        for spec in (desktop / "e2e/core").glob("*.spec.ts")
        if any(f.search(spec.resolve().as_posix()) for f in filters)
    }


def _step(job: dict, name: str) -> dict:
    return next(s for s in job["steps"] if s.get("name") == name)


def _shards(job: dict, specs: str = "") -> list[int]:
    return gha.render(job["strategy"]["matrix"]["shard"], {"inputs": {"specs": specs}})


def _playwright_specs(job: dict, ctx: dict, tmp_path: Path) -> list[str]:
    _calls, outputs, _ = _replay(_step(job, "Select this shard's specs"), ctx, tmp_path / "select")
    ctx["steps"]["specs"]["outputs"]["list"] = outputs["list"]
    calls, _, _ = _replay(_step(job, "Run the core suite under xvfb"), ctx, tmp_path / "run")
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

    ctx = _shard_ctx(1, 1, specs=wanted)
    ctx["github"]["event_name"] = "workflow_dispatch"
    # Direct dispatch has no run_core input. A saved build still runs the dispatched ref's tests.
    ctx["inputs"].update(app_run_id="123", commit="older-build")
    assert gha.condition(job.get("if"), ctx)
    assert not gha.condition(_load_deflake_job().get("if"), ctx)
    assert gha.render(job["steps"][0]["with"]["ref"], ctx) == ""
    ran = _playwright_specs(job, ctx, tmp_path)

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


def test_deflake_timeout_fits_five_passes_of_the_slowest_allowed_selection():
    weights = json.loads(playwright_shards.WEIGHTS.read_text(encoding="utf-8"))
    measured = sorted((weights[s] for s in playwright_shards.specs() if s in weights), reverse=True)
    assert len(measured) >= MAX_CORE_E2E_DEFLAKE_SPECS
    test_seconds = 5 * sum(measured[:MAX_CORE_E2E_DEFLAKE_SPECS])
    # The job clock also covers dependency setup, packaging and artifact upload.
    assert _load_deflake_job()["timeout-minutes"] * 60 >= test_seconds + 10 * 60


def _fresh_build(job: dict) -> list[dict]:
    """Compare the steps a fresh build actually runs, not the saved-app and archive paths."""
    ctx = _shard_ctx(1, 1, commit="deadbeef" * 5)
    ctx["env"] = {k: gha.render(v, ctx) for k, v in job.get("env", {}).items()}
    package = _step(job, "Package the desktop app (electron-builder --dir)")
    steps = []
    for step in job["steps"][:job["steps"].index(package) + 1]:
        if gha.condition(step.get("if"), ctx):
            active = {k: v for k, v in step.items() if k != "if"}
            active["with"] = {k: gha.render(v, ctx) for k, v in step.get("with", {}).items()}
            steps.append(active)
    return steps


@pytest.mark.platforms("linux")
def test_deflake_job_matches_core_setup_runs_repeat_each_with_zero_retries_and_uploads_artifacts(tmp_path):
    core_job = _load_core_job()
    deflake_job = _load_deflake_job()

    assert gha.condition(core_job.get("if"), {"inputs": {"run_core": True}})
    assert not gha.condition(core_job.get("if"), {"inputs": {"run_core": False}})
    assert gha.condition(deflake_job.get("if"), {"inputs": {"deflake_specs": '["apps/desktop/e2e/core/boot-lifecycle.spec.ts"]'}})
    assert not gha.condition(deflake_job.get("if"), {"inputs": {"deflake_specs": ""}})

    assert _fresh_build(deflake_job) == _fresh_build(core_job)
    run_step = _step(deflake_job, DEFLAKE_RUN_STEP)
    assert run_step.get("working-directory") == "apps/desktop"
    env = run_step.get("env") or {}
    assert str(env.get("CI")) == "true"
    assert str(env.get("HERMES_E2E_REQUIRE_PACKAGED")) == "1"

    specs_json = json.dumps([
        "apps/desktop/e2e/core/boot-lifecycle.spec.ts",
        "apps/desktop/e2e/core/no-idle-reap.spec.ts",
    ])
    ctx = {
        "inputs": {"commit": "", "deflake_specs": specs_json},
        "github": {"sha": "b" * 40},
        "steps": {"pm": {"outputs": {"python-path": "/venv/bin/python"}}},
        "__status__": {"always": True, "success": True, "failure": False, "cancelled": False},
    }
    summary = tmp_path / "valid" / "summary.md"
    calls, _, _ = _replay(run_step, ctx, tmp_path / "valid")
    assert len(calls) == 1, calls
    assert calls[0][:8] == [
        "pnpm", "exec", "playwright", "test", "-c", "e2e/core/playwright.config.ts",
        "--repeat-each=5", "--retries=0",
    ]
    assert _playwright_selects(calls[0][8:], ROOT / "apps/desktop") == {
        "e2e/core/boot-lifecycle.spec.ts",
        "e2e/core/no-idle-reap.spec.ts",
    }
    assert "e2e/core/boot-lifecycle.spec.ts" in summary.read_text(encoding="utf-8")

    # A selected spec the merge checkout lacks (the base renamed it) fails rather than going untested.
    missing = "apps/desktop/e2e/core/does-not-exist-on-disk.spec.ts"
    ctx["inputs"]["deflake_specs"] = json.dumps(["apps/desktop/e2e/core/boot-lifecycle.spec.ts", missing])
    missing_calls, _, output = _replay(run_step, ctx, tmp_path / "missing", expect_success=False)
    assert missing_calls == []
    assert f"::error::Selected deflake spec {missing} is not in this checkout" in output

    # Malformed or unsafe paths fail loudly without invoking Playwright.
    for bad in ('["apps/desktop/e2e/core/tab\\tname.spec.ts"]', '["apps/desktop/e2e/update/app-update.spec.ts"]', "[]"):
        ctx["inputs"]["deflake_specs"] = bad
        bad_calls, _, _ = _replay(run_step, ctx, tmp_path / f"bad-{abs(hash(bad))}", expect_success=False)
        assert bad_calls == []

    upload_step = next(s for s in deflake_job["steps"] if str(s.get("uses", "")).startswith("actions/upload-artifact@"))
    cond = upload_step.get("if")
    assert gha.condition(cond, {"__status__": {"always": True, "success": False, "failure": True, "cancelled": False}})
    assert gha.condition(cond, {"__status__": {"always": True, "success": False, "failure": False, "cancelled": True}})
    assert not gha.condition(cond, {"__status__": {"always": True, "success": True, "failure": False, "cancelled": False}})
    artifact_name = gha.render(str((upload_step.get("with") or {}).get("name") or ""), ctx)
    assert artifact_name == f"desktop-core-e2e-deflake-{'b' * 40}"


@pytest.mark.platforms("linux")
def test_deflake_runs_exactly_the_touched_specs_when_names_hold_regex_characters(tmp_path):
    """Playwright reads each spec argument as a regex: ``chat[1]`` must not run ``chat1`` instead."""
    desktop = tmp_path / "apps/desktop"
    (desktop / "e2e/core").mkdir(parents=True)
    for name in ("chat[1]", "chat1", "a+b", "aab", "boot", "Boot", "-boot", "first chat", "line\u2028and\u2029para"):
        (desktop / f"e2e/core/{name}.spec.ts").write_text("", encoding="utf-8")
    touched = {
        "e2e/core/chat[1].spec.ts", "e2e/core/a+b.spec.ts", "e2e/core/boot.spec.ts",
        "e2e/core/-boot.spec.ts", "e2e/core/first chat.spec.ts", "e2e/core/line\u2028and\u2029para.spec.ts",
    }
    run_step = _step(_load_deflake_job(), DEFLAKE_RUN_STEP)
    ctx = _shard_ctx(1, 1)
    ctx["inputs"]["deflake_specs"] = json.dumps(sorted(f"apps/desktop/{spec}" for spec in touched))
    calls, _, _ = _replay(run_step, ctx, tmp_path / "replay", root=tmp_path)
    assert len(calls) == 1, calls
    assert _playwright_selects(calls[0][8:], desktop) == touched
