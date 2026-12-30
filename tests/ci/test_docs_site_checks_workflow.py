"""Behaviour tests for .github/workflows/docs-site-checks.yml and docs-check justfile wiring."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from hermes_platform.resolver import locate_command

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/docs-site-checks.yml"


def _typecheck_step_script() -> str:
    doc = YAML(typ="base").load(WORKFLOW.read_text(encoding="utf-8"))
    steps = doc["jobs"]["docs-site-checks"]["steps"]
    step = next(s for s in steps if s.get("name") == "Typecheck docs app TypeScript sources")
    return str(step["run"])


def _run_step_with_stub_just(
    tmp_path: Path,
    *,
    summary: str,
    summary_exit: int = 0,
    run_exit: int = 0,
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    log_path = tmp_path / "just-calls.log"
    log_path.write_text("", encoding="utf-8")

    stub = bin_dir / "just"
    stub.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--summary" ]; then\n'
        '  if [ "${STUB_JUST_SUMMARY_EXIT:-0}" -ne 0 ]; then\n'
        '    exit "$STUB_JUST_SUMMARY_EXIT"\n'
        "  fi\n"
        '  printf "%s\\n" "${STUB_JUST_SUMMARY:-}"\n'
        "  exit 0\n"
        "fi\n"
        'printf "%s\\n" "$*" >> "$STUB_JUST_LOG"\n'
        'exit "${STUB_JUST_RUN_EXIT:-0}"\n',
        encoding="utf-8",
    )
    stub.chmod(0o755)

    bash = locate_command("bash").command[0]
    script_path = tmp_path / "step.sh"
    script_path.write_text(_typecheck_step_script(), encoding="utf-8")

    env = {
        "PATH": os.pathsep.join((str(bin_dir), os.defpath, str(Path(bash).parent))),
        "HOME": str(tmp_path),
        "STUB_JUST_SUMMARY": summary,
        "STUB_JUST_SUMMARY_EXIT": str(summary_exit),
        "STUB_JUST_RUN_EXIT": str(run_exit),
        "STUB_JUST_LOG": str(log_path),
    }
    proc = subprocess.run(
        [bash, "--noprofile", "--norc", "-eo", "pipefail", str(script_path)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    calls = [line for line in log_path.read_text(encoding="utf-8").splitlines() if line]
    return proc, calls


def test_docs_typecheck_step_skips_cleanly_on_older_commit_justfile(tmp_path):
    proc, calls = _run_step_with_stub_just(
        tmp_path,
        summary="docs-build docs-check docs-check-generated docs-check-links docs-generate docs-install docs-lint-diagrams docs-typecheck-legacy",
    )
    assert proc.returncode == 0, proc.stderr
    assert calls == []
    assert "Skipping docs-typecheck" in proc.stdout


def test_docs_typecheck_step_runs_recipe_when_present_and_propagates_failure(tmp_path):
    ok_proc, ok_calls = _run_step_with_stub_just(
        tmp_path,
        summary="docs-build docs-check docs-lint-diagrams docs-typecheck",
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    assert ok_calls == ["docs-typecheck"]

    fail_proc, fail_calls = _run_step_with_stub_just(
        tmp_path,
        summary="docs-typecheck",
        run_exit=1,
    )
    assert fail_proc.returncode == 1
    assert fail_calls == ["docs-typecheck"]


def test_docs_typecheck_step_fails_when_just_summary_errors(tmp_path):
    proc, calls = _run_step_with_stub_just(tmp_path, summary="", summary_exit=1)
    assert proc.returncode != 0
    assert calls == []


def test_real_just_older_justfile_fallback_and_docs_check_includes_docs_typecheck(tmp_path):
    just_res = locate_command("just")
    if not just_res.found:
        pytest.skip("just not installed on PATH")
    just_bin = just_res.command[0]
    bash = locate_command("bash").command[0]

    # Older target commit justfile without docs-typecheck must skip cleanly (exit 0).
    (tmp_path / "justfile").write_text("docs-build:\n    @echo ok\n", encoding="utf-8")
    script_path = tmp_path / "step.sh"
    script_path.write_text(_typecheck_step_script(), encoding="utf-8")
    env = {
        "PATH": os.pathsep.join((str(Path(just_bin).parent), os.defpath, str(Path(bash).parent))),
        "HOME": str(tmp_path),
    }
    fallback = subprocess.run(
        [bash, "--noprofile", "--norc", "-eo", "pipefail", str(script_path)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert fallback.returncode == 0, fallback.stderr
    assert "Skipping docs-typecheck" in fallback.stdout

    # Current repo justfile: `just --dry-run docs-check` must include docs-typecheck.
    dry_run = subprocess.run(
        [just_bin, "--dry-run", "docs-check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert dry_run.returncode == 0, dry_run.stderr
    combined = dry_run.stdout + "\n" + dry_run.stderr
    assert "npm run typecheck --prefix apps/docs" in combined
