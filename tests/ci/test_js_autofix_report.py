"""js-autofix.yml only reports what ``pnpm run fix`` would change.

It used to push the result to a bot branch and open a pull request that merged itself. The
report step runs here in a real temp repository; the rest pins that the workflow has nothing
left to write with. Regression for #128931.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tests.ci.test_desktop_release_tag_admission import _BASH, _child_env, _git, _seed_repo, bash

pytestmark = pytest.mark.skipif(bash is None, reason="bash is required to run the report step")

_WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "js-autofix.yml"


def _workflow() -> dict:
    yaml = pytest.importorskip("hermes_yaml")
    return yaml.safe_load(_WORKFLOW.read_text(encoding="utf-8"))


def _report(clone: Path):
    steps = [step for job in _workflow()["jobs"].values() for step in job["steps"]]
    script = clone.parent / "report.sh"
    script.write_text(next(step["run"] for step in steps if step.get("id") == "report"),
                      encoding="utf-8", newline="\n")
    outputs, summary = clone.parent / "outputs", clone.parent / "summary"
    outputs.write_text("", encoding="utf-8")
    summary.write_text("", encoding="utf-8")
    result = subprocess.run([_BASH, "-e", "-o", "pipefail", str(script)], cwd=clone,
                            env=_child_env(GITHUB_OUTPUT=str(outputs), GITHUB_STEP_SUMMARY=str(summary)),
                            capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    written = dict(line.split("=", 1) for line in outputs.read_text(encoding="utf-8").splitlines())
    return written, summary.read_text(encoding="utf-8"), (clone / "js-fix.patch").read_text(encoding="utf-8")


def test_a_clean_tree_reports_nothing_to_fix(tmp_path):
    _, clone = _seed_repo(tmp_path)
    written, summary, patch = _report(clone)
    assert written == {"files": "0"}
    assert "Nothing to fix." in summary
    assert patch == ""


def test_fixes_are_reported_with_the_whole_patch_and_never_fail_the_run(tmp_path):
    """Every changed file is in the report, lint config and manifests included: nobody merges it unread."""
    _, clone = _seed_repo(tmp_path)
    for name in ("apps/desktop/src/a.ts", "package.json", "oxlint.config.ts", ".github/workflows/x.yml"):
        (clone / name).parent.mkdir(parents=True, exist_ok=True)
        (clone / name).write_text("before\n", encoding="utf-8")
    _git("add", "-A", cwd=clone)
    _git("commit", "-qm", "files", cwd=clone)
    for name in ("apps/desktop/src/a.ts", "package.json", "oxlint.config.ts", ".github/workflows/x.yml"):
        (clone / name).write_text("after\n", encoding="utf-8")
    before = _git("rev-parse", "HEAD", cwd=clone)
    written, summary, patch = _report(clone)
    assert written == {"files": "4"}
    assert "It would change 4 file(s)" in summary and "Nothing was pushed." in summary
    for name in ("apps/desktop/src/a.ts", "package.json", "oxlint.config.ts", ".github/workflows/x.yml"):
        assert f"+++ b/{name}" in patch
    # The step commits nothing and the patch is the fix: it applies to a clean checkout.
    assert _git("rev-parse", "HEAD", cwd=clone) == before
    (clone.parent / "js-fix.patch").write_text(patch, encoding="utf-8", newline="\n")
    _git("checkout", "-q", "--", ".", cwd=clone)
    _git("apply", str(clone.parent / "js-fix.patch"), cwd=clone)
    assert (clone / "package.json").read_text(encoding="utf-8") == "after\n"


def test_the_workflow_can_write_nothing_and_never_runs_on_a_pull_request():
    workflow = _workflow()
    # PyYAML reads the bare key `on` as True.
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"push", "workflow_dispatch"} and triggers["push"]["branches"] == ["main"]
    assert workflow["permissions"] == {"contents": "read"}
    for job in workflow["jobs"].values():
        assert "environment" not in job and "permissions" not in job
        for step in job["steps"]:
            assert "get-app-token" not in step.get("uses", "")
            assert "secrets." not in str(step) and "GH_TOKEN" not in str(step)
            run = step.get("run", "")
            assert not any(word in run for word in ("git push", "git commit", "gh pr", "gh api"))
