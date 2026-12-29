"""js-autofix's apply-patch job checks the patch itself before it pushes (#128931).

generate-patch runs repo code, so a patch it uploads can hold anything. These tests run the
real step scripts against a scratch repository with a local origin.
"""
import os
from pathlib import Path
import shutil
import subprocess

import pytest
from ruamel.yaml import YAML

WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/js-autofix.yml"
BOT_BRANCH = "bot/js-autofix"

# Files `pnpm run fix` never edits, each from a guarded directory or name.
REVIEWED_OR_RELEASE = ("pm/pins.json", "nix/tool-package-lock.json", "apps/desktop/scripts/sign.mjs",
                       "apps/desktop/electron-builder.config.cjs", "apps/desktop/product-identity.cjs",
                       "apps/desktop/update-feed.cjs", "apps/bootstrap-installer/src-tauri/tauri.conf.json",
                       "apps/bootstrap-installer/vite.config.ts", "apps/docs/scripts/deploy.cjs",
                       "hermes_cli/data/feed.json", "scripts/bundle.mjs", "scripts/ci/policy.json",
                       "tests/fixtures/prompt_surface/tools.json", "tests/install/e2e-assets/tracker.mjs",
                       "website/static/api/catalog.json")

pytestmark = pytest.mark.platforms("linux")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True,
                          text=True, encoding="utf-8").stdout.strip()


def _run_step(job: str, marker: str, repo: Path, temp: Path) -> subprocess.CompletedProcess:
    workflow = YAML(typ="safe").load(WORKFLOW.read_text(encoding="utf-8"))
    step = next(s for s in workflow["jobs"][job]["steps"] if marker in s.get("run", ""))
    (temp / "github-request.sh").write_text('github_request() { "$@"; }\n', encoding="utf-8")
    return subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]], cwd=repo,
        env={**os.environ, **workflow.get("env", {}), **step.get("env", {}),
             "RUNNER_TEMP": str(temp), "GITHUB_OUTPUT": str(temp / "outputs"),
             "LC_ALL": "C.UTF-8"},  # the runner's locale; grep reads file names in it
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, check=False)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    origin, work = tmp_path / "origin.git", tmp_path / "work"
    subprocess.run(["git", "init", "-q", "--bare", str(origin)], check=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(work)], check=True)
    _git(work, "config", "user.name", "t")
    _git(work, "config", "user.email", "t@example.invalid")
    _git(work, "remote", "add", "origin", str(origin))
    for rel in ("src/app.ts", "src/café menu.tsx", "src/data.json", "bin/run.mjs", "run.py", "package.json",
                "apps/web/package.json", "oxlint.config.ts", ".github/hook.js", *REVIEWED_OR_RELEASE):
        path = work / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("old\n", encoding="utf-8")
    (work / "bin/run.mjs").chmod(0o755)
    _git(work, "add", "-A")
    _git(work, "commit", "-qm", "base")
    return work


def _apply(repo: Path, temp: Path, change) -> subprocess.CompletedProcess:
    """Hand apply-patch whatever diff *change* makes, unfiltered."""
    change(repo)
    _git(repo, "add", "-A")
    diff = subprocess.run(["git", "diff", "--cached", "--binary", "HEAD"], cwd=repo, check=True,
                          capture_output=True).stdout
    assert diff
    (temp / "js-fix.patch").write_bytes(diff)
    _git(repo, "reset", "-q", "--hard", "HEAD")
    return _run_step("apply-patch", "js-fix.patch", repo, temp)


def _pushed(repo: Path) -> str:
    return _git(repo, "ls-remote", "origin", f"refs/heads/{BOT_BRANCH}")


def _edit(*paths: str):
    def change(repo: Path) -> None:
        for rel in paths:
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            with (repo / rel).open("a", encoding="utf-8") as handle:
                handle.write("new\n")
    return change


def test_source_edits_are_pushed_without_touching_the_checkout(repo, tmp_path):
    paths = ["bin/run.mjs", "src/app.ts", "src/café menu.tsx", "src/data.json"]
    result = _apply(repo, tmp_path, _edit(*paths))
    assert result.returncode == 0, result.stdout + result.stderr
    assert _pushed(repo)
    changed = _git(repo, "-c", "core.quotePath=false", "diff", "--name-only", "HEAD^", "HEAD")
    assert changed.splitlines() == paths
    assert (repo / "src/app.ts").read_text(encoding="utf-8") == "old\n"


def _delete(repo: Path) -> None:
    (repo / "src/app.ts").unlink()


def _rename(repo: Path) -> None:
    (repo / "src/app.ts").rename(repo / "src/other.ts")


def _make_executable(repo: Path) -> None:
    (repo / "src/app.ts").chmod(0o755)


def _symlink(repo: Path) -> None:
    (repo / "src/app.ts").unlink()
    (repo / "src/app.ts").symlink_to("data.json")


@pytest.mark.parametrize("change", [
    _edit("package.json"), _edit("apps/web/package.json"), _edit("oxlint.config.ts"), _edit(".github/hook.js"),
    _edit("run.py"), _edit("src/new.ts"), _edit("src/app.ts", "package.json"), _edit("src/app.ts", "src/new.ts"),
    _edit("src/app.ts", "x\udcff.sh"), _delete, _rename, _make_executable, _symlink,
    *(_edit("src/app.ts", path) for path in REVIEWED_OR_RELEASE),
], ids=["root-manifest", "nested-manifest", "oxlint-config", "github-dir", "other-type", "new-file",
        "guarded-beside-source", "new-beside-source", "non-utf8-name", "delete", "rename", "mode", "symlink",
        *REVIEWED_OR_RELEASE])
def test_a_patch_that_does_more_than_edit_sources_is_not_pushed(repo, tmp_path, change):
    base = _git(repo, "rev-parse", "HEAD")
    result = _apply(repo, tmp_path, change)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "::error::Refusing the patch" in result.stdout
    assert _pushed(repo) == ""
    assert _git(repo, "rev-parse", "HEAD") == base


def test_generated_patch_leaves_guarded_files_out_and_passes_the_check(repo, tmp_path):
    _edit("src/app.ts", "package.json", "apps/web/package.json", "oxlint.config.ts", ".github/hook.js")(repo)
    result = _run_step("generate-patch", "js-fix.patch", repo, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "has-fixes=true" in (tmp_path / "outputs").read_text(encoding="utf-8")
    shutil.move(repo / "js-fix.patch", tmp_path / "js-fix.patch")
    _git(repo, "reset", "-q", "--hard", "HEAD")
    result = _run_step("apply-patch", "js-fix.patch", repo, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert _git(repo, "diff", "--name-only", "HEAD^", "HEAD") == "src/app.ts"
    assert _pushed(repo)
