"""Behaviour tests for scripts/pre_push.py (changed-files selection, ruff/oxlint/tsrs/guards)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from scripts import pre_push

REPO = Path(__file__).resolve().parents[2]


def _env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    return env


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        env=_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        stdin=subprocess.DEVNULL,
        timeout=60,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    shutil.copy2(REPO / "pyproject.toml", repo / "pyproject.toml")
    shutil.copy2(REPO / "ruff.toml", repo / "ruff.toml")
    (repo / "scripts").mkdir(exist_ok=True)
    shutil.copy2(REPO / "scripts/check_no_tmp_literals.py", repo / "scripts/check_no_tmp_literals.py")
    (repo / "pkg").mkdir(exist_ok=True)
    (repo / "pkg/a.py").write_text("def a() -> int:\n    return 1\n", encoding="utf-8")
    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", "base")
    return repo


def test_plan_checks_scopes_to_changed_python_and_js_workspaces(tmp_path):
    repo = tmp_path / "repo"
    for rel in (
        "pkg/mod.py",
        "ui-tui/packages/hermes-ink/src/box.ts",
        "apps/desktop/src/app.tsx",
        "apps/desktop/scripts/helper.mjs",
        "scripts/ci/oxlint-check.mjs",
        "scripts/check_no_tmp_literals.py",
        "scripts/check",
        "node_modules/oxlint/bin/oxlint",
    ):
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("", encoding="utf-8")

    # Python-only change schedules ruff + no-tmp + fast guards, and zero JS/TS jobs.
    py_jobs, py_notes = pre_push.plan_checks(
        repo, ["pkg/mod.py"], "base", "head", ruff_cmd=["ruff"], has_node=True
    )
    py_labels = [j.label for j in py_jobs]
    assert not py_notes
    assert "ruff (changed .py)" in py_labels
    assert "no-tmp (changed files)" in py_labels
    assert any(label.startswith("fast guards (") and "health" in label and "shims" in label for label in py_labels)
    assert not any(label.startswith(("oxlint", "tsrs")) for label in py_labels)

    # JS/TS change matches hermes-ink before ui-tui, and scopes desktop oxlint to lint_roots only.
    js_jobs, js_notes = pre_push.plan_checks(
        repo,
        ["ui-tui/packages/hermes-ink/src/box.ts", "apps/desktop/src/app.tsx", "apps/desktop/scripts/helper.mjs"],
        "base",
        "head",
        ruff_cmd=["ruff"],
        has_node=True,
    )
    js_labels = [j.label for j in js_jobs]
    assert not js_notes
    assert "oxlint (hermes-ink, 1 file(s))" in js_labels
    assert "tsrs (hermes-ink)" in js_labels
    assert "oxlint (desktop, 1 file(s))" in js_labels
    assert "tsrs (desktop)" in js_labels
    assert not any("ui-tui" in label for label in js_labels)
    assert not any("ruff" in label for label in js_labels)

    # Missing node_modules degrades cleanly with a note instead of crashing.
    _, miss_notes = pre_push.plan_checks(
        repo,
        ["apps/desktop/src/app.tsx"],
        "base",
        "head",
        ruff_cmd=["ruff"],
        has_node=False,
    )
    assert len(miss_notes) == 1 and "JS/TS checks skipped" in miss_notes[0]


def test_pre_push_catches_planted_ruff_and_no_tmp_and_passes_clean_diff(tmp_path, capsys):
    repo = _init_repo(tmp_path)
    base = _git(repo, "rev-parse", "HEAD")

    # Clean Python edit passes.
    (repo / "pkg/a.py").write_text("def a() -> int:\n    return 2\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "clean")
    assert pre_push.main(["--repo", str(repo), "--base", base, "--head", "HEAD"]) == 0
    assert "(ok)" in capsys.readouterr().out

    # Planted ruff error (PLW1514 bare open without encoding in ruff.toml) fails red.
    (repo / "pkg/a.py").write_text("def a() -> str:\n    return open('x').read()\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "planted ruff error")
    assert pre_push.main(["--repo", str(repo), "--base", base, "--head", "HEAD"]) == 1
    out = capsys.readouterr().out
    assert "ruff (changed .py)" in out and "FAILED" in out

    # Planted /tmp literal fails red on the changed file.
    (repo / "pkg/a.py").write_text('PATH = "/tmp/scratch.txt"\n', encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "planted /tmp literal")
    assert pre_push.main(["--repo", str(repo), "--base", base, "--head", "HEAD"]) == 1
    out = capsys.readouterr().out
    assert "no-tmp (changed files)" in out and "FAILED" in out
