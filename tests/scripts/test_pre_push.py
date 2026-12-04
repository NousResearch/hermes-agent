"""Behaviour tests for scripts/pre_push.py (changed-files selection, dependents, deletions, hooks)."""

from __future__ import annotations

import io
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


def test_plan_checks_handles_dependents_deletions_and_package_owned_typecheck(tmp_path):
    repo = tmp_path / "repo"
    for rel in (
        "pkg/mod.py",
        "apps/shared/src/format.ts",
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

    # Editing apps/shared expands typecheck to dependent workspaces (desktop, web, ui-tui)
    # via package-owned `pnpm --dir <ws> run typecheck`, while oxlint stays scoped to shared.
    shared_jobs, shared_notes = pre_push.plan_checks(
        repo, ["apps/shared/src/format.ts"], "base", "head", ruff_cmd=["ruff"], has_js_tools=True
    )
    shared_labels = [j.label for j in shared_jobs]
    assert not shared_notes
    assert "oxlint (shared, 1 file(s))" in shared_labels
    assert not any(label.startswith("oxlint (desktop") or label.startswith("oxlint (web") for label in shared_labels)
    for ws in ("shared", "desktop", "web", "ui-tui"):
        assert f"typecheck ({ws})" in shared_labels
    tc_job = next(j for j in shared_jobs if j.label == "typecheck (desktop)")
    assert tc_job.argv == ("pnpm", "--dir", "apps/desktop", "run", "typecheck")

    # Deleting a TS module (path absent on disk) still triggers workspace typecheck, not 0 checks.
    del_jobs, _ = pre_push.plan_checks(
        repo, ["apps/desktop/src/deleted.ts"], "base", "head", ruff_cmd=["ruff"], has_js_tools=True
    )
    del_labels = [j.label for j in del_jobs]
    assert "typecheck (desktop)" in del_labels
    assert not any(label.startswith("oxlint (") for label in del_labels)

    # no-tmp delegates to --base (preserving exclusions and _BASELINE) and profile-archives is not disk-walked.
    py_jobs, _ = pre_push.plan_checks(
        repo, ["pkg/mod.py"], "base", "head", ruff_cmd=["ruff"], has_js_tools=True
    )
    no_tmp_job = next(j for j in py_jobs if j.label == "no-tmp (--base)")
    assert "--base" in no_tmp_job.argv
    guards_job = next(j for j in py_jobs if j.label.startswith("fast guards"))
    assert "profile-archives" not in guards_job.label


def test_pre_push_catches_planted_errors_and_respects_exemptions_and_ignored_archives(tmp_path, capsys):
    repo = _init_repo(tmp_path)
    (repo / ".gitignore").write_text("*.tgz\n", encoding="utf-8")
    _git(repo, "add", ".gitignore")
    _git(repo, "commit", "-q", "-m", "gitignore tgz")
    base = _git(repo, "rev-parse", "HEAD")

    # Gitignored local archive + exempt .github/workflow /tmp literal do not block clean push.
    (repo / "scratch.tgz").write_text("ignored local archive\n", encoding="utf-8")
    (repo / ".github/workflows").mkdir(parents=True, exist_ok=True)
    (repo / ".github/workflows/ci.yml").write_text("run: echo /tmp/runner\n", encoding="utf-8")
    (repo / "pkg/a.py").write_text("def a() -> int:\n    return 2\n", encoding="utf-8")
    _git(repo, "add", ".github/workflows/ci.yml", "pkg/a.py")
    _git(repo, "commit", "-q", "-m", "clean with exempt workflow /tmp and ignored local tgz")
    assert pre_push.main(["--repo", str(repo), "--base", base, "--head", "HEAD"]) == 0
    assert "(ok)" in capsys.readouterr().out

    # Planted ruff error (PLW1514 bare open without encoding) fails red.
    (repo / "pkg/a.py").write_text("def a() -> str:\n    return open('x').read()\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "planted ruff error")
    assert pre_push.main(["--repo", str(repo), "--base", base, "--head", "HEAD"]) == 1
    out = capsys.readouterr().out
    assert "ruff (changed .py)" in out and "FAILED" in out

    # Planted /tmp literal in production Python fails red via check_no_tmp_literals --base.
    (repo / "pkg/a.py").write_text('PATH = "/tmp/scratch.txt"\n', encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "planted /tmp literal")
    assert pre_push.main(["--repo", str(repo), "--base", base, "--head", "HEAD"]) == 1
    out = capsys.readouterr().out
    assert "no-tmp (--base)" in out and "FAILED" in out


def test_from_stdin_uses_snapshot_for_non_head_or_dirty_tree(tmp_path, monkeypatch):
    repo = _init_repo(tmp_path)
    (repo / "scripts/check").write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    _git(repo, "add", "scripts/check")
    _git(repo, "commit", "-q", "-m", "add check")
    _git(repo, "checkout", "-q", "-b", "other")
    (repo / "pkg/a.py").write_text("def a() -> int:\n    return 9\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "other branch")
    other_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    main_sha = _git(repo, "rev-parse", "HEAD")

    snapped: list[str] = []
    monkeypatch.setattr(pre_push, "_judge_commit_snapshot", lambda _r, sha: snapped.append(sha) or 0)

    # Pushing another branch while on main falls back to snapshot of other_sha.
    monkeypatch.setattr("sys.stdin", io.StringIO(f"refs/heads/other {other_sha} refs/heads/other {'0'*40}\n"))
    assert pre_push.main(["--repo", str(repo), "--from-stdin"]) == 0
    assert snapped == [other_sha]

    # Pushing HEAD with an unstaged edit also falls back to snapshot instead of reading live files.
    snapped.clear()
    (repo / "pkg/a.py").write_text("DIRTY = 1\n", encoding="utf-8")
    monkeypatch.setattr("sys.stdin", io.StringIO(f"refs/heads/main {main_sha} refs/heads/main {'0'*40}\n"))
    assert pre_push.main(["--repo", str(repo), "--from-stdin"]) == 0
    assert snapped == [main_sha]


def test_judge_commit_snapshot_runs_pushed_commits_own_checker(tmp_path):
    repo = _init_repo(tmp_path)
    marker = tmp_path / "committed_ran.txt"
    (repo / "scripts/check").write_text(
        f"#!/usr/bin/env python3\nimport pathlib, sys\npathlib.Path({str(marker)!r}).write_text(' '.join(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    _git(repo, "add", "scripts/check")
    _git(repo, "commit", "-q", "-m", "committed checker")
    pushed_sha = _git(repo, "rev-parse", "HEAD")

    # Break the working copy of scripts/check; the snapshot fallback must still run pushed_sha's copy.
    (repo / "scripts/check").write_text("syntax error (((\n", encoding="utf-8")
    assert pre_push._judge_commit_snapshot(repo, pushed_sha) == 0
    assert marker.read_text(encoding="utf-8") == f"--commit {pushed_sha}"
