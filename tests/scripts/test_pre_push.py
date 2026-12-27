"""Behaviour tests for scripts/pre_push.py (changed-files selection, dependents, deletions, hooks)."""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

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
    assert guards_job.timeout > 900  # scripts/check allows 900s per external check


@pytest.mark.platforms("any")
def test_run_job_reports_success_failure_and_timeout_with_partial_output(tmp_path):
    ok = pre_push.CheckJob(
        "ok job",
        (
            sys.executable,
            "-c",
            "import sys; print('stdout line'); print('stderr line', file=sys.stderr)",
        ),
        tmp_path,
    )
    job, code, output, elapsed = pre_push._run_job(ok)
    assert job == ok
    assert code == 0
    assert "stdout line" in output and "stderr line" in output
    assert elapsed >= 0

    failed = pre_push.CheckJob(
        "failed job",
        (sys.executable, "-c", "import sys; print('lint failed'); sys.exit(2)"),
        tmp_path,
    )
    job, code, output, _ = pre_push._run_job(failed)
    assert job == failed and code == 2 and "lint failed" in output

    slow = pre_push.CheckJob(
        "slow job",
        (
            sys.executable,
            "-c",
            "import sys, threading; print('partial out', flush=True); "
            "print('partial err', file=sys.stderr, flush=True); threading.Event().wait(15)",
        ),
        tmp_path,
        timeout=2.0,
    )
    job, code, output, _ = pre_push._run_job(slow)
    assert job == slow and code == 124
    assert "timed out" in output and "slow job" in output
    assert "partial out" in output and "partial err" in output


@pytest.mark.platforms("any")
@pytest.mark.live_system_guard_bypass  # the owned child's launcher exits, reparenting it before cleanup
@pytest.mark.parametrize("snapshot", [False, True])
@pytest.mark.parametrize("launcher_exits", [False, True])
def test_timed_out_check_reaps_pipe_holding_descendant_and_keeps_sibling_results(
    tmp_path, monkeypatch, capsys, snapshot, launcher_exits
):
    from hermes_cli._subprocess_compat import pid_exists_stdlib
    from tests.waiting import kill_if_alive, wait_until

    pid_file = tmp_path / "child.pid"
    # The child inherits both output pipes and ignores a soft stop. It is bounded on regression too.
    child = (
        "import os, signal, threading; from pathlib import Path; "
        "os.name == 'posix' and signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding='ascii'); "
        "print('child ready', flush=True); threading.Event().wait(15); print('natural exit')"
    )
    script = (
        "import subprocess, sys, threading; "
        f"subprocess.Popen([sys.executable, '-c', {child!r}]); "
        "print('parent diagnostic', file=sys.stderr, flush=True); "
        + ("pass" if launcher_exits else "threading.Event().wait(20)")
    )
    try:
        if snapshot:
            repo = _init_repo(tmp_path)
            (repo / "scripts/check").write_text(script, encoding="utf-8")
            _git(repo, "add", "scripts/check")
            _git(repo, "commit", "-qm", "slow checker")
            monkeypatch.setattr(pre_push, "_CHECK_TIMEOUT", 2.0)
            assert pre_push._judge_commit_snapshot(repo, _git(repo, "rev-parse", "HEAD")) == 124
        else:
            slow = pre_push.CheckJob("slow", (sys.executable, "-c", script), tmp_path, timeout=2.0)
            sibling = pre_push.CheckJob("sibling", (sys.executable, "-c", "print('sibling ok')"), tmp_path)
            failed = pre_push.CheckJob(
                "failed", (sys.executable, "-c", "import sys; print('lint error'); sys.exit(2)"), tmp_path
            )
            assert pre_push._execute_jobs([slow, sibling, failed]) == 1

        output = capsys.readouterr().out
        assert "timed out" in output and "child ready" in output and "parent diagnostic" in output
        assert "natural exit" not in output
        if not snapshot:
            assert "sibling" in output and "lint error" in output and "FAILED: slow, failed" in output
        pid = int(pid_file.read_text(encoding="ascii"))
        wait_until(lambda: not pid_exists_stdlib(pid), timeout=5, what="timed-out check's child exited")
    finally:
        if pid_file.exists():
            kill_if_alive(int(pid_file.read_text(encoding="ascii")))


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
    monkeypatch.setattr(
        pre_push,
        "_judge_commit_snapshot",
        lambda _r, sha, **_kw: snapped.append(sha) or 0,
    )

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
    assert marker.read_text(encoding="utf-8-sig") == f"--commit {pushed_sha}"


def test_from_stdin_checks_actual_push_range_using_remote_sha(tmp_path):
    repo = _init_repo(tmp_path)
    (repo / "scripts/check").write_text("#!/usr/bin/env python3\nimport sys\nsys.exit(0)\n", encoding="utf-8")
    _git(repo, "add", "scripts/check")
    _git(repo, "commit", "-q", "-m", "add check")
    parent_sha = _git(repo, "rev-parse", "HEAD")

    # Commit a Ruff error (PLW1514 bare open) and advance origin/main to this same tip so
    # merge-base(origin/main, HEAD) == HEAD, while the destination ref is still at parent_sha.
    (repo / "pkg/a.py").write_text("def a() -> str:\n    return open('x').read()\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "planted ruff error")
    tip_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/remotes/origin/main", tip_sha)

    orig_stdin = pre_push.sys.stdin
    try:
        pre_push.sys.stdin = io.StringIO(f"refs/heads/main {tip_sha} refs/heads/main {parent_sha}\n")
        assert pre_push.main(["--repo", str(repo), "--from-stdin"]) == 1
    finally:
        pre_push.sys.stdin = orig_stdin

    # Unavailable remote SHA falls back to origin/main (or parent when origin/main is absent).
    _git(repo, "update-ref", "refs/remotes/origin/main", parent_sha)
    assert pre_push._resolve_push_base(repo, None, tip_sha, "f" * 40) == parent_sha
    assert pre_push._resolve_push_base(repo, None, tip_sha, "0" * 40) == parent_sha


def test_snapshot_fallback_runs_js_lane_isolated_from_dirty_or_other_checkout(tmp_path, monkeypatch):
    repo = _init_repo(tmp_path)
    (repo / "scripts/check").write_text("#!/usr/bin/env python3\nimport sys\nsys.exit(0)\n", encoding="utf-8")
    (repo / "apps/shared/src").mkdir(parents=True)
    (repo / "apps/shared/src/ok.ts").write_text("export const x: number = 1;\n", encoding="utf-8")
    (repo / "apps/desktop/src").mkdir(parents=True)
    (repo / "apps/desktop/src/app.ts").write_text("export const a: number = 1;\n", encoding="utf-8")
    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", "base with workspaces")
    base_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/remotes/origin/main", base_sha)

    # Create mock node_modules with a workspace symlink apps/desktop/node_modules/@hermes/shared -> apps/shared.
    (repo / "node_modules/oxlint/bin").mkdir(parents=True)
    (repo / "node_modules/oxlint/bin/oxlint").write_text("", encoding="utf-8")
    (repo / "apps/desktop/node_modules/@hermes").mkdir(parents=True)
    pre_push._symlink_path(
        repo / "apps/shared",
        repo / "apps/desktop/node_modules/@hermes/shared",
        is_dir=True,
    )
    (repo / ".gitignore").write_text("node_modules/\n", encoding="utf-8")
    _git(repo, "add", ".gitignore")
    _git(repo, "commit", "-q", "-m", "gitignore node_modules")
    base_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/remotes/origin/main", base_sha)

    # Commit a TS change in apps/desktop on a feature branch.
    _git(repo, "checkout", "-q", "-b", "feat-ts")
    (repo / "apps/desktop/src/app.ts").write_text("export const a: number = 'bad';\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "ts change")
    feat_sha = _git(repo, "rev-parse", "HEAD")

    # Add an unrelated untracked file on feat-ts (dirty tree) and verify JS lane runs on snapshot
    # without seeing the untracked file and with @hermes/shared redirected into the snapshot.
    (repo / "untracked_noise.txt").write_text("noise\n", encoding="utf-8")

    observed: list[tuple[str, Path, bool, Path]] = []

    def fake_execute(jobs, *, dry_run=False, env=None, t_start=None):
        del dry_run, env, t_start
        for job in jobs:
            snap_root = job.cwd if job.label.startswith("typecheck") else job.cwd.parents[1]
            untracked_visible = (snap_root / "untracked_noise.txt").exists()
            shared_link = (snap_root / "apps/desktop/node_modules/@hermes/shared").resolve()
            observed.append((job.label, snap_root, untracked_visible, shared_link))
        return 1  # Simulate TS2322 failure

    monkeypatch.setattr(pre_push, "_execute_jobs", fake_execute)
    monkeypatch.setattr("sys.stdin", io.StringIO(f"refs/heads/feat-ts {feat_sha} refs/heads/feat-ts {base_sha}\n"))
    assert pre_push.main(["--repo", str(repo), "--from-stdin"]) == 1
    assert any(label == "typecheck (desktop)" for label, _, _, _ in observed)
    for _label, snap_root, untracked_visible, shared_link in observed:
        assert snap_root != repo.resolve()
        assert not untracked_visible
        assert shared_link == (snap_root / "apps/shared").resolve()

    # Same when checked out on main pushing feat-ts (non-HEAD branch).
    (repo / "untracked_noise.txt").unlink()
    _git(repo, "checkout", "-q", "main")
    observed.clear()
    monkeypatch.setattr("sys.stdin", io.StringIO(f"refs/heads/feat-ts {feat_sha} refs/heads/feat-ts {base_sha}\n"))
    assert pre_push.main(["--repo", str(repo), "--from-stdin"]) == 1
    assert any(label == "typecheck (desktop)" for label, _, _, _ in observed)

    # Windows directory junctions (where is_symlink() is False) must also redirect into the snapshot.
    snap = tmp_path / "junction-snap"
    (snap / "apps/shared").mkdir(parents=True)
    (snap / "apps/desktop/node_modules/@hermes").mkdir(parents=True)
    dest = snap / "apps/desktop/node_modules/@hermes/shared"
    entry = repo / "apps/desktop/node_modules/@hermes/shared"
    monkeypatch.setattr(Path, "is_symlink", lambda _self: False)
    monkeypatch.setattr(pre_push, "is_junction", lambda p: p == entry)
    pre_push._mirror_nm_entry(
        entry, dest, repo.resolve(), (repo / "node_modules").resolve(), snap
    )
    assert dest.resolve() == (snap / "apps/shared").resolve()


def test_guards_reuse_real_selectors_for_extensionless_shebangs_and_suffix_dockerfiles(tmp_path):
    repo = _init_repo(tmp_path)
    (repo / "scripts/ci").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO / "scripts/check_bash_shebangs.py", repo / "scripts/check_bash_shebangs.py")
    shutil.copy2(REPO / "scripts/ci/check_dockerfile_downloads.py", repo / "scripts/ci/check_dockerfile_downloads.py")
    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", "add guard scripts")
    base = _git(repo, "rev-parse", "HEAD")

    # Extensionless script with a fixed bash shebang must fail pre-push.
    (repo / "bin").mkdir()
    (repo / "bin/helper").write_text("#!" + "/bin/bash\necho hi\n", encoding="utf-8")
    _git(repo, "add", "bin/helper")
    _git(repo, "commit", "-q", "-m", "extensionless fixed bash shebang")
    assert pre_push.main(["--repo", str(repo), "--base", base, "--head", "HEAD"]) == 1

    # Suffix-style docker/demo.Dockerfile must select dockerfile-downloads and fail on streamed download.
    guards = pre_push._select_fast_guards(["docker/demo.Dockerfile"])
    assert "dockerfile-downloads" in guards
    # Desktop TSX/DESIGN.md changes must also select desktop-design-tokens.
    assert "desktop-design-tokens" in pre_push._select_fast_guards(["apps/desktop/src/App.tsx"])
    assert "desktop-design-tokens" in pre_push._select_fast_guards(["apps/desktop/DESIGN.md"])

    (repo / "bin/helper").write_text("#!/usr/bin/env bash\necho hi\n", encoding="utf-8")
    (repo / "docker").mkdir()
    (repo / "docker/demo.Dockerfile").write_text(
        "FROM alpine\nRUN curl -fsSL https://example.com/app.tar.gz | tar -xz\n", encoding="utf-8"
    )
    # Minimal scripts/check shim that dispatches --only dockerfile-downloads to the real guard.
    (repo / "scripts/check").write_text(
        "#!/usr/bin/env python3\n"
        "import subprocess, sys\n"
        "only = sys.argv[sys.argv.index('--only') + 1].split(',') if '--only' in sys.argv else []\n"
        "if 'dockerfile-downloads' in only:\n"
        "    raise SystemExit(subprocess.call([sys.executable, 'scripts/ci/check_dockerfile_downloads.py', '--root', '.']))\n"
        "raise SystemExit(0)\n",
        encoding="utf-8",
    )
    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", "streamed download in docker/demo.Dockerfile")
    assert pre_push.main(["--repo", str(repo), "--base", base, "--head", "HEAD"]) == 1


def test_rename_sources_and_mts_cts_select_workspaces(tmp_path):
    repo = _init_repo(tmp_path)
    (repo / "apps/bootstrap-installer/src").mkdir(parents=True)
    (repo / "apps/bootstrap-installer/src/mod.ts").write_text("export const v = 1;\n", encoding="utf-8")
    (repo / "node_modules/oxlint/bin").mkdir(parents=True)
    (repo / "node_modules/oxlint/bin/oxlint").write_text("", encoding="utf-8")
    (repo / ".gitignore").write_text("node_modules/\n", encoding="utf-8")
    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", "base installer module")
    base = _git(repo, "rev-parse", "HEAD")

    # Pure R100 move out of apps/bootstrap-installer must still trigger bootstrap-installer typecheck.
    (repo / "other").mkdir()
    _git(repo, "mv", "apps/bootstrap-installer/src/mod.ts", "other/mod.ts")
    _git(repo, "commit", "-q", "-m", "R100 move out of bootstrap-installer")
    changed = pre_push._changed_files(repo, base, "HEAD")
    assert "apps/bootstrap-installer/src/mod.ts" in changed
    assert "other/mod.ts" in changed
    jobs, _ = pre_push.plan_checks(repo, changed, base, "HEAD", ruff_cmd=["ruff"], has_js_tools=True)
    labels = [j.label for j in jobs]
    assert "typecheck (bootstrap-installer)" in labels
    assert not any(label.startswith("oxlint (bootstrap-installer") for label in labels)

    # .mts and .cts files must trigger both oxlint and typecheck (and health).
    (repo / "apps/bootstrap-installer/src/helper.mts").write_text("export const m: number = 1;\n", encoding="utf-8")
    (repo / "apps/bootstrap-installer/src/cfg.cts").write_text("export const c: number = 2;\n", encoding="utf-8")
    mts_jobs, _ = pre_push.plan_checks(
        repo,
        ["apps/bootstrap-installer/src/helper.mts", "apps/bootstrap-installer/src/cfg.cts"],
        base,
        "HEAD",
        ruff_cmd=["ruff"],
        has_js_tools=True,
    )
    mts_labels = [j.label for j in mts_jobs]
    assert "oxlint (bootstrap-installer, 2 file(s))" in mts_labels
    assert "typecheck (bootstrap-installer)" in mts_labels
    assert "health" in pre_push._select_fast_guards(["apps/bootstrap-installer/src/helper.mts"])


def test_empty_stdin_does_nothing_and_head_other_uses_snapshot(tmp_path, monkeypatch):
    repo = _init_repo(tmp_path)
    base = _git(repo, "rev-parse", "HEAD")

    # Create a broken branch and a clean branch.
    _git(repo, "checkout", "-q", "-b", "broken")
    (repo / "pkg/a.py").write_text("def a() -> str:\n    return open('x').read()\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "broken commit")
    broken_sha = _git(repo, "rev-parse", "HEAD")

    # Empty --from-stdin on broken HEAD must return 0 without linting unrelated HEAD.
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert pre_push.main(["--repo", str(repo), "--from-stdin"]) == 0

    # Direct --head <other> while on clean main must check <other>'s snapshot and fail (exit 1).
    _git(repo, "checkout", "-q", "main")
    assert pre_push.main(["--repo", str(repo), "--base", base, "--head", broken_sha]) == 1

    # Direct --head <clean_other> while on broken branch must check <clean_other>'s snapshot and pass.
    _git(repo, "checkout", "-q", "-b", "clean")
    (repo / "pkg/a.py").write_text("def a() -> int:\n    return 2\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "clean commit")
    clean_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "broken")
    assert pre_push.main(["--repo", str(repo), "--base", base, "--head", clean_sha]) == 0

    # Combining --files with --head != HEAD must be rejected cleanly (exit 2).
    assert pre_push.main(["--repo", str(repo), "--base", base, "--head", clean_sha, "--files", "pkg/a.py"]) == 2


def test_desktop_design_tokens_skips_gitignored_files(tmp_path):
    from scripts import check_desktop_design_tokens as ddt

    repo = _init_repo(tmp_path)
    (repo / ".gitignore").write_text("apps/desktop/src/tmp/\n", encoding="utf-8")
    (repo / "apps/desktop/src/tmp").mkdir(parents=True)
    (repo / "apps/desktop/src/tmp/scratch.ts").write_text(
        'export const bad = "var(--portal-missing-token)";\n', encoding="utf-8"
    )
    (repo / "apps/desktop/src/ok.ts").write_text("export const ok = 1;\n", encoding="utf-8")
    _git(repo, "add", ".gitignore", "apps/desktop/src/ok.ts")
    _git(repo, "commit", "-q", "-m", "track ok.ts and ignore tmp/")

    _, refs = ddt.references(repo / "apps/desktop/src")
    assert "--portal-missing-token" not in refs


def test_fast_path_catches_windows_footgun_and_detached_spawn(tmp_path, capsys):
    repo = _init_repo(tmp_path)
    shutil.copytree(REPO / "hermes_agent", repo / "hermes_agent", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(REPO / "scripts/check-windows-footguns.py", repo / "scripts/check-windows-footguns.py")
    shutil.copy2(REPO / "scripts/check_detached_spawns.py", repo / "scripts/check_detached_spawns.py")
    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", "add footguns and detached-spawns scripts")
    base = _git(repo, "rev-parse", "HEAD")

    # Windows footgun (os.kill(pid, 0)) in a touched production file fails red on clean-HEAD fast path.
    (repo / "agent").mkdir()
    (repo / "agent/mod.py").write_text("import os\n\n\ndef probe(pid: int) -> None:\n    os.kill(pid, 0)\n", encoding="utf-8")
    _git(repo, "add", "agent/mod.py")
    _git(repo, "commit", "-q", "-m", "planted windows footgun")
    assert pre_push.main(["--repo", str(repo), "--base", base, "--head", "HEAD"]) == 1
    out = capsys.readouterr().out
    assert "footguns (changed .py)" in out and "Windows footgun" in out and "os.kill(pid, 0)" in out

    # Detached spawn (start_new_session=True) in a touched production file fails red on clean-HEAD fast path.
    (repo / "agent/mod.py").write_text(
        "import subprocess\n\n\ndef spawn() -> None:\n    subprocess.Popen(['echo', 'hi'], start_new_session=True)\n",
        encoding="utf-8",
    )
    _git(repo, "commit", "-q", "-am", "planted detached spawn")
    assert pre_push.main(["--repo", str(repo), "--base", base, "--head", "HEAD"]) == 1
    out = capsys.readouterr().out
    assert "detached-spawns (changed .py)" in out and "detached spawn" in out and "start_new_session=True" in out

    # Clean production file passes both scoped guards.
    (repo / "agent/mod.py").write_text("def ok() -> int:\n    return 1\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "clean production file")
    assert pre_push.main(["--repo", str(repo), "--base", base, "--head", "HEAD"]) == 0
    out = capsys.readouterr().out
    assert "footguns (changed .py)" in out
    assert "detached-spawns (changed .py)" in out


def test_fast_path_runs_scoped_py_guards_line_endings_and_trigger_guards(tmp_path, capsys):
    repo = _init_repo(tmp_path)
    shutil.copytree(REPO / "hermes_agent", repo / "hermes_agent", ignore=shutil.ignore_patterns("__pycache__"))
    (repo / "scripts/ci").mkdir(parents=True, exist_ok=True)
    (repo / "scripts/code_health").mkdir(parents=True, exist_ok=True)
    for rel in (
        "scripts/code_health/guard_runner.py",
        "scripts/ci/check_lazy_deps_imports.py",
        "scripts/ci/check_backend_imports.py",
        "scripts/ci/check_line_endings.py",
    ):
        shutil.copy2(REPO / rel, repo / rel)
    (repo / ".gitattributes").write_text("* text=auto eol=lf\n", encoding="utf-8")
    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", "add scoped py guards")
    base = _git(repo, "rev-parse", "HEAD")

    # Scoped lazy-deps and backend-imports fail red on clean-HEAD fast path.
    (repo / "agent").mkdir()
    (repo / "agent/bad.py").write_text("import tools.lazy_deps  # noqa: F401\n", encoding="utf-8")
    _git(repo, "add", "agent/bad.py")
    _git(repo, "commit", "-q", "-m", "planted lazy_deps import")
    assert pre_push.main(["--repo", str(repo), "--base", base, "--head", "HEAD"]) == 1
    out = capsys.readouterr().out
    assert "py guards (" in out and "tools.lazy_deps" in out and "FAILED" in out

    (repo / "agent/bad.py").write_text("import persistence.sqlite  # noqa: F401\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "planted backend import")
    assert pre_push.main(["--repo", str(repo), "--base", base, "--head", "HEAD"]) == 1
    out = capsys.readouterr().out
    assert "py guards (" in out and "persistence.sqlite" in out and "FAILED" in out

    # Diff-scoped CRLF check catches a committed CRLF blob in line-endings (--base).
    (repo / "agent/bad.py").write_text("VALUE = 1\n", encoding="utf-8")
    _git(repo, "add", "agent/bad.py")
    crlf_sha = subprocess.run(
        ["git", "hash-object", "-w", "--no-filters", "--stdin"],
        cwd=repo,
        env=_env(),
        input=b"key: value\r\n",
        capture_output=True,
        timeout=60,
        check=True,
    ).stdout.decode().strip()
    _git(repo, "update-index", "--add", "--cacheinfo", f"100644,{crlf_sha},notes.yaml")
    (repo / "notes.yaml").write_bytes(b"key: value\r\n")
    _git(repo, "commit", "-q", "-m", "planted crlf blob")
    assert pre_push.main(["--repo", str(repo), "--base", base, "--head", "HEAD"]) == 1
    out = capsys.readouterr().out
    assert "line-endings (--base)" in out and "CRLF" in out and "notes.yaml" in out

    # Clean up CRLF blob and verify everything passes green.
    (repo / "notes.yaml").write_bytes(b"key: value\n")
    _git(repo, "add", "notes.yaml")
    _git(repo, "commit", "-q", "-m", "fix crlf")
    assert pre_push.main(["--repo", str(repo), "--base", base, "--head", "HEAD"]) == 0
    capsys.readouterr()

    # File-set triggers select tool-discovery and os-marker-fakes when their trees change.
    assert "tool-discovery" in pre_push._select_fast_guards(["tools/my_tool.py"])
    assert "os-marker-fakes" in pre_push._select_fast_guards(["tests/unit/test_sample.py"])


def test_untracked_files_keep_python_push_fast_but_snapshot_js_push(tmp_path, monkeypatch):
    repo = _init_repo(tmp_path)
    (repo / "scripts/ci").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO / "scripts/ci/check_blob_size.py", repo / "scripts/ci/check_blob_size.py")
    (repo / "scripts/check").write_text("#!/usr/bin/env python3\nimport sys\nsys.exit(0)\n", encoding="utf-8")
    (repo / "apps/desktop/src").mkdir(parents=True)
    (repo / "apps/desktop/src/app.ts").write_text("export const v: number = 1;\n", encoding="utf-8")
    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", "base with check and desktop")
    base_sha = _git(repo, "rev-parse", "HEAD")

    snapped: list[str] = []
    monkeypatch.setattr(
        pre_push,
        "_judge_commit_snapshot",
        lambda _r, sha, **_kw: snapped.append(sha) or 0,
    )

    # Python-only push with an untracked NOTES.txt AND an oversized (>1 MiB) untracked binary
    # stays on the fast path and passes blob-size (--head) without failing on scratch files.
    (repo / "pkg/a.py").write_text("def a() -> int:\n    return 2\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "python change")
    py_sha = _git(repo, "rev-parse", "HEAD")
    (repo / "NOTES.txt").write_text("scratch notes\n", encoding="utf-8")
    (repo / "scratch_dump.bin").write_bytes(b"\x00" * (1200 * 1024))
    monkeypatch.setattr("sys.stdin", io.StringIO(f"refs/heads/main {py_sha} refs/heads/main {base_sha}\n"))
    assert pre_push.main(["--repo", str(repo), "--from-stdin"]) == 0
    assert snapped == []

    # A push triggering a disk-walking full guard (e.g. pyproject.toml -> full install-root) with
    # an untracked file falls back to the isolated snapshot so untracked files cannot pollute it.
    (repo / "pyproject.toml").write_text(
        (repo / "pyproject.toml").read_text(encoding="utf-8-sig") + "\n# touch\n", encoding="utf-8"
    )
    _git(repo, "commit", "-q", "-am", "touch pyproject")
    pyproj_sha = _git(repo, "rev-parse", "HEAD")
    monkeypatch.setattr("sys.stdin", io.StringIO(f"refs/heads/main {pyproj_sha} refs/heads/main {py_sha}\n"))
    assert pre_push.main(["--repo", str(repo), "--from-stdin"]) == 0
    assert snapped == [pyproj_sha]

    # JS-workspace push with an untracked .ts file DOES fall back to the isolated snapshot.
    snapped.clear()
    (repo / "NOTES.txt").unlink()
    (repo / "scratch_dump.bin").unlink()
    (repo / "apps/desktop/src/app.ts").write_text("export const v: number = 2;\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "ts change")
    js_sha = _git(repo, "rev-parse", "HEAD")
    (repo / "apps/desktop/src/scratch.ts").write_text("export const s = 1;\n", encoding="utf-8")
    monkeypatch.setattr("sys.stdin", io.StringIO(f"refs/heads/main {js_sha} refs/heads/main {pyproj_sha}\n"))
    assert pre_push.main(["--repo", str(repo), "--from-stdin"]) == 0
    assert snapped == [js_sha]


def test_omitted_checks_notice_lists_ty_and_unhandled_scripts_check_guards(tmp_path, capsys):
    repo = _init_repo(tmp_path)
    base = _git(repo, "rev-parse", "HEAD")

    # Python push prints an explicit `not run: ty` line in both normal and --dry-run modes.
    (repo / "pkg/a.py").write_text("def a() -> int:\n    return 2\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "clean python edit")
    assert pre_push.main(["--repo", str(repo), "--base", base, "--head", "HEAD"]) == 0
    out = capsys.readouterr().out
    assert "not run: ty (run `just check` for full suite)" in out

    assert pre_push.main(["--repo", str(repo), "--base", base, "--head", "HEAD", "--dry-run"]) == 0
    dry_out = capsys.readouterr().out
    assert "not run: ty (run `just check` for full suite)" in dry_out

    # Any extra blocking check declared in scripts/check is also surfaced in `not run: ...`.
    (repo / "scripts/check").write_text(
        "#!/usr/bin/env python3\n"
        "_GUARDS = {'blob-size': ['scripts/ci/check_blob_size.py']}\n"
        "_DIFF_GUARDS = {'ty': ['scripts/ci/lint_baseline.py', 'ty-gate'], 'future-gate': ['scripts/future.py']}\n",
        encoding="utf-8",
    )
    assert pre_push.main(["--repo", str(repo), "--base", base, "--head", "HEAD", "--dry-run"]) == 0
    future_out = capsys.readouterr().out
    assert "not run: ty, future-gate (run `just check` for full suite)" in future_out

    # Docs-only push with no unhandled checks prints no `not run:` notice.
    (repo / "scripts/check").unlink()
    docs_base = _git(repo, "rev-parse", "HEAD")
    (repo / "README.md").write_text("# docs\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-q", "-m", "docs only")
    assert pre_push.main(["--repo", str(repo), "--base", docs_base, "--head", "HEAD"]) == 0
    assert "not run:" not in capsys.readouterr().out


def test_hook_from_linked_worktree_runs_subdirectory_checks_against_the_worktree_root(tmp_path, monkeypatch):
    """git exports GIT_DIR to hooks run from a linked worktree; a check run from a subdirectory must still see the root."""
    repo = _init_repo(tmp_path)
    (repo / "scripts/check").write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    _git(repo, "add", "scripts/check")
    _git(repo, "commit", "-q", "-m", "add check")
    wt = tmp_path / "wt"
    _git(repo, "worktree", "add", "-q", "-b", "feature", str(wt))
    (wt / "pkg/a.py").write_text("def a() -> int:\n    return 2\n", encoding="utf-8")
    _git(wt, "commit", "-q", "-am", "change")
    local_sha = _git(wt, "rev-parse", "HEAD")

    probe = (
        "import pathlib, subprocess, sys; "
        "top = subprocess.run(['git', 'rev-parse', '--show-toplevel'], capture_output=True, text=True).stdout.strip(); "
        "sys.exit(0 if pathlib.Path(top).resolve() == pathlib.Path(sys.argv[1]).resolve() "
        "else f'top level seen from pkg/: {top}')"
    )
    job = pre_push.CheckJob("subdir git probe", (pre_push.sys.executable, "-c", probe, str(wt.resolve())), wt / "pkg")
    monkeypatch.setattr(pre_push, "plan_checks", lambda *_a, **_kw: ([job], []))
    monkeypatch.setenv("GIT_DIR", _git(wt, "rev-parse", "--absolute-git-dir"))
    monkeypatch.setenv("GIT_WORK_TREE", "")
    monkeypatch.delenv("GIT_WORK_TREE")
    monkeypatch.setattr("sys.stdin", io.StringIO(f"refs/heads/feature {local_sha} refs/heads/feature {'0' * 40}\n"))
    assert pre_push.main(["--repo", str(wt), "--from-stdin"]) == 0


def test_oxlint_job_passes_when_every_changed_file_is_ignored_by_the_workspace_config():
    """Regenerated contracts are oxlint-ignored; a push that only changes them must not fail on an empty selection."""
    oxlint = REPO / "node_modules/oxlint/bin/oxlint"
    if shutil.which("node") is None or not oxlint.is_file():
        pytest.skip("node + root node_modules (just js-install) are needed to run the real oxlint")
    changed = ["apps/shared/src/gateway-contract.generated.ts"]
    jobs, _notices = pre_push._plan_js_jobs(REPO, changed, set(changed), "HEAD", has_js_tools=True, oxlint_bin=oxlint)
    (job,) = [j for j in jobs if j.label.startswith("oxlint (shared")]
    proc = subprocess.run(job.argv, cwd=job.cwd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=120, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.parametrize(
    "changed", ["scripts/ci/state_db_access_allowlist.tsv", "scripts/ci/check_backend_imports.py"]
)
def test_the_state_db_allowlist_triggers_the_full_backend_imports_guard(changed):
    assert pre_push._full_guard_triggers([changed], [], [changed])["backend-imports"] is True
