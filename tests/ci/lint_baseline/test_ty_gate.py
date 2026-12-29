"""Behaviour tests for the blocking ty gate policy, env pinning, shim moves, and local entry point."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts.ci import lint_baseline
from scripts.code_health import gitio
from tests.ci.lint_baseline.helpers import _git, _init_repo, _make_fake_tools


def _isolate_ty_config(tmp_path, monkeypatch):
    for name in ("TY_CONFIG_FILE", "TY_UV"):
        monkeypatch.delenv(name, raising=False)
    for name in ("XDG_CONFIG_HOME", "APPDATA"):
        monkeypatch.setenv(name, str(tmp_path))


def test_local_gate_reuses_only_the_matching_base_and_rechecks_uncommitted_edits(tmp_path, monkeypatch):
    _isolate_ty_config(tmp_path, monkeypatch)
    repo, base = _init_repo(tmp_path)
    _, ty_bin = _make_fake_tools(tmp_path)
    monkeypatch.setattr(lint_baseline, "resolve_ty", lambda repo: [ty_bin])
    scans = []
    run_ty = lint_baseline._run_ty

    def record_scan(cwd, *args, **kwargs):
        scans.append("head" if cwd in (repo, tmp_path / "sibling") else "base")
        return run_ty(cwd, *args, **kwargs)

    monkeypatch.setattr(lint_baseline, "_run_ty", record_scan)
    gate = ["--repo", str(repo), "ty-gate", "--base"]
    mod = repo / "pkg/mod.py"
    mod.write_text("OK = 1\n", encoding="utf-8")
    assert lint_baseline.main([*gate, base]) == 0
    mod.write_text("BAD = 1  # PLANTED_TY\n", encoding="utf-8")
    assert lint_baseline.main([*gate, base]) == 1
    assert scans.count("base") == 1
    assert scans.count("head") == 2

    # Linked worktrees see the same immutable commit, but the current files are never cached.
    sibling = tmp_path / "sibling"
    _git(repo, "worktree", "add", "--detach", str(sibling), base)
    (sibling / "pkg/mod.py").write_text("BAD = 2  # PLANTED_TY\n", encoding="utf-8")
    assert lint_baseline.main(["--repo", str(sibling), "ty-gate", "--base", base]) == 1
    assert scans.count("base") == 1
    assert scans.count("head") == 3

    project = sibling / "pyproject.toml"
    pin = lint_baseline.pinned_ty_version(sibling)
    project.write_text(project.read_text(encoding="utf-8-sig").replace(f"ty=={pin}", "ty==0.0.1"), encoding="utf-8")
    assert lint_baseline.main(["--repo", str(sibling), "ty-gate", "--base", base]) == 1
    assert scans.count("base") == 2

    _git(repo, "commit", "-qam", "new baseline includes the error")
    mod.write_text("# shifted\nBAD = 1  # PLANTED_TY\n", encoding="utf-8")
    assert lint_baseline.main([*gate, "HEAD"]) == 0
    assert scans.count("base") == 3


@pytest.mark.platforms("posix")
def test_linked_interpreters_share_the_base_but_still_check_each_head(tmp_path, monkeypatch):
    from ty import find_ty_bin

    _isolate_ty_config(tmp_path, monkeypatch)
    repo, base = _init_repo(tmp_path)
    (repo / "pkg/existing.py").write_text('x: int = "existing"\n', encoding="utf-8")
    _git(repo, "commit", "-qam", "existing error")
    base = _git(repo, "rev-parse", "HEAD")
    ignore = tmp_path / "git" / "ignore"
    ignore.parent.mkdir(exist_ok=True)
    ignore.write_text("existing.py\n", encoding="utf-8")
    sibling = tmp_path / "other"
    _git(repo, "worktree", "add", "--detach", str(sibling), base)
    env = {**os.environ, "PATH": str(Path(find_ty_bin()).parent) + os.pathsep + os.environ["PATH"]}
    cache = repo / ".git" / "hermes-ty-bases"
    _git(repo, "sparse-checkout", "set", "--cone", "unrelated")
    (repo / "edit.py").write_text("x = 1\n", encoding="utf-8")
    sparse = subprocess.run(
        [sys.executable, lint_baseline.__file__, "--repo", str(repo), "ty-gate", "--base", base],
        cwd=repo, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=False,
    )
    assert sparse.returncode == 0, sparse.stderr
    assert not cache.exists()
    _git(repo, "sparse-checkout", "disable")
    reports = []
    for tree, code, expected in ((repo, "x: int = 1", 0), (sibling, 'x: int = "bad"', 1)):
        python = tree / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.symlink_to(sys.executable)
        (tree / "pkg/mod.py").write_text(code + "\n", encoding="utf-8")
        result = subprocess.run(
            [str(python), lint_baseline.__file__, "--repo", str(tree), "ty-gate", "--base", base],
            cwd=tree, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=False,
        )
        assert result.returncode == expected, (result.stdout, result.stderr)
        reports.append(cache.stat())
    assert os.path.samestat(*reports)

    # Removing an external ignore rule exposes an existing diagnostic on both sides.
    ignore.unlink()
    (sibling / "pkg/mod.py").write_text("x: int = 2\n", encoding="utf-8")
    result = subprocess.run(
        [str(sibling / ".venv/bin/python"), lint_baseline.__file__, "--repo", str(sibling), "ty-gate", "--base", base],
        cwd=sibling, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)


def test_local_gate_bypasses_warm_cache_with_external_ty_settings(tmp_path, monkeypatch):
    _isolate_ty_config(tmp_path, monkeypatch)
    repo, base = _init_repo(tmp_path)
    _, ty_bin = _make_fake_tools(tmp_path)
    monkeypatch.setattr(lint_baseline, "resolve_ty", lambda repo: [ty_bin])
    scan = Mock(wraps=lint_baseline._run_ty)
    monkeypatch.setattr(lint_baseline, "_run_ty", scan)
    (repo / "pkg/mod.py").write_text("OK = 1\n", encoding="utf-8")
    gate = ["--repo", str(repo), "ty-gate", "--base", base]
    assert lint_baseline.main(gate) == 0

    config = tmp_path / "ty/ty.toml"
    config.parent.mkdir(exist_ok=True)
    config.write_text("[rules]\ninvalid-assignment = 'ignore'\n", encoding="utf-8")
    scan.reset_mock()
    assert lint_baseline.main(gate) == 0
    assert scan.call_count == 2
    explicit = config.rename(tmp_path / "explicit.toml")
    for name, value in (("TY_CONFIG_FILE", str(explicit)), ("TY_UV", "1")):
        scan.reset_mock()
        monkeypatch.setenv(name, value)
        assert lint_baseline.main(gate) == 0
        assert scan.call_count == 2
        monkeypatch.delenv(name)


def test_local_gate_includes_advisory_test_diagnostics_on_both_sides(tmp_path, monkeypatch):
    _isolate_ty_config(tmp_path, monkeypatch)
    monkeypatch.setenv("UV_OFFLINE", "1")
    repo, _ = _init_repo(tmp_path)
    (repo / "tests").mkdir()
    (repo / "tests/helper.py").write_text("BAD: int = 'bad'\n", encoding="utf-8")
    _git(repo, "add", "tests")
    _git(repo, "commit", "-qm", "advisory error")
    (repo / "tests/helper.py").unlink()
    (repo / "tests/new.py").write_text("NEW: str = 42\n", encoding="utf-8")
    _git(repo, "add", "tests")
    run_diff = Mock(wraps=lint_baseline._write_and_run_diff)
    monkeypatch.setattr(lint_baseline, "_write_and_run_diff", run_diff)
    assert lint_baseline.main(["--repo", str(repo), "ty-gate", "--base", "HEAD"]) == 0
    run_diff.assert_called_once()
    for side, path in (("base_ty", "tests/helper.py"), ("head_ty", "tests/new.py")):
        report = json.loads(run_diff.call_args.kwargs[side])
        assert path in {Path(d["location"]["path"]).as_posix() for d in report}


def test_fail_on_new_ty_blocks_regressions_and_grandfathers_existing_renames_warnings_and_excluded(tmp_path):
    repo, _ = _init_repo(tmp_path)
    (repo / "pkg/mod.py").write_text(
        "DUP = 1  # PLANTED_TY\ndef ok() -> int:\n    return 1\n",
        encoding="utf-8",
    )
    _git(repo, "commit", "-q", "-am", "seed preexisting in mod.py")
    base_sha = _git(repo, "rev-parse", "HEAD")

    ruff_bin, ty_bin = _make_fake_tools(tmp_path)
    baseline_dir = tmp_path / "baseline"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "generate", "--out-dir", str(baseline_dir),
    ]) == 0

    gate_flags = [
        "--fail-on-new-ty",
        "--ty-ignore-rule", "import-not-found",
        "--ty-exclude-prefix", "tests",
    ]

    # Pre-existing errors, line shifts, git mv renames, minor warnings, ignored rules, and tests/ stay green.
    _git(repo, "mv", "pkg/existing.py", "pkg/renamed.py")
    (repo / "pkg/mod.py").write_text(
        "# shifted line\nDUP = 1  # PLANTED_TY\n"
        "WARN = 1  # PLANTED_TY_WARN\n"
        "IMP = 1  # PLANTED_TY_IMPORT\n"
        "def ok() -> int:\n    return 2\n",
        encoding="utf-8",
    )
    (repo / "tests").mkdir(exist_ok=True)
    (repo / "tests/test_sample.py").write_text("TEST_ERR = 1  # PLANTED_TY\n", encoding="utf-8")
    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", "clean refactor with rename, warning, ignored rule, and test error")

    out_green = tmp_path / "out-green"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base_sha, "--baseline-dir", str(baseline_dir),
        "--out-dir", str(out_green), *gate_flags,
    ]) == 0

    # Same on cache miss (sparse fallback): rename + preexisting + advisory items stay green.
    out_green_miss = tmp_path / "out-green-miss"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base_sha, "--baseline-dir", str(tmp_path / "no-cache"),
        "--out-dir", str(out_green_miss), *gate_flags,
    ]) == 0

    # Adding a second identical diagnostic in pkg/mod.py is caught (multiset subtraction, not set).
    (repo / "pkg/mod.py").write_text(
        "DUP = 1  # PLANTED_TY\nDUP = 1  # PLANTED_TY\ndef ok() -> int:\n    return 2\n",
        encoding="utf-8",
    )
    _git(repo, "commit", "-q", "-am", "duplicate preexisting error")
    out_dup = tmp_path / "out-dup"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base_sha, "--baseline-dir", str(baseline_dir),
        "--out-dir", str(out_dup), *gate_flags,
    ]) == 1
    dup_summary = (out_dup / "summary.md").read_text(encoding="utf-8-sig")
    assert "Blocking ty regressions (1)" in dup_summary
    assert "pkg/mod.py" in dup_summary


def test_fail_on_new_ty_real_ty_blocks_planted_and_cross_module_errors(tmp_path):
    from ty import find_ty_bin

    repo, _ = _init_repo(tmp_path)
    (repo / "pkg/__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg/legacy.py").write_text("OLD_BAD: int = 'preexisting'\n", encoding="utf-8")
    (repo / "pkg/provider.py").write_text("def get() -> int:\n    return 1\n", encoding="utf-8")
    (repo / "pkg/consumer.py").write_text(
        "from pkg.provider import get\n\nVALUE: int = get()\n", encoding="utf-8"
    )
    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", "base with legacy error and clean provider/consumer")
    base_sha = _git(repo, "rev-parse", "HEAD")

    ruff_bin, _ = _make_fake_tools(tmp_path)
    ty_bin = find_ty_bin()
    baseline_dir = tmp_path / "baseline"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "generate", "--out-dir", str(baseline_dir),
    ]) == 0

    # Clean edit passes while pkg/legacy.py keeps its pre-existing invalid-assignment.
    (repo / "pkg/provider.py").write_text("def get() -> int:\n    return 2\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "clean edit")
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base_sha, "--baseline-dir", str(baseline_dir),
        "--out-dir", str(tmp_path / "out-clean"), "--fail-on-new-ty",
    ]) == 0

    # Bug 1 (obvious): direct invalid-assignment fails on both cache hit and cache miss.
    (repo / "pkg/provider.py").write_text(
        "def get() -> int:\n    bad: int = 'oops'\n    return 2\n", encoding="utf-8"
    )
    _git(repo, "commit", "-q", "-am", "planted direct invalid-assignment")
    for label, bdir in (("hit", baseline_dir), ("miss", tmp_path / "no-cache")):
        out_dir = tmp_path / f"out-direct-{label}"
        assert lint_baseline.main([
            "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
            "diff", "--base-sha", base_sha, "--baseline-dir", str(bdir),
            "--out-dir", str(out_dir), "--fail-on-new-ty",
        ]) == 1, label
        assert "invalid-assignment" in (out_dir / "summary.md").read_text(encoding="utf-8-sig")

    # Bug 2 (subtle cross-module): provider changes return type -> untouched consumer breaks
    # on BOTH cache hit and cache miss (full ty diff catches untouched callers on miss too).
    (repo / "pkg/provider.py").write_text("def get() -> str:\n    return 'oops'\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "cross-module return type regression")
    for label, bdir in (("hit", baseline_dir), ("miss", tmp_path / "no-cache")):
        out_cross = tmp_path / f"out-cross-{label}"
        assert lint_baseline.main([
            "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
            "diff", "--base-sha", base_sha, "--baseline-dir", str(bdir),
            "--out-dir", str(out_cross), "--ty-gate",
        ]) == 1, label
        cross_summary = (out_cross / "summary.md").read_text(encoding="utf-8-sig")
        assert "pkg/consumer.py" in cross_summary and "invalid-assignment" in cross_summary

    # Local `ty-gate` subcommand (used by scripts/check) enforces the same gate policy.
    assert lint_baseline.main([
        "--repo", str(repo), "--ty-bin", ty_bin, "ty-gate", "--base", base_sha, "--head", "HEAD",
    ]) == 1


def test_changed_ty_gate_checks_changed_files_only_and_says_ci_judges_importers(tmp_path, monkeypatch, capsys):
    """`ty-gate --changed` blocks errors in changed files; importers, deletions and renames are CI's."""
    from ty import find_ty_bin

    repo, _ = _init_repo(tmp_path)
    (repo / "pkg/__init__.py").write_text("from .provider import get\n", encoding="utf-8")
    (repo / "pkg/provider.py").write_text("def get() -> int:\n    return 1\n", encoding="utf-8")
    (repo / "app.py").write_text("from pkg import get\n\nX: int = get()\n", encoding="utf-8")
    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", "provider and a caller")
    base = _git(repo, "rev-parse", "HEAD")
    scanned = []
    run_ty = lint_baseline._run_ty

    def record(cwd, files, *args, **kwargs):
        if cwd == repo:
            scanned.append(files)
        return run_ty(cwd, files, *args, **kwargs)

    monkeypatch.setattr(lint_baseline, "_run_ty", record)
    gate = ["--repo", str(repo), "--ty-bin", find_ty_bin(), "ty-gate", "--base", base]
    provider = repo / "pkg/provider.py"
    provider.write_text("def get() -> str:\n    return 'x'\n", encoding="utf-8")
    # The caller's new error is CI's to find; the local verdict says so instead of claiming parity.
    assert lint_baseline.main([*gate, "--changed"]) == 0 and scanned[-1] == ["pkg/provider.py"]
    assert lint_baseline.CHANGED_TY_NOTE in capsys.readouterr().out
    assert lint_baseline.main(gate) == 1 and scanned[-1] is None
    provider.write_text("def get() -> int:\n    return 'x'\n", encoding="utf-8")  # an error in the changed file
    assert lint_baseline.main([*gate, "--changed"]) == 1
    _git(repo, "checkout", "-q", "--", ".")
    provider.unlink()  # a deletion-only diff skips locally rather than reading as checked
    capsys.readouterr()
    assert lint_baseline.main([*gate, "--changed"]) == 0
    assert "skipped" in (out := capsys.readouterr().out) and lint_baseline.CHANGED_TY_NOTE in out
    (repo / "app.py").write_text("X: int = 'x'\n", encoding="utf-8")  # a deletion beside a real error
    assert lint_baseline.main([*gate, "--changed"]) == 1
    for path in ("pyproject.toml", ".gitignore", "pkg/provider.pyi"):  # edits that reach every file
        assert lint_baseline._changed_ty_targets(repo, [gitio.Change("M", path, path)]) is None, path


def test_ty_gate_catches_pyi_only_and_gitignore_changes_across_warm_cold_and_local(tmp_path):
    from ty import find_ty_bin

    ty_bin = find_ty_bin()
    ruff_bin, _ = _make_fake_tools(tmp_path)

    # 1a: .pyi-only return-type change breaking an unchanged caller must fail consistently
    # across warm cache, cold cache miss, and local ty-gate.
    repo, _ = _init_repo(tmp_path / "pyi")
    (repo / "pkg/__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg/stub.py").write_text("def get():\n    return 1\n", encoding="utf-8")
    (repo / "pkg/stub.pyi").write_text("def get() -> int: ...\n", encoding="utf-8")
    (repo / "pkg/caller.py").write_text("from pkg.stub import get\n\nVAL: int = get()\n", encoding="utf-8")
    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", "typed stub + caller")
    base_sha = _git(repo, "rev-parse", "HEAD")

    baseline_dir = tmp_path / "pyi-baseline"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "generate", "--out-dir", str(baseline_dir),
    ]) == 0

    (repo / "pkg/stub.pyi").write_text("def get() -> str: ...\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "pyi-only breaking return type")

    for label, bdir in (("warm", baseline_dir), ("cold", tmp_path / "pyi-nocache")):
        out = tmp_path / f"out-pyi-{label}"
        assert lint_baseline.main([
            "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
            "diff", "--base-sha", base_sha, "--baseline-dir", str(bdir),
            "--out-dir", str(out), "--ty-gate",
        ]) == 1, label
        assert "pkg/caller.py" in (out / "summary.md").read_text(encoding="utf-8-sig")
    assert lint_baseline.main([
        "--repo", str(repo), "--ty-bin", ty_bin, "ty-gate", "--base", base_sha, "--head", "HEAD",
    ]) == 1

    # 1b: Removing a .gitignore entry that exposes an already-tracked Python file with an error
    # must fail consistently across warm cache, cold cache miss, and local ty-gate.
    repo2, _ = _init_repo(tmp_path / "ignore")
    (repo2 / ".gitignore").write_text("pkg/hidden.py\n", encoding="utf-8")
    (repo2 / "pkg/hidden.py").write_text("BAD: int = 'oops'\n", encoding="utf-8")
    _git(repo2, "add", ".gitignore")
    _git(repo2, "add", "-f", "pkg/hidden.py")
    _git(repo2, "commit", "-q", "-m", "tracked file hidden by gitignore")
    base2 = _git(repo2, "rev-parse", "HEAD")

    baseline2 = tmp_path / "ignore-baseline"
    assert lint_baseline.main([
        "--repo", str(repo2), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "generate", "--out-dir", str(baseline2),
    ]) == 0

    (repo2 / ".gitignore").write_text("", encoding="utf-8")
    _git(repo2, "commit", "-q", "-am", "unignore tracked python file")

    for label, bdir in (("warm", baseline2), ("cold", tmp_path / "ignore-nocache")):
        out = tmp_path / f"out-ignore-{label}"
        assert lint_baseline.main([
            "--repo", str(repo2), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
            "diff", "--base-sha", base2, "--baseline-dir", str(bdir),
            "--out-dir", str(out), "--ty-gate",
        ]) == 1, label
        assert "pkg/hidden.py" in (out / "summary.md").read_text(encoding="utf-8-sig")
    assert lint_baseline.main([
        "--repo", str(repo2), "--ty-bin", ty_bin, "ty-gate", "--base", base2, "--head", "HEAD",
    ]) == 1


def test_advisory_diagnostics_never_grandfather_blocking_errors(tmp_path):
    from ty import find_ty_bin

    ty_bin = find_ty_bin()
    ruff_bin, _ = _make_fake_tools(tmp_path)

    # 2a: Promoting an existing warning (minor) to an error (major) must block.
    repo, _ = _init_repo(tmp_path / "promote")
    (repo / "pkg/call.py").write_text(
        "def f(a: int) -> int:\n    return a\n\nRES = f(a=1, bogus=2)\n", encoding="utf-8"
    )
    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", "base with unknown-argument warning")
    base_sha = _git(repo, "rev-parse", "HEAD")

    pyproject = (repo / "pyproject.toml").read_text(encoding="utf-8-sig")
    assert 'unknown-argument = "warn"' in pyproject
    (repo / "pyproject.toml").write_text(
        pyproject.replace('unknown-argument = "warn"', 'unknown-argument = "error"'),
        encoding="utf-8",
    )
    _git(repo, "commit", "-q", "-am", "promote unknown-argument from warn to error")
    out_promote = tmp_path / "out-promote"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base_sha, "--baseline-dir", str(tmp_path / "no-cache"),
        "--out-dir", str(out_promote), "--ty-gate",
    ]) == 1
    assert "unknown-argument" in (out_promote / "summary.md").read_text(encoding="utf-8-sig")

    # 2b: Moving a file with an error from tests/ into production must block (base classified
    # on its original tests/ path before applying rename mappings).
    repo2, _ = _init_repo(tmp_path / "tests-to-prod")
    (repo2 / "tests").mkdir(exist_ok=True)
    (repo2 / "tests/helper.py").write_text("BAD: int = 'from-tests'\n", encoding="utf-8")
    _git(repo2, "add", "--all")
    _git(repo2, "commit", "-q", "-m", "error in tests/")
    base2 = _git(repo2, "rev-parse", "HEAD")

    baseline2 = tmp_path / "tests-baseline"
    assert lint_baseline.main([
        "--repo", str(repo2), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "generate", "--out-dir", str(baseline2),
    ]) == 0

    _git(repo2, "mv", "tests/helper.py", "pkg/helper.py")
    _git(repo2, "commit", "-q", "-m", "move error from tests/ to production")
    for label, bdir in (("warm", baseline2), ("cold", tmp_path / "tests-nocache")):
        out = tmp_path / f"out-t2p-{label}"
        assert lint_baseline.main([
            "--repo", str(repo2), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
            "diff", "--base-sha", base2, "--baseline-dir", str(bdir),
            "--out-dir", str(out), "--ty-gate",
        ]) == 1, label
        assert "pkg/helper.py" in (out / "summary.md").read_text(encoding="utf-8-sig")


def test_ty_analysis_env_pinned_identically_across_base_head_and_entry_points(tmp_path, monkeypatch):
    from ty import find_ty_bin

    ty_bin = find_ty_bin()
    ruff_bin, _ = _make_fake_tools(tmp_path)

    repo, _ = _init_repo(tmp_path / "envpin")
    (repo / "pkg/client.py").write_text(
        "import fake_openai\n\nfake_openai.client(api_key=123)\n", encoding="utf-8"
    )
    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", "base with preexisting bad third-party call")
    base_sha = _git(repo, "rev-parse", "HEAD")

    # Install typed fake_openai ONLY in the head checkout's .venv (and ambient VIRTUAL_ENV/PYTHONPATH).
    venv_dir = repo / ".venv"
    (venv_dir / "pyvenv.cfg").parent.mkdir(parents=True, exist_ok=True)
    (venv_dir / "pyvenv.cfg").write_text(
        f"home = {Path(sys.executable).parent}\ninclude-system-site-packages = false\n",
        encoding="utf-8",
    )
    sp_posix = venv_dir / "lib" / "python3.13" / "site-packages"
    for sp in (sp_posix, venv_dir / "Lib" / "site-packages"):
        sp.mkdir(parents=True, exist_ok=True)
        (sp / "fake_openai.py").write_text("def client(api_key: str) -> None:\n    pass\n", encoding="utf-8")
    monkeypatch.setenv("VIRTUAL_ENV", str(venv_dir))
    monkeypatch.setenv("PYTHONPATH", str(sp_posix))

    # Comment-only edit must NOT fail even though only head has .venv (both sides use the same pinned env).
    (repo / "pkg/client.py").write_text(
        "# comment-only edit\nimport fake_openai\n\nfake_openai.client(api_key=123)\n",
        encoding="utf-8",
    )
    _git(repo, "commit", "-q", "-am", "comment-only edit")

    for cmd in (
        ["diff", "--base-sha", base_sha, "--baseline-dir", str(tmp_path / "no-cache"),
         "--out-dir", str(tmp_path / "out-default"), "--ty-gate"],
        ["ty-gate", "--base", base_sha, "--head", "HEAD"],
    ):
        assert lint_baseline.main(["--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin, *cmd]) == 0

    # Explicit --ty-python pins BOTH base and head to venv_dir:
    # 1) Unchanged bad call still passes (pre-existing on both base and head).
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "--ty-python", str(venv_dir),
        "ty-gate", "--base", base_sha, "--head", "HEAD",
    ]) == 0

    # 2) Introducing a NEW bad argument type against fake_openai fails with --ty-python.
    (repo / "pkg/client.py").write_text(
        "# comment-only edit\nimport fake_openai\n\n"
        "fake_openai.client(api_key=123)\n"
        "fake_openai.client(api_key=456)\n",
        encoding="utf-8",
    )
    _git(repo, "commit", "-q", "-am", "new bad third-party arg")
    out_typed = tmp_path / "out-typed"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "--ty-python", str(venv_dir),
        "diff", "--base-sha", base_sha, "--baseline-dir", str(tmp_path / "no-cache"),
        "--out-dir", str(out_typed), "--ty-gate",
    ]) == 1
    assert "pkg/client.py:5:" in (out_typed / "summary.md").read_text(encoding="utf-8-sig")


def test_forwarding_shim_move_preserves_ty_baseline(tmp_path):
    from ty import find_ty_bin

    ty_bin = find_ty_bin()
    ruff_bin, _ = _make_fake_tools(tmp_path)

    repo, _ = _init_repo(tmp_path / "shim")
    (repo / "hermes_agent/compat").mkdir(parents=True)
    (repo / "hermes_agent/compat/moves.py").write_text("MOVES: dict[str, str] = {}\n", encoding="utf-8")
    (repo / "pkg/old_mod.py").write_text(
        "OLD_BAD: int = 'preexisting'\ndef ok() -> int:\n    return 1\n", encoding="utf-8"
    )
    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", "base with old_mod error")
    base_sha = _git(repo, "rev-parse", "HEAD")

    baseline_dir = tmp_path / "shim-baseline"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "generate", "--out-dir", str(baseline_dir),
    ]) == 0

    # Move pkg/old_mod.py -> pkg/new_mod.py and leave a forwarding shim at pkg/old_mod.py
    # (git sees A pkg/new_mod.py + M pkg/old_mod.py, not R).
    (repo / "pkg/new_mod.py").write_text(
        "OLD_BAD: int = 'preexisting'\ndef ok() -> int:\n    return 1\n", encoding="utf-8"
    )
    (repo / "pkg/old_mod.py").write_text(
        "from pkg.new_mod import *  # noqa: F403\n", encoding="utf-8"
    )
    (repo / "hermes_agent/compat/moves.py").write_text(
        'MOVES: dict[str, str] = {"pkg.old_mod": "pkg.new_mod"}\n', encoding="utf-8"
    )
    (repo / ".gitattributes").write_text(
        "# BEGIN shims (generated by scripts/move/generate_shims.py; do not edit)\n"
        "/pkg/old_mod.py linguist-generated=true\n"
        "# END shims\n",
        encoding="utf-8",
    )
    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", "move old_mod to new_mod with forwarding shim")

    for label, bdir in (("warm", baseline_dir), ("cold", tmp_path / "shim-nocache")):
        out = tmp_path / f"out-shim-{label}"
        assert lint_baseline.main([
            "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
            "diff", "--base-sha", base_sha, "--baseline-dir", str(bdir),
            "--out-dir", str(out), "--ty-gate",
        ]) == 0, label
    assert lint_baseline.main([
        "--repo", str(repo), "--ty-bin", ty_bin, "ty-gate", "--base", base_sha, "--head", "HEAD",
    ]) == 0

    # Adding a brand-new error to the moved file still fails and points to the new line.
    (repo / "pkg/new_mod.py").write_text(
        "OLD_BAD: int = 'preexisting'\nNEW_BAD: int = 'regression'\ndef ok() -> int:\n    return 1\n",
        encoding="utf-8",
    )
    _git(repo, "commit", "-q", "-am", "new error after shim move")
    out_reg = tmp_path / "out-shim-reg"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base_sha, "--baseline-dir", str(baseline_dir),
        "--out-dir", str(out_reg), "--ty-gate",
    ]) == 1
    assert "pkg/new_mod.py:2:" in (out_reg / "summary.md").read_text(encoding="utf-8-sig")


def test_ty_gate_missing_ty_exits_2_without_traceback(tmp_path, monkeypatch, capsys):
    repo, base_sha = _init_repo(tmp_path / "missing-ty")
    (repo / "pkg/mod.py").write_text("def ok() -> int:\n    return 2\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "change file")

    def _boom(_repo: Path) -> list[str]:
        raise RuntimeError("ty gate needs ty 1.1.0; found none.")

    monkeypatch.setattr(lint_baseline, "resolve_ty", _boom)
    rc = lint_baseline.main(["--repo", str(repo), "ty-gate", "--base", base_sha, "--head", "HEAD"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "ty gate failed: ty gate needs ty 1.1.0; found none." in captured.err
    assert "Traceback" not in captured.err
