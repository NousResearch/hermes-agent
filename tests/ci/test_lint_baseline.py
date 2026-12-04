"""Behaviour tests for scripts/ci/lint_baseline.py (cached baseline + sparse fallback)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.ci import lint_baseline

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


def _make_fake_tools(tmp_path: Path) -> tuple[str, str]:
    """Deterministic fake ruff and ty binaries that flag explicit marker tokens."""
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir(exist_ok=True)
    ruff_bin = bin_dir / "fake-ruff.py"
    ty_bin = bin_dir / "fake-ty.py"
    ruff_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "if '--version' in args:\n"
        "    print('ruff 0.15.13')\n"
        "    sys.exit(0)\n"
        "files = args[args.index('--') + 1:] if '--' in args else [str(p) for p in pathlib.Path('.').rglob('*.py')]\n"
        "out = []\n"
        "for rel in files:\n"
        "    p = pathlib.Path(rel)\n"
        "    if not p.is_file(): continue\n"
        "    for i, line in enumerate(p.read_text(encoding='utf-8-sig').splitlines(), 1):\n"
        "        if 'PLANTED_RUFF' in line:\n"
        "            out.append({'code': 'F841', 'filename': str(p.resolve()), 'location': {'row': i}, 'message': line.split('=')[0].strip()})\n"
        "print(json.dumps(out))\n",
        encoding="utf-8",
    )
    ty_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "if '--version' in args:\n"
        "    print('ty 1.1.0')\n"
        "    sys.exit(0)\n"
        "files = args[args.index('--') + 1:] if '--' in args else [str(p) for p in pathlib.Path('.').rglob('*.py')]\n"
        "out = []\n"
        "for rel in files:\n"
        "    p = pathlib.Path(rel)\n"
        "    if not p.is_file(): continue\n"
        "    for i, line in enumerate(p.read_text(encoding='utf-8-sig').splitlines(), 1):\n"
        "        if 'PLANTED_TY_WARN' in line:\n"
        "            out.append({'check_name': 'deprecated', 'severity': 'minor', 'location': {'path': p.as_posix(), 'positions': {'begin': {'line': i}}}, 'description': line.split('=')[0].strip()})\n"
        "        elif 'PLANTED_TY_IMPORT' in line:\n"
        "            out.append({'check_name': 'import-not-found', 'severity': 'major', 'location': {'path': p.as_posix(), 'positions': {'begin': {'line': i}}}, 'description': line.split('=')[0].strip()})\n"
        "        elif 'PLANTED_TY' in line:\n"
        "            out.append({'check_name': 'invalid-assignment', 'severity': 'major', 'location': {'path': p.as_posix(), 'positions': {'begin': {'line': i}}}, 'description': line.split('=')[0].strip()})\n"
        "print(json.dumps(out))\n",
        encoding="utf-8",
    )
    ruff_bin.chmod(0o755)
    ty_bin.chmod(0o755)
    if sys.platform == "win32":
        ruff_cmd = bin_dir / "fake-ruff.cmd"
        ty_cmd = bin_dir / "fake-ty.cmd"
        ruff_cmd.write_text(f'@"{sys.executable}" "{ruff_bin}" %*\r\n', encoding="utf-8")
        ty_cmd.write_text(f'@"{sys.executable}" "{ty_bin}" %*\r\n', encoding="utf-8")
        return str(ruff_cmd), str(ty_cmd)
    return str(ruff_bin), str(ty_bin)


def _init_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    shutil.copy2(REPO / "pyproject.toml", repo / "pyproject.toml")
    shutil.copy2(REPO / "ruff.toml", repo / "ruff.toml")
    (repo / "scripts").mkdir()
    shutil.copy2(REPO / "scripts/lint_diff.py", repo / "scripts/lint_diff.py")
    (repo / "pkg").mkdir()
    (repo / "pkg/existing.py").write_text("X = 1  # PLANTED_RUFF PLANTED_TY\n", encoding="utf-8")
    (repo / "pkg/mod.py").write_text("def ok() -> int:\n    return 1\n", encoding="utf-8")
    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", "base")
    return repo, _git(repo, "rev-parse", "HEAD")


def _make_failing_tool(tmp_path: Path, name: str, body: str) -> str:
    tool = tmp_path / f"{name}.py"
    tool.write_text("#!/usr/bin/env python3\n" + body, encoding="utf-8")
    tool.chmod(0o755)
    if sys.platform == "win32":
        cmd = tmp_path / f"{name}.cmd"
        cmd.write_text(f'@"{sys.executable}" "{tool}" %*\r\n', encoding="utf-8")
        return str(cmd)
    return str(tool)


def test_cached_baseline_diff_ignores_preexisting_and_flags_planted_errors(tmp_path):
    repo, base_sha = _init_repo(tmp_path)
    ruff_bin, ty_bin = _make_fake_tools(tmp_path)
    baseline_dir = tmp_path / "baseline"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "generate", "--out-dir", str(baseline_dir),
    ]) == 0
    meta = json.loads((baseline_dir / "meta.json").read_text(encoding="utf-8-sig"))
    assert meta["sha"] == base_sha
    assert meta["ty_version"] == lint_baseline.pinned_ty_version(repo)

    # Clean PR change reports no new issues against cached baseline (pre-existing stay unchanged).
    (repo / "pkg/mod.py").write_text("def ok() -> int:\n    return 2\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "clean")
    out_clean = tmp_path / "out-clean"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base_sha, "--baseline-dir", str(baseline_dir),
        "--out-dir", str(out_clean),
    ]) == 0
    clean_summary = (out_clean / "summary.md").read_text(encoding="utf-8-sig")
    assert "cached main baseline" in clean_summary
    assert clean_summary.count("**🆕 New issues:** none") == 2

    # Planted ruff + ty errors are surfaced as new issues.
    (repo / "pkg/mod.py").write_text("def bad() -> int:\n    a = 1  # PLANTED_RUFF\n    b: int = 'x'  # PLANTED_TY\n    return 0\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "planted")
    out_bad = tmp_path / "out-bad"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base_sha, "--baseline-dir", str(baseline_dir),
        "--out-dir", str(out_bad),
    ]) == 0
    summary = (out_bad / "summary.md").read_text(encoding="utf-8-sig")
    assert summary.count("**🆕 New issues (1):**") == 2
    assert "F841" in summary and "invalid-assignment" in summary


def test_sparse_fallback_on_cache_miss_subtracts_preexisting_and_catches_new(tmp_path):
    repo, _ = _init_repo(tmp_path)
    # Seed a pre-existing warning inside the same file the PR will modify.
    (repo / "pkg/mod.py").write_text(
        "OLD_WARN = 1  # PLANTED_RUFF PLANTED_TY\ndef ok() -> int:\n    return 1\n",
        encoding="utf-8",
    )
    _git(repo, "commit", "-q", "-am", "base with preexisting in mod.py")
    base_sha = _git(repo, "rev-parse", "HEAD")

    ruff_bin, ty_bin = _make_fake_tools(tmp_path)
    empty_cache = tmp_path / "empty-baseline"

    # Modifying pkg/mod.py without adding new warnings subtracts OLD_WARN as unchanged.
    (repo / "pkg/mod.py").write_text(
        "OLD_WARN = 1  # PLANTED_RUFF PLANTED_TY\ndef ok() -> int:\n    return 2\n",
        encoding="utf-8",
    )
    _git(repo, "commit", "-q", "-am", "clean edit keeping preexisting")
    out_clean = tmp_path / "out-miss-clean"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base_sha, "--baseline-dir", str(empty_cache),
        "--out-dir", str(out_clean),
    ]) == 0
    clean_summary = (out_clean / "summary.md").read_text(encoding="utf-8-sig")
    assert "**Unchanged:** 1 pre-existing issues carried over." in clean_summary
    assert clean_summary.count("**🆕 New issues:** none") == 2
    assert "not repository-wide" in clean_summary

    # Adding new ruff + ty errors surfaces both as new issues.
    (repo / "pkg/mod.py").write_text(
        "OLD_WARN = 1  # PLANTED_RUFF PLANTED_TY\n"
        "def bad() -> int:\n    a = 1  # PLANTED_RUFF\n    b: int = 'x'  # PLANTED_TY\n    return 0\n",
        encoding="utf-8",
    )
    _git(repo, "commit", "-q", "-am", "planted")
    out_miss = tmp_path / "out-miss"
    rc = lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base_sha, "--baseline-dir", str(empty_cache),
        "--out-dir", str(out_miss),
    ])
    assert rc == 0
    summary = (out_miss / "summary.md").read_text(encoding="utf-8-sig")
    assert "sparse touched-files fallback" in summary
    assert summary.count("**🆕 New issues (1):**") == 2
    assert "F841" in summary and "invalid-assignment" in summary
    assert _git(repo, "status", "--short") == ""


def test_cache_miss_base_ty_scan_resolves_imports_from_base_tree_only(tmp_path):
    from ty import find_ty_bin

    repo, _ = _init_repo(tmp_path)
    (repo / "pkg/__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg/provider.py").write_text("def get() -> int:\n    return 1\n", encoding="utf-8")
    (repo / "pkg/consumer.py").write_text(
        "from pkg.provider import get\n\nVALUE: int = get()\n", encoding="utf-8"
    )
    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", "typed provider + consumer")
    base_sha = _git(repo, "rev-parse", "HEAD")

    # The provider's return type changes; the consumer only gets a comment. The consumer's
    # invalid-assignment is new in HEAD, so the base scan must import the base provider.
    (repo / "pkg/provider.py").write_text("def get() -> str:\n    return 'a'\n", encoding="utf-8")
    (repo / "pkg/consumer.py").write_text(
        "# comment-only change\nfrom pkg.provider import get\n\nVALUE: int = get()\n", encoding="utf-8"
    )
    _git(repo, "commit", "-q", "-am", "provider returns str")

    ruff_bin, _ = _make_fake_tools(tmp_path)
    out = tmp_path / "out"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", find_ty_bin(),
        "diff", "--base-sha", base_sha, "--baseline-dir", str(tmp_path / "no-cache"),
        "--out-dir", str(out),
    ]) == 0
    head_ty = json.loads((out / "head/ty.json").read_text(encoding="utf-8-sig"))
    base_ty = json.loads((out / "base/ty.json").read_text(encoding="utf-8-sig"))
    assert [d["check_name"] for d in head_ty] == ["invalid-assignment"]
    assert base_ty == []
    assert "**🆕 New issues (1):**" in (out / "summary.md").read_text(encoding="utf-8-sig")
    assert _git(repo, "status", "--short") == ""
    assert _git(repo, "worktree", "list").count("\n") == 0


@pytest.mark.parametrize("cfg", ["ty.toml", ".ruff.toml", "pkg/ruff.toml", "pkg/pyproject.toml"])
def test_any_discovered_lint_config_change_forces_full_comparison(tmp_path, cfg):
    repo, base_sha = _init_repo(tmp_path)
    ruff_bin, ty_bin = _make_fake_tools(tmp_path)
    baseline_dir = tmp_path / "baseline"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "generate", "--out-dir", str(baseline_dir),
    ]) == 0
    base_key = lint_baseline.compute_key(repo, base_sha)["key"]

    (repo / cfg).write_text("# config discovered by ruff or ty\n", encoding="utf-8")
    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", f"add {cfg}")
    # The PR's cache key differs, and a baseline restored anyway is not trusted.
    assert lint_baseline.compute_key(repo, base_sha)["key"] != base_key
    out = tmp_path / "out"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base_sha, "--baseline-dir", str(baseline_dir),
        "--out-dir", str(out),
    ]) == 0
    assert "full diff (lint config changed" in (out / "summary.md").read_text(encoding="utf-8-sig")


def test_baseline_key_ty_pin_and_rejects_failed_or_invalid_scans(tmp_path, capsys):
    repo, base_sha = _init_repo(tmp_path)
    pinned = lint_baseline.pinned_ty_version(repo)
    assert lint_baseline.main(["--repo", str(repo), "ty-pin"]) == 0
    assert capsys.readouterr().out.strip() == f"ty=={pinned}"

    k1 = lint_baseline.compute_key(repo, base_sha)["key"]
    assert f"-ty{pinned}-" in k1
    k_ty = lint_baseline.compute_key(repo, base_sha, "9.9.9")["key"]
    assert k1 != k_ty
    (repo / "ruff.toml").write_text((repo / "ruff.toml").read_text(encoding="utf-8-sig") + "\n# tweak\n", encoding="utf-8")
    k_cfg = lint_baseline.compute_key(repo, base_sha)["key"]
    assert k1 != k_cfg

    # A failing checker aborts baseline generation instead of caching an empty baseline.
    bad_exit = _make_failing_tool(tmp_path, "fail_exit", "import sys\nsys.exit(2)\n")
    out_dir = tmp_path / "failed-baseline"
    with pytest.raises(RuntimeError, match="failed"):
        lint_baseline.main([
            "--repo", str(repo), "--ruff-bin", bad_exit, "--ty-bin", bad_exit,
            "generate", "--out-dir", str(out_dir),
        ])
    assert not (out_dir / "meta.json").exists()

    # A crashed or malformed head scan during diff must never report 0 diagnostics or fixed issues.
    ruff_bin, ty_bin = _make_fake_tools(tmp_path)
    _git(repo, "checkout", "--", "ruff.toml")
    baseline_dir = tmp_path / "good-baseline"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "generate", "--out-dir", str(baseline_dir),
    ]) == 0
    (repo / "pkg/mod.py").write_text("def ok() -> int:\n    return 3\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "head change")

    bad_json = _make_failing_tool(tmp_path, "bad_json", "print('{not json')\n")
    empty_out = _make_failing_tool(tmp_path, "empty_out", "pass\n")
    for label, broken_ty in (("exit", bad_exit), ("json", bad_json), ("empty", empty_out)):
        diff_out = tmp_path / f"diff-fail-{label}"
        rc = lint_baseline.main([
            "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", broken_ty,
            "diff", "--base-sha", base_sha, "--baseline-dir", str(baseline_dir),
            "--out-dir", str(diff_out),
        ])
        assert rc == 2, label
        summary = (diff_out / "summary.md").read_text(encoding="utf-8-sig")
        assert "Lint report unavailable" in summary
        assert "Fixed issues" not in summary
        assert not (diff_out / "head" / "ty.json").exists()

    # Multiline or shell-metacharacter version pins in pyproject.toml are rejected.
    bad_repo = tmp_path / "bad-pin-repo"
    bad_repo.mkdir()
    (bad_repo / "pyproject.toml").write_text(
        '[dependency-groups]\ndev = [\'\'\'ty==1.1.0\nsha=injected"; echo pwned\'\'\', "ruff==0.15.22"]\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid ty version pin"):
        lint_baseline.pinned_ty_version(bad_repo)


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
