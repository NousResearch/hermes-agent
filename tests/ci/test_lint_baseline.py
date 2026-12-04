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
    repo.mkdir(parents=True)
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


def test_location_aware_diff_prevents_masking_and_annotates_new_line(tmp_path, monkeypatch, capfd):
    from ty import find_ty_bin

    ty_bin = find_ty_bin()
    ruff_bin, _ = _make_fake_tools(tmp_path)

    # 3a: Fixing one invalid-assignment and adding an unrelated identical one elsewhere must fail.
    repo, _ = _init_repo(tmp_path / "swap")
    (repo / "pkg/mod.py").write_text(
        "def first() -> int:\n"
        "    a: int = 'x'\n"
        "    return 1\n"
        "\n"
        "def second() -> int:\n"
        "    return 2\n",
        encoding="utf-8",
    )
    _git(repo, "commit", "-q", "-am", "base with error in first()")
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "pkg/mod.py").write_text(
        "def first() -> int:\n"
        "    a: int = 1\n"
        "    return a\n"
        "\n"
        "def second() -> int:\n"
        "    b: int = 'x'\n"
        "    return 2\n",
        encoding="utf-8",
    )
    _git(repo, "commit", "-q", "-am", "fix first(), add identical error in second()")
    out_swap = tmp_path / "out-swap"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base_sha, "--baseline-dir", str(tmp_path / "no-cache"),
        "--out-dir", str(out_swap), "--ty-gate",
    ]) == 1
    assert "pkg/mod.py:6:" in (out_swap / "summary.md").read_text(encoding="utf-8-sig")

    # 3b: Keeping the old error and adding a new identical one ABOVE it must annotate the NEW line.
    repo2, _ = _init_repo(tmp_path / "above")
    (repo2 / "pkg/mod.py").write_text(
        "def first() -> int:\n"
        "    return 1\n"
        "\n"
        "def second() -> int:\n"
        "    b: int = 'x'\n"
        "    return 2\n",
        encoding="utf-8",
    )
    _git(repo2, "commit", "-q", "-am", "base with error on line 5")
    base2 = _git(repo2, "rev-parse", "HEAD")

    (repo2 / "pkg/mod.py").write_text(
        "def first() -> int:\n"
        "    a: int = 'x'\n"
        "    return 1\n"
        "\n"
        "def second() -> int:\n"
        "    b: int = 'x'\n"
        "    return 2\n",
        encoding="utf-8",
    )
    _git(repo2, "commit", "-q", "-am", "insert identical error at line 2 above surviving line 6")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    out_above = tmp_path / "out-above"
    capfd.readouterr()
    assert lint_baseline.main([
        "--repo", str(repo2), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base2, "--baseline-dir", str(tmp_path / "no-cache"),
        "--out-dir", str(out_above), "--ty-gate",
    ]) == 1
    captured = capfd.readouterr()
    assert "::error file=pkg/mod.py,line=2,title=ty (invalid-assignment)::" in captured.out
    assert "::error file=pkg/mod.py,line=6," not in captured.out
    summary_above = (out_above / "summary.md").read_text(encoding="utf-8-sig")
    assert "pkg/mod.py:2:" in summary_above
    assert "pkg/mod.py:6:" not in summary_above.split("## ruff")[0]

    # 3c: Adding a comment or whitespace edit on a line with a pre-existing error stays grandfathered.
    repo3, _ = _init_repo(tmp_path / "comment-same-line")
    (repo3 / "pkg/mod.py").write_text("BAD: int = 'x'\n", encoding="utf-8")
    _git(repo3, "commit", "-q", "-am", "base error")
    base3 = _git(repo3, "rev-parse", "HEAD")

    (repo3 / "pkg/mod.py").write_text("BAD: int = 'x'  # pre-existing explanation\n", encoding="utf-8")
    _git(repo3, "commit", "-q", "-am", "comment-only edit on error line")
    assert lint_baseline.main([
        "--repo", str(repo3), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base3, "--baseline-dir", str(tmp_path / "no-cache"),
        "--out-dir", str(tmp_path / "out-comment"), "--ty-gate",
    ]) == 0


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


def test_hunk_aware_diff_grandfathers_edited_and_split_error_lines_while_catching_new_errors(tmp_path):
    from ty import find_ty_bin

    ty_bin = find_ty_bin()
    ruff_bin, _ = _make_fake_tools(tmp_path)

    # (a) Editing a line that already holds an error (`x = lambda _t: False` -> `x = (lambda _t: False)`).
    repo, _ = _init_repo(tmp_path / "edit-line")
    (repo / "pkg/mod.py").write_text(
        "def ok() -> int:\n"
        "    x: int = lambda _t: False\n"
        "    return 1\n",
        encoding="utf-8",
    )
    _git(repo, "commit", "-q", "-am", "base with error on lambda line")
    base_sha = _git(repo, "rev-parse", "HEAD")

    baseline_dir = tmp_path / "edit-baseline"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "generate", "--out-dir", str(baseline_dir),
    ]) == 0

    (repo / "pkg/mod.py").write_text(
        "def ok() -> int:\n"
        "    x: int = (lambda _t: False)\n"
        "    return 1\n",
        encoding="utf-8",
    )
    _git(repo, "commit", "-q", "-am", "parenthesize existing error line")
    for label, bdir in (("warm", baseline_dir), ("cold", tmp_path / "edit-nocache")):
        assert lint_baseline.main([
            "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
            "diff", "--base-sha", base_sha, "--baseline-dir", str(bdir),
            "--out-dir", str(tmp_path / f"out-edit-{label}"), "--ty-gate",
        ]) == 0, label
    assert lint_baseline.main([
        "--repo", str(repo), "--ty-bin", ty_bin, "ty-gate", "--base", base_sha, "--head", "HEAD",
    ]) == 0

    # (b) Splitting an error line into two lines stays grandfathered in the same hunk.
    repo2, _ = _init_repo(tmp_path / "split-line")
    (repo2 / "pkg/mod.py").write_text(
        "def pair(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "\n"
        "def caller() -> int:\n"
        "    return pair('bad-a', 'bad-b')\n",
        encoding="utf-8",
    )
    _git(repo2, "commit", "-q", "-am", "base with single-line multi-arg error")
    base2 = _git(repo2, "rev-parse", "HEAD")

    (repo2 / "pkg/mod.py").write_text(
        "def pair(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "\n"
        "def caller() -> int:\n"
        "    return pair(\n"
        "        'bad-a',\n"
        "        'bad-b',\n"
        "    )\n",
        encoding="utf-8",
    )
    _git(repo2, "commit", "-q", "-am", "split error call across multiple lines")
    assert lint_baseline.main([
        "--repo", str(repo2), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base2, "--baseline-dir", str(tmp_path / "split-nocache"),
        "--out-dir", str(tmp_path / "out-split"), "--ty-gate",
    ]) == 0

    # (c) Fixing an older error in one hunk still catches a brand-new error in another hunk.
    (repo2 / "pkg/mod.py").write_text(
        "def pair(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "\n"
        "def caller() -> int:\n"
        "    return pair(1, 2)\n"
        "\n"
        "def other() -> int:\n"
        "    return pair('new-a', 2)\n",
        encoding="utf-8",
    )
    _git(repo2, "commit", "-q", "-am", "fix old error and introduce new error elsewhere")
    out_new = tmp_path / "out-split-new"
    assert lint_baseline.main([
        "--repo", str(repo2), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base2, "--baseline-dir", str(tmp_path / "split-nocache"),
        "--out-dir", str(out_new), "--ty-gate",
    ]) == 1
    assert "pkg/mod.py:8:" in (out_new / "summary.md").read_text(encoding="utf-8-sig")


def test_token_move_second_pass_grandfathers_intra_file_moves_and_module_extractions(tmp_path):
    from ty import find_ty_bin

    ty_bin = find_ty_bin()
    ruff_bin, _ = _make_fake_tools(tmp_path)

    # (a) Moving a 3-line function with a pre-existing error below a 40-line function within a file.
    repo, _ = _init_repo(tmp_path / "intra-move")
    small_fn = (
        "def small() -> int:\n"
        "    bad: int = 'preexisting'\n"
        "    return 1\n"
    )
    big_body = "".join(f"    v_{i} = {i}\n" for i in range(38))
    big_fn = f"def large() -> int:\n{big_body}    return v_0\n"
    (repo / "pkg/mod.py").write_text(f"{small_fn}\n\n{big_fn}", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "base with small fn above large fn")
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "pkg/mod.py").write_text(f"{big_fn}\n\n{small_fn}", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "move small fn below large fn")
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base_sha, "--baseline-dir", str(tmp_path / "intra-nocache"),
        "--out-dir", str(tmp_path / "out-intra"), "--ty-gate",
    ]) == 0
    assert lint_baseline.main([
        "--repo", str(repo), "--ty-bin", ty_bin, "ty-gate", "--base", base_sha, "--head", "HEAD",
    ]) == 0

    # (b) Extracting a function with a pre-existing error into a new `<stem>/<topic>.py` module
    # without any MOVES entry stays grandfathered, while adding a new error there still fails.
    repo2, _ = _init_repo(tmp_path / "extract-mod")
    (repo2 / "pkg/monolith.py").write_text(
        "def keep() -> int:\n"
        "    return 1\n"
        "\n"
        "def extracted() -> int:\n"
        "    legacy: int = 'moved-out'\n"
        "    return 2\n",
        encoding="utf-8",
    )
    _git(repo2, "add", "--all")
    _git(repo2, "commit", "-q", "-m", "base monolith with preexisting error")
    base2 = _git(repo2, "rev-parse", "HEAD")

    baseline2 = tmp_path / "extract-baseline"
    assert lint_baseline.main([
        "--repo", str(repo2), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "generate", "--out-dir", str(baseline2),
    ]) == 0

    (repo2 / "pkg/monolith.py").write_text("def keep() -> int:\n    return 1\n", encoding="utf-8")
    (repo2 / "pkg/monolith_pkg").mkdir(parents=True)
    (repo2 / "pkg/monolith_pkg/__init__.py").write_text("", encoding="utf-8")
    (repo2 / "pkg/monolith_pkg/topic.py").write_text(
        "def extracted() -> int:\n"
        "    legacy: int = 'moved-out'\n"
        "    return 2\n",
        encoding="utf-8",
    )
    _git(repo2, "add", "--all")
    _git(repo2, "commit", "-q", "-m", "extract function into new module without MOVES")

    for label, bdir in (("warm", baseline2), ("cold", tmp_path / "extract-nocache")):
        assert lint_baseline.main([
            "--repo", str(repo2), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
            "diff", "--base-sha", base2, "--baseline-dir", str(bdir),
            "--out-dir", str(tmp_path / f"out-extract-{label}"), "--ty-gate",
        ]) == 0, label
    assert lint_baseline.main([
        "--repo", str(repo2), "--ty-bin", ty_bin, "ty-gate", "--base", base2, "--head", "HEAD",
    ]) == 0

    (repo2 / "pkg/monolith_pkg/topic.py").write_text(
        "def extracted() -> int:\n"
        "    legacy: int = 'moved-out'\n"
        "    brand_new: int = 'regression'\n"
        "    return 2\n",
        encoding="utf-8",
    )
    _git(repo2, "commit", "-q", "-am", "add new error inside extracted module")
    out_extract_reg = tmp_path / "out-extract-reg"
    assert lint_baseline.main([
        "--repo", str(repo2), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base2, "--baseline-dir", str(baseline2),
        "--out-dir", str(out_extract_reg), "--ty-gate",
    ]) == 1
    assert "pkg/monolith_pkg/topic.py:3:" in (out_extract_reg / "summary.md").read_text(encoding="utf-8-sig")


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
