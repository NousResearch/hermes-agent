"""Behaviour tests for scripts/ci/lint_baseline.py (cached baseline + sparse fallback)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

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
        "            out.append({'code': 'F841', 'filename': str(p.resolve()), 'location': {'row': i}, 'message': 'unused planted var'})\n"
        "print(json.dumps(out))\n",
        encoding="utf-8",
    )
    ty_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "if '--version' in args:\n"
        "    print('ty 0.0.89')\n"
        "    sys.exit(0)\n"
        "files = args[args.index('--') + 1:] if '--' in args else [str(p) for p in pathlib.Path('.').rglob('*.py')]\n"
        "out = []\n"
        "for rel in files:\n"
        "    p = pathlib.Path(rel)\n"
        "    if not p.is_file(): continue\n"
        "    for i, line in enumerate(p.read_text(encoding='utf-8-sig').splitlines(), 1):\n"
        "        if 'PLANTED_TY' in line:\n"
        "            out.append({'check_name': 'invalid-assignment', 'location': {'path': p.as_posix(), 'positions': {'begin': {'line': i}}}, 'description': 'type mismatch planted'})\n"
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


def test_cached_baseline_diff_ignores_preexisting_and_flags_planted_errors(tmp_path):
    repo, base_sha = _init_repo(tmp_path)
    ruff_bin, ty_bin = _make_fake_tools(tmp_path)
    baseline_dir = tmp_path / "baseline"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "generate", "--out-dir", str(baseline_dir), "--ty-version", "0.0.89",
    ]) == 0
    assert json.loads((baseline_dir / "meta.json").read_text(encoding="utf-8-sig"))["sha"] == base_sha

    # Clean PR change passes against cached baseline (pre-existing errors stay unchanged).
    (repo / "pkg/mod.py").write_text("def ok() -> int:\n    return 2\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "clean")
    out_clean = tmp_path / "out-clean"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base_sha, "--baseline-dir", str(baseline_dir),
        "--out-dir", str(out_clean), "--fail-on-new",
    ]) == 0
    assert "cached main baseline" in (out_clean / "summary.md").read_text(encoding="utf-8-sig")

    # Planted ruff + ty errors fail red under --fail-on-new.
    (repo / "pkg/mod.py").write_text("def bad() -> int:\n    a = 1  # PLANTED_RUFF\n    b: int = 'x'  # PLANTED_TY\n    return 0\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "planted")
    out_bad = tmp_path / "out-bad"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base_sha, "--baseline-dir", str(baseline_dir),
        "--out-dir", str(out_bad), "--fail-on-new",
    ]) == 1
    summary = (out_bad / "summary.md").read_text(encoding="utf-8-sig")
    assert "F841" in summary and "invalid-assignment" in summary


def test_sparse_fallback_on_cache_miss_catches_planted_errors_without_worktree(tmp_path):
    repo, base_sha = _init_repo(tmp_path)
    ruff_bin, ty_bin = _make_fake_tools(tmp_path)
    empty_cache = tmp_path / "empty-baseline"
    (repo / "pkg/mod.py").write_text("def bad() -> int:\n    a = 1  # PLANTED_RUFF\n    b: int = 'x'  # PLANTED_TY\n    return 0\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "planted")

    out_miss = tmp_path / "out-miss"
    rc = lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base_sha, "--baseline-dir", str(empty_cache),
        "--out-dir", str(out_miss), "--fail-on-new",
    ])
    assert rc == 1
    summary = (out_miss / "summary.md").read_text(encoding="utf-8-sig")
    assert "sparse touched-files fallback" in summary
    assert "F841" in summary and "invalid-assignment" in summary
    # Checkout stays clean (no leftover worktree or temp files).
    assert _git(repo, "status", "--short") == ""


def test_baseline_key_invalidates_on_sha_ty_or_ruff_config_change(tmp_path):
    repo, base_sha = _init_repo(tmp_path)
    k1 = lint_baseline.compute_key(repo, base_sha, "0.0.89")["key"]
    k_ty = lint_baseline.compute_key(repo, base_sha, "0.0.90")["key"]
    assert k1 != k_ty
    (repo / "ruff.toml").write_text((repo / "ruff.toml").read_text(encoding="utf-8-sig") + "\n# tweak\n", encoding="utf-8")
    k_cfg = lint_baseline.compute_key(repo, base_sha, "0.0.89")["key"]
    assert k1 != k_cfg
