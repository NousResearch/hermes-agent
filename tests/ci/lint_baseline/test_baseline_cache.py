"""Behaviour tests for cached baselines, sparse fallback, keys, and failure handling."""

from __future__ import annotations

import json
from threading import Barrier

import pytest

from scripts.ci import lint_baseline
from tests.ci.lint_baseline.helpers import _git, _init_repo, _make_failing_tool, _make_fake_tools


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


@pytest.mark.parametrize("full_ty, failure", [(True, "ty"), (True, "ruff"), (False, "ty")])
def test_cache_miss_only_overlaps_ty_scans_for_changed_files(tmp_path, monkeypatch, full_ty, failure):
    repo, base_sha = _init_repo(tmp_path)
    (repo / "pkg/mod.py").write_text("updated = True\n", encoding="utf-8")
    _git(repo, "commit", "-qam", "change one file")

    # Both Ruff scans must be able to run alongside ty. Failing a head scan
    # makes it observable whether the full base scan was launched prematurely.
    ready = Barrier(3 if full_ty else 4, timeout=10)
    ty_scans = []

    def ruff(cwd, files, ruff_bin):
        assert files == ["pkg/mod.py"]
        ready.wait()
        if cwd == repo and failure == "ruff":
            raise RuntimeError("ruff failed")
        return "[]"

    def ty(cwd, files, ty_bin, *, ty_python):
        ty_scans.append("head" if cwd == repo else "base")
        assert files == (None if full_ty else ["pkg/mod.py"])
        if cwd == repo or not full_ty:
            ready.wait()
        if cwd == repo and failure == "ty":
            raise RuntimeError("ty failed")
        return "[]"

    monkeypatch.setattr(lint_baseline, "_run_ruff", ruff)
    monkeypatch.setattr(lint_baseline, "_run_ty", ty)
    with pytest.raises(RuntimeError, match=f"{failure} failed"):
        lint_baseline._collect_diff_reports(
            repo, base_sha, _git(repo, "rev-parse", "HEAD"), None, "ruff", "ty",
            ty_python=tmp_path, full_ty_on_miss=full_ty,
        )
    assert sorted(ty_scans) == (["head"] if full_ty else ["base", "head"])


def test_failed_report_replace_leaves_no_temporary_file(tmp_path):
    destination = tmp_path / "output/report"
    destination.mkdir(parents=True)
    with pytest.raises(OSError):
        lint_baseline._atomic_write_text(destination, "[]")
    assert list(destination.parent.iterdir()) == [destination]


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
