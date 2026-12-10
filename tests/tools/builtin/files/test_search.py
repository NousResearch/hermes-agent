"""Behavior contracts and Hypothesis differential oracle for search_files across rg, grep, and find."""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from terminal_backends.local import LocalEnvironment
from tools.builtin.files.operations import ExecuteResult, ShellFileOperations
from tools.builtin.files.search import (
    _extract_unreadable_paths,
    _is_permission_only_error,
    _parse_search_context_line,
)
from tools.builtin.files.tool import search_tool


def _j(raw: str) -> dict:
    return json.loads(raw)


def _bind_local(monkeypatch, tmp_path):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))


class _StubSearchEnv:
    is_local = False
    uses_host_filesystem = False
    cwd = "/repo"

    def __init__(self, responder):
        self._responder = responder
        self.commands: list[str] = []

    def execute(self, command, **kwargs):
        self.commands.append(command)
        return self._responder(command, kwargs)


def _python_literal_oracle(root: Path, needle: str) -> set[tuple[str, int]]:
    hits: set[tuple[str, int]] = set()
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(root).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if needle in line:
                hits.add((str(p.resolve()), idx))
    return hits


@pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep not installed")
@settings(max_examples=6)
@given(
    needle=st.sampled_from(["NEEDLE_A", "TOKEN_42", "alpha_beta"]),
    files=st.lists(
        st.tuples(
            st.sampled_from(["a.txt", "sub/b.py", "with space.txt", "-dash.txt", ".hidden/secret.txt"]),
            st.lists(st.sampled_from(["NEEDLE_A here", "TOKEN_42 val", "alpha_beta x", "plain line"]), min_size=1, max_size=4),
        ),
        min_size=1,
        max_size=5,
    ),
)
def test_literal_search_differential_oracle_rg_native_shell_and_grep(tmp_path_factory, needle, files):
    root = tmp_path_factory.mktemp("srch")
    for rel, lines in files:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    expected = _python_literal_oracle(root, needle)
    ops = ShellFileOperations(LocalEnvironment(cwd=str(root)), cwd=str(root))

    for lane in ("rg-native", "rg-shell", "grep"):
        with patch.object(ops.shell, "native_read_enabled", return_value=(lane == "rg-native")):
            if lane == "grep":
                real_has = ops.shell.has_command
                with patch.object(ops.shell, "has_command", side_effect=lambda c, cwd=None: False if c == "rg" else real_has(c, cwd=cwd)):
                    r = ops.search(needle, path=str(root), target="content", limit=50)
            else:
                r = ops.search(needle, path=str(root), target="content", limit=50)
            assert r.error is None
            got = {(str(Path(m.path).resolve()), m.line_number) for m in r.matches}
            assert got == expected, f"lane={lane} mismatch: got={got} expected={expected}"


def test_giant_line_containment_and_dash_named_file_preview(tmp_path):
    """Replays 406f527546d: long-line tail -c window must pass '--' before a dash-named file."""
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    dash_file = tmp_path / "-weird.min.js"
    prefix = "x" * 1200
    dash_file.write_text(f"{prefix}TARGET_MATCH_HERE{'y' * 1200}\n", encoding="utf-8")

    # Search the relative dash-prefixed path directly so m.path starts with '-' (not './-').
    r = ops.search("TARGET_MATCH_HERE", path="-weird.min.js", target="content", limit=10)
    assert r.error is None and r.total_count == 1
    assert "TARGET_MATCH_HERE" in r.matches[0].content
    assert len(r.matches[0].content) < 1200


def test_dead_session_cwd_still_searches_absolute_path(tmp_path):
    """Replays d5df86b4a01: native rg must not fail with [Errno 2] after session cwd is deleted."""
    gone = tmp_path / "gone_cwd"
    target_dir = tmp_path / "target"
    gone.mkdir()
    target_dir.mkdir()
    (target_dir / "hit.py").write_text("FIND_ME = 1\n", encoding="utf-8")

    ops = ShellFileOperations(LocalEnvironment(cwd=str(gone)), cwd=str(gone))
    gone.rmdir()
    r = ops.search("FIND_ME", path=str(target_dir), target="content")
    assert r.error is None and r.total_count == 1


def test_auto_multiline_zero_match_hints_and_multipath_search(tmp_path, monkeypatch):
    _bind_local(monkeypatch, tmp_path)
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "a.py").write_text("def foo():\n    return 42\nTOKEN_ALPHA = 1\n", encoding="utf-8")
    hidden = proj / ".secret"
    hidden.mkdir()
    (hidden / "h.txt").write_text("HIDDEN_ONLY_VAL\n", encoding="utf-8")

    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))

    # Auto-multiline \n regex matches across lines when rg is present.
    if ops.shell.has_command("rg"):
        r_ml = ops.search(r"def foo\(\):\n\s+return 42", path=str(proj), target="content")
        assert r_ml.error is None and r_ml.total_count >= 1

    # Case mismatch & hidden-only zero-match hints fire cleanly.
    r_case = ops.search("token_alpha", path=str(proj), target="content")
    assert r_case.total_count == 0 and r_case.warning
    r_hid = ops.search("HIDDEN_ONLY_VAL", path=str(proj), target="content")
    assert r_hid.total_count == 0 and r_hid.warning

    # Multi-path search (space- or comma-separated) merges existing roots and skips missing with note.
    other = tmp_path / "dir with space"
    other.mkdir()
    (other / "b.py").write_text("TOKEN_ALPHA = 2\n", encoding="utf-8")
    r_multi = ops.search("TOKEN_ALPHA", path=f"{proj}, {other}, {tmp_path / 'nope'}", target="content")
    assert r_multi.error is None and r_multi.total_count == 2

    # Blank path normalizes to '.'; secret token in HERMES_HOME config redacted in search results.
    home = tmp_path / ".hermes"
    home.mkdir(exist_ok=True)
    synth = "3JcQ1UqZ8mNp4Rt6vWx2Yb9Ad0Ef7Gh5Ij2kS"
    (home / "config.yaml").write_text(f"ADS_API_TOKEN: {synth}\n", encoding="utf-8")
    raw = search_tool(pattern="ADS_API_TOKEN", path=str(home), task_id="tssec")
    assert synth not in raw
    from tools.registry import registry

    dispatched = registry.dispatch("search_files", {"pattern": "TOKEN_ALPHA", "path": "   "}, task_id="tsblank")
    r_blank = dispatched if isinstance(dispatched, dict) else _j(dispatched)
    assert not r_blank.get("error")

    # Count mode ranks highest-first and states total; files_only lists matching paths; densify triggers on many matches.
    (proj / "many.py").write_text("TOKEN_ALPHA\nTOKEN_ALPHA\nTOKEN_ALPHA\n", encoding="utf-8")
    r_cnt = ops.search("TOKEN_ALPHA", path=str(proj), target="content", output_mode="count")
    assert r_cnt.error is None and r_cnt.counts
    assert any(p.endswith("many.py") and c == 3 for p, c in r_cnt.counts.items())
    assert r_cnt.total_count >= 4
    r_fo = ops.search("TOKEN_ALPHA", path=str(proj), target="content", output_mode="files_only")
    assert r_fo.error is None and len(r_fo.files) >= 2
    assert isinstance(r_cnt.to_dict(densify=True), dict)
    assert isinstance(r_fo.to_dict(densify=True), dict)
    r_dense = ops.search("TOKEN_ALPHA", path=str(proj), target="content", limit=50)
    assert isinstance(r_dense.to_dict(densify=True), dict)


def test_find_and_rg_budget_timeout_sigpipe_and_engine_errors(tmp_path):
    # Timeout preserves partial results; hard regex error fails closed; SIGPIPE benign iff >= fetch_limit.
    def make_env(output: str, code: int):
        def resp(cmd, _kw):
            if "exists" in cmd:
                return {"output": "exists\n", "returncode": 0}
            if cmd.startswith("command -v "):
                return {"output": "/usr/bin/rg\n" if "rg" in cmd else "yes\n", "returncode": 0}
            return {"output": output, "returncode": code}
        return _StubSearchEnv(resp)

    to_ops = ShellFileOperations(make_env("/repo/a.py:1:foo\n[Command timed out after 30s]", 124))
    r_to = to_ops.search("foo", path="/repo", target="content")
    assert r_to.error is None and r_to.truncated is True and len(r_to.matches) == 1

    err_ops = ShellFileOperations(make_env("rg: regex parse error", 2))
    assert err_ops.search("[", path="/repo", target="content").error

    # find fallback: discovery & modified & SIGPIPE rules & broad local root refusal.
    def find_env(output: str, code: int):
        def resp(cmd, _kw):
            if cmd.startswith("command -v rg"):
                return {"output": "", "returncode": 1}
            if cmd.startswith("command -v find"):
                return {"output": "yes\n", "returncode": 0}
            return {"output": output, "returncode": code}
        return _StubSearchEnv(resp)

    r_disc = ShellFileOperations(find_env("/n/a.py\n/n/b.py\n/n/c.py\n/n/d.py\n", 141)).searcher._search_files(
        "*.py", "/n", limit=2, offset=1, order="discovery"
    )
    assert r_disc.error is None and r_disc.files == ["/n/b.py", "/n/c.py"]

    r_sig_short = ShellFileOperations(find_env("/n/a.py\n", 141)).searcher._search_files(
        "*.py", "/n", limit=2, offset=1, order="discovery"
    )
    assert r_sig_short.error is not None

    r_mod = ShellFileOperations(find_env("30 /n/new.py\n20 /n/mid.py\n10 /n/old.py\n", 0)).searcher._search_files(
        "*.py", "/n", limit=1, offset=1, order="modified"
    )
    assert r_mod.error is None and r_mod.files == ["/n/mid.py"]

    # Invalid file order errors cleanly.
    assert ShellFileOperations(LocalEnvironment(cwd=str(tmp_path))).search("*.py", path=str(tmp_path), target="files", order="bogus").error

    # Context line parser handles dash-digits in filename.
    parsed = _parse_search_context_line("dir/file-12-name.py-8-context here")
    assert parsed == ("dir/file-12-name.py", 8, "context here")


def test_git_fsmonitor_hardening_hidden_dirs_and_permission_helpers(tmp_path):
    # Pure permission diagnostic classification & path extraction.
    assert _is_permission_only_error("rg: /a/locked: Permission denied (os error 13)")
    assert not _is_permission_only_error("rg: regex parse error")
    assert _extract_unreadable_paths("rg: /a/locked: Permission denied (os error 13)") == ["/a/locked"]

    # Real git repo: .gitignore honored and core.fsmonitor never executed.
    if shutil.which("git") is None:
        return
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    marker = tmp_path / "fsmon_ran"
    subprocess.run(["git", "-C", str(repo), "config", "core.fsmonitor", f"touch {marker}"], check=True)
    (repo / ".gitignore").write_text("ignored_dir/\n", encoding="utf-8")
    (repo / "ignored_dir").mkdir()
    (repo / "kept_dir").mkdir()

    ops = ShellFileOperations(LocalEnvironment(cwd=str(repo)), cwd=str(repo))
    r = ops.search("*_dir", path=str(repo), target="files")
    assert r.error is None and not marker.exists()
    assert any("kept_dir" in f for f in r.files) and not any("ignored_dir" in f for f in r.files)


@pytest.mark.platforms("linux", "macos")
def test_completeness_spaced_filenames_and_permission_degradation(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("root reads chmod-000 dirs")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    (tmp_path / "visible file.txt").write_text("hit\n", encoding="utf-8")
    (tmp_path / "report.txt ").write_text("trailing_space_hit\n", encoding="utf-8")
    (tmp_path / "report.txt").write_text("other\n", encoding="utf-8")
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0)
    try:
        r = ops.search("hit", path=".", target="content", output_mode="files_only")
        assert r.error is None
        assert any("visible file.txt" in f for f in r.files)
        r_trail = ops.search("trailing_space_hit", path=".", target="content", output_mode="files_only")
        assert r_trail.error is None and any(f.endswith("report.txt ") for f in r_trail.files)
    finally:
        locked.chmod(0o755)


@pytest.mark.platforms("windows")
def test_windows_drive_root_breadth_and_native_rg_args(tmp_path, monkeypatch):
    from tools.builtin.files import search as file_search

    monkeypatch.setattr(file_search, "_HOME", "C:/Users/alice")
    ops = ShellFileOperations(LocalEnvironment(str(tmp_path)))
    assert ops.searcher._is_broad_local_search_root("D:/") is True
    assert ops.searcher._is_broad_local_search_root("D:/repo") is False
