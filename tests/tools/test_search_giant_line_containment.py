"""Giant single-line file containment in content search (cline/cline#13525 port).

A match inside a serialized dump (multi-MB single-line JSON, minified
bundle) used to make rg/grep emit the ENTIRE matched line into stdout:
``head -n`` counts lines, so a 40MB match line crossed the transport
untruncated and was buffered whole into Python before the per-match
[:500] clamp ran (measured 42MB transport / ~180MB peak alloc for one
match). The fix bounds lines at the search-engine layer: rg gets
``--max-columns 2000 --max-columns-preview``; the grep fallbacks pipe
through ``cut -c1-2000``.

These tests run the REAL pipelines via bash (no mocked stdout) so the
flag/pipe behavior of the installed rg/grep is what's exercised.
"""

import os
import shutil
import subprocess

import pytest

from tools.builtin.files.operations import ShellFileOperations

# Big enough to prove containment, small enough to keep the test fast.
GIANT = 5 * 1024 * 1024  # 5MB single line
# Generous ceiling: pre-fix stdout for one giant match is >= GIANT bytes.
STDOUT_CEILING = 1 * 1024 * 1024


class RecordingEnv:
    """Local bash executor that records the largest stdout it returned."""

    def __init__(self, cwd):
        self.cwd = cwd
        self.max_stdout = 0

    def execute(self, command, timeout=60, **kwargs):
        proc = subprocess.run(
            ["bash", "-c", command],
            capture_output=True, text=True, errors="replace",
            timeout=timeout + 30,
            check=False,
        )
        out = proc.stdout + (proc.stderr or "")
        self.max_stdout = max(self.max_stdout, len(out))
        return {"output": out, "returncode": proc.returncode}


@pytest.fixture()
def giant_dir(tmp_path):
    (tmp_path / "trace.json").write_text(
        '{"needle": "' + "x" * GIANT + '"}', encoding="utf-8"
    )
    (tmp_path / "small.py").write_text("needle = 1\n", encoding="utf-8")
    return tmp_path


def _ops(giant_dir, engine):
    env = RecordingEnv(str(giant_dir))
    ops = ShellFileOperations(env)
    ops.shell.has_command = lambda cmd, cwd=None: cmd == engine
    return ops, env


@pytest.mark.parametrize("engine", ["rg", "grep"])
def test_giant_single_line_match_is_bounded(giant_dir, engine):
    if shutil.which(engine) is None:
        pytest.skip(f"{engine} not installed")
    ops, env = _ops(giant_dir, engine)

    result = ops.search("needle", path=str(giant_dir), target="content")

    assert result.error is None
    paths = {os.path.basename(m.path) for m in result.matches}
    # The giant-file match must still be REPORTED (preview, not omission)...
    assert paths == {"trace.json", "small.py"}
    assert all(len(m.content) <= 500 for m in result.matches)
    # ...but its full line must never have crossed the transport.
    assert env.max_stdout < STDOUT_CEILING, (
        f"{engine} pipeline returned {env.max_stdout} bytes of stdout — "
        "giant matched line was not truncated at the engine layer"
    )


@pytest.mark.parametrize("engine", ["rg", "grep"])
@pytest.mark.parametrize("output_mode", ["files_only", "count"])
def test_line_cap_skipped_for_path_and_count_modes(giant_dir, engine, output_mode):
    """files_only/count lines are paths/counts — never giant, never cut."""
    if shutil.which(engine) is None:
        pytest.skip(f"{engine} not installed")
    ops, env = _ops(giant_dir, engine)

    result = ops.search("needle", path=str(giant_dir), target="content",
                        output_mode=output_mode)

    assert result.error is None
    if output_mode == "files_only":
        assert {os.path.basename(f) for f in result.files} == {"trace.json", "small.py"}
    else:
        assert {os.path.basename(k) for k in result.counts} == {"trace.json", "small.py"}
    assert env.max_stdout < STDOUT_CEILING


def test_long_line_preview_shows_the_match_not_the_line_start(tmp_path):
    """A long line previewed its first 500 chars, so a match further in (minified bundle,
    JSON dump) was invisible. rg now cuts the window around the match, past its 2000-column
    line cut too, without the whole line crossing the transport."""
    if shutil.which("rg") is None:
        pytest.skip("rg not installed")
    (tmp_path / "bundle.js").write_text("q" * 1200 + "needle()" + "z" * 300 + "\n", encoding="utf-8")
    (tmp_path / "cjk.txt").write_text("first\n" + "漢" * 200 + "needle" + "字" * 400 + "\n", encoding="utf-8")
    (tmp_path / "dump.json").write_text('{"k": "' + "x" * GIANT + 'needle' + "y" * 1000 + '"}', encoding="utf-8")
    # rg transcodes a BOM'd UTF-16 file, so its offset there never seeks the raw bytes; an exactly
    # 500-character line is already shown whole.
    (tmp_path / "utf16.txt").write_bytes(("needle" + "x" * 1000 + "\n").encode("utf-16"))
    (tmp_path / "exact.txt").write_text("a" * 494 + "needle\n", encoding="utf-8")
    ops, env = _ops(tmp_path, "rg")

    result = ops.search("needle", path=str(tmp_path), target="content")

    previews = {os.path.basename(m.path): m.content for m in result.matches}
    assert "needle" in previews["utf16.txt"] and "\0" not in previews["utf16.txt"]
    assert previews["exact.txt"] == "a" * 494 + "needle"
    assert "needle" in previews["bundle.js"] and "needle" in previews["dump.json"]
    assert "needle" in previews["cjk.txt"] and "\ufffd" not in previews["cjk.txt"]  # no cut characters
    assert "first" not in previews["cjk.txt"]  # the window stays on the matched line
    assert all(len(c) <= 500 for c in previews.values())
    assert env.max_stdout < STDOUT_CEILING
    # Only rg evaluates the pattern: a backtracking-hostile one must not hang in Python.
    (tmp_path / "bundle.js").write_text("a" * 2000 + "!needle\n", encoding="utf-8")
    hostile = ops.search(r"(a+)+$|needle", path=str(tmp_path / "bundle.js"), target="content")
    assert "needle" in hostile.matches[0].content


def test_long_line_preview_window_for_a_dash_named_file(tmp_path, monkeypatch):
    """A relative ``-name`` path must reach ``tail`` as a file, not an option."""
    if shutil.which("rg") is None:
        pytest.skip("rg not installed")
    (tmp_path / "-data.txt").write_text("q" * 1200 + "needle()" + "z" * 300 + "\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    ops, _env = _ops(tmp_path, "rg")
    result = ops.search("needle", path="-data.txt", target="content")
    assert [m.content.count("needle") for m in result.matches] == [1], result
