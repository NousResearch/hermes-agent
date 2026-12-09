"""Inline-shell snippets never turn a silent failure into an empty (looks-fine) result, and a
runaway snippet is stopped whole: a timeout or an over-cap stream ends every process it started."""
import time

import pytest

from agent.skill_preprocessing import run_inline_shell


def test_silent_nonzero_exit_returns_marker(tmp_path):
    """rc!=0 with no stdout and no stderr is the interpreter-never-ran signature (#116818)."""
    out = run_inline_shell("exit 3", tmp_path, 5)
    assert out.strip() and "3" in out


def test_nonzero_exit_with_stderr_keeps_the_diagnostic(tmp_path):
    assert run_inline_shell('printf "diag" >&2; exit 3', tmp_path, 5) == "diag"


@pytest.mark.platforms("any")
def test_timeout_leaves_no_process_the_snippet_started(tmp_path):
    """A timeout used to kill only ``bash``: a background job it started ran on to completion."""
    start = time.monotonic()
    out = run_inline_shell("(sleep 4; echo leaked > leaked) & echo up > started; sleep 60", tmp_path, 2)
    assert out.startswith("[inline-shell timeout after 2s")
    assert (tmp_path / "started").exists()
    time.sleep(max(0.0, start + 6 - time.monotonic()))  # health: allow HX013 -- outwait the moment a surviving job writes
    assert not (tmp_path / "leaked").exists()


@pytest.mark.platforms("any")
def test_runaway_output_is_cut_at_the_cap_instead_of_buffered_to_the_deadline(tmp_path):
    """Output used to be buffered whole until the snippet exited (or timed out) and only then cut
    to the char cap; past the capture cap the snippet is now stopped and its prefix returned."""
    start = time.monotonic()
    out = run_inline_shell("yes | head -c 5000000; sleep 60", tmp_path, 30)
    assert time.monotonic() - start < 15
    assert out.startswith("y\ny\n") and len(out) <= 4000 and "chars omitted" in out
