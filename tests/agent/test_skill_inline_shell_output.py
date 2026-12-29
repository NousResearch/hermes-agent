"""Inline-shell snippets never turn a silent failure into an empty (looks-fine) result."""
import sys

from agent.skill_preprocessing import run_inline_shell


def test_silent_nonzero_exit_returns_marker(tmp_path):
    """rc!=0 with no stdout and no stderr is the interpreter-never-ran signature (#116818)."""
    out = run_inline_shell("exit 3", tmp_path, 5)
    assert out.strip() and "3" in out


def test_nonzero_exit_with_stderr_keeps_the_diagnostic(tmp_path):
    assert run_inline_shell('printf "diag" >&2; exit 3', tmp_path, 5) == "diag"


def test_unavailable_child_environment_is_a_marker(tmp_path, monkeypatch):
    """The skill still loads, and the snippet does not run with an unfiltered environment instead."""
    monkeypatch.setitem(sys.modules, "terminal_backends.local", None)
    assert run_inline_shell("echo RAN", tmp_path, 5).startswith("[inline-shell error:")
