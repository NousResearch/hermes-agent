"""Regression tests for #152551: detach worker control stdin pipe and pass DEVNULL in _run_git."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def test_run_git_passes_stdin_devnull(tmp_path):
    from hermes_cli import version_info

    seen: list[dict] = []

    def _fake_run(argv, **kwargs):
        seen.append(kwargs)
        return SimpleNamespace(returncode=0, stdout="deadbeef\n")

    with patch.object(version_info, "_git_unusable", return_value=False), \
         patch.object(version_info.subprocess, "run", side_effect=_fake_run):
        out = version_info._run_git(tmp_path, "rev-parse", "HEAD")

    assert out == "deadbeef"
    assert len(seen) == 1
    assert seen[0].get("stdin") is subprocess.DEVNULL


def test_detach_control_stdin_moves_pipe_off_fd0_and_marks_non_inheritable():
    from agent.managed_worker import _detach_control_stdin

    r_fd, w_fd = os.pipe()
    saved_stdin_fd = os.dup(0)
    control_stream = None
    try:
        os.dup2(r_fd, 0)
        os.close(r_fd)
        r_fd = -1

        with patch.object(sys, "stdin", SimpleNamespace(fileno=lambda: 0)):
            control_stream = _detach_control_stdin()

        assert control_stream.fileno() != 0
        assert os.get_inheritable(control_stream.fileno()) is False

        os.write(w_fd, b"hello-control\n")
        os.close(w_fd)
        w_fd = -1
        assert control_stream.read() == b"hello-control\n"
        # fd 0 now points to devnull, so reading from it hits EOF immediately.
        assert os.read(0, 16) == b""
    finally:
        if control_stream is not None:
            control_stream.close()
        if r_fd >= 0:
            os.close(r_fd)
        if w_fd >= 0:
            os.close(w_fd)
        os.dup2(saved_stdin_fd, 0)
        os.close(saved_stdin_fd)
