"""Closing a PTY's input after a partial line must end the reader's input.

In canonical mode one EOF only hands the pending bytes of an unterminated line to the
reader, so ``write "abc"`` + ``close`` left ``wc -c``/``cat`` waiting for more input forever.
Real PTY, real process: a fake PTY has no line discipline.
"""

import pytest

from terminal_backends.process_registry import ProcessRegistry
from tests.waiting import wait_until

pytestmark = pytest.mark.platforms("posix")


@pytest.fixture
def registry(monkeypatch):
    # A live pgid would start the owner-death supervisor for this test process.
    monkeypatch.setattr("hermes_cli.process_identity._update_supervised_pgids", lambda verb, pgids: None)
    return ProcessRegistry()


@pytest.mark.parametrize("data, expected", [("abc", "3"), ("abc\n", "4")])
def test_close_after_write_ends_input(registry, tmp_path, data, expected):
    session = registry.spawn_local("wc -c", cwd=str(tmp_path), use_pty=True)
    try:
        wait_until(lambda: registry.poll(session.id)["status"] == "running", timeout=5, what="PTY child running")
        assert registry.write_stdin(session.id, data)["status"] == "ok"
        assert registry.close_stdin(session.id)["status"] == "ok"
        poll = wait_until(lambda: (p := registry.poll(session.id))["status"] == "exited" and p, timeout=5,
                          what=f"wc -c to see end of input after close (wrote {data!r})")
        assert poll["output_preview"].rstrip().endswith(expected)  # after the echoed input
    finally:
        registry.kill_process(session.id)
