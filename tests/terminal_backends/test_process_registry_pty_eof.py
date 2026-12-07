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


@pytest.mark.parametrize("stty, data, expected", [
    ("", "abc", "3"),
    ("", "abc\n", "4"),
    ("", "abc\r", "4"),  # ICRNL (default) turns the CR into a line end
    ("stty -icrnl; ", "abc\r", "4"),  # without ICRNL the CR stays pending: still a partial line
    ("printf '\\033[6n'; ", "", "6"),  # the reader's cursor-position reply is pending input too
])
def test_close_after_write_ends_input(registry, tmp_path, stty, data, expected):
    session = registry.spawn_local(f"{stty}echo READY; wc -c", cwd=str(tmp_path), use_pty=True)
    try:
        # READY: the line settings are in place before the bytes arrive.
        wait_until(lambda: "READY" in (registry.poll(session.id).get("output_preview") or ""), timeout=5,
                   what="PTY child ready")
        assert registry.write_stdin(session.id, data)["status"] == "ok"
        assert registry.close_stdin(session.id)["status"] == "ok"
        poll = wait_until(lambda: (p := registry.poll(session.id))["status"] == "exited" and p, timeout=5,
                          what=f"wc -c to see end of input after close (wrote {data!r})")
        assert poll["output_preview"].rstrip().endswith(expected)  # after the echoed input
    finally:
        registry.kill_process(session.id)
