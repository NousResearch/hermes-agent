"""Closing a PTY's input after a partial line must end the reader's input.

In canonical mode one EOF only hands the pending bytes of an unterminated line to the
reader, so ``write "abc"`` + ``close`` left ``wc -c``/``cat`` waiting for more input forever.
Real PTY, real process: a fake PTY has no line discipline.
"""

import re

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
    ("stty igncr; ", "abc\r", "3"),  # IGNCR drops the CR, so "abc" is still a partial line
    ("", "a\x7f", "0"),  # typed then erased: the line is empty, one EOF ends it
    ("", ("a\x16", "\n"), "2"),  # Ctrl-V in one write quotes the newline of the next: still partial
    ("printf '\\033[6n'; ", "", "6"),  # the reader's cursor-position reply is pending input too
])
def test_close_after_write_ends_input(registry, tmp_path, stty, data, expected):
    # The `read -t` after wc reports whether a surplus EOF reached the next reader (rc=1) instead of
    # nothing (timeout, rc>128): close_stdin sends exactly the EOFs that end wc's input.
    session = registry.spawn_local(f"{stty}echo READY; wc -c; read -t 1 x; echo rc=$?", cwd=str(tmp_path),
                                   use_pty=True)
    try:
        # READY: the line settings are in place before the bytes arrive.
        wait_until(lambda: "READY" in (registry.poll(session.id).get("output_preview") or ""), timeout=5,
                   what="PTY child ready")
        for chunk in data if isinstance(data, tuple) else (data,):
            assert registry.write_stdin(session.id, chunk)["status"] == "ok"
        assert registry.close_stdin(session.id)["status"] == "ok"
        poll = wait_until(lambda: (p := registry.poll(session.id))["status"] == "exited" and p, timeout=8,
                          what=f"wc -c to see end of input after close (wrote {data!r})")
        count, rc = re.findall(r"(\d+)\s+rc=(\d+)", poll["output_preview"])[-1]  # after the echo
        assert (count, int(rc) > 128) == (expected, True), poll["output_preview"]
    finally:
        registry.kill_process(session.id)
