"""A background dev server's listening port shows up wherever its process is listed."""

import re
import shlex
import sys
import time

import pytest


@pytest.mark.platforms("posix")
def test_list_reports_the_port_a_background_server_listens_on(tmp_path):
    import terminal_backends.process_registry as module
    import terminal_backends.listening_ports as ports_module

    registry = module.ProcessRegistry()
    # A shell wrapping the real server, as `npm run dev` would: the port belongs to a descendant.
    server = ("import socket,sys,time; s=socket.socket(); s.bind(('127.0.0.1',0)); s.listen();"
              "print(s.getsockname()[1], flush=True); time.sleep(60)")
    session = registry.spawn_local(f"sh -c {shlex.quote(f'{shlex.quote(sys.executable)} -c {shlex.quote(server)}')}",
                                   cwd=str(tmp_path))
    try:
        deadline = time.monotonic() + 15
        # The login shell may print a banner first; the port is the line that is only digits.
        while not (printed := re.search(r"^(\d+)\r?$", session.output_buffer, re.MULTILINE)) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert printed, session.output_buffer
        bound = int(printed[1])
        ports_module._cache.clear()
        [entry] = [e for e in registry.list_sessions() if e["session_id"] == session.id]
        assert entry["ports"] == [bound]

        registry.kill_process(session.id)
        deadline = time.monotonic() + 15
        while not session.exited and time.monotonic() < deadline:
            time.sleep(0.05)
        [entry] = [e for e in registry.list_sessions() if e["session_id"] == session.id]
        assert "ports" not in entry  # a finished process advertises nothing
    finally:
        registry.kill_process(session.id)
