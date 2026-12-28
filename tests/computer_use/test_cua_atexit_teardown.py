"""Tests for cua-driver subprocess teardown on interpreter exit.

``CuaDriverBackend`` spawns a long-lived ``cua-driver`` child process and
caches it for the life of the Hermes process. Nothing ever tore it down, so
the driver outlived the session that started it (#28152 item 3 — "Hermes does
not keep the driver alive after tool completion"). #69903 fixed the *overlay*
redraw loop that made the lingering process burn CPU, but not the lingering
process itself.

``tools/computer_use/tool.py`` registers an ``atexit`` hook that stops the
cached backend, mirroring ``browser_tool``'s
``atexit.register(_emergency_cleanup_all_sessions)``.

This asserts that the hook stops every cached backend.
"""

from unittest.mock import MagicMock, patch

from tools.computer_use import tool as cu_tool


class TestAtexitTeardown:


    def test_shutdown_stops_every_session_backend(self):
        """Every session-scoped cached backend is stopped and the cache drained."""
        first = MagicMock()
        second = MagicMock()
        with patch.object(cu_tool, "_backends", {"one": first, "two": second}), \
             patch.object(cu_tool, "_backend_call_locks", {}):
            cu_tool._shutdown_backend_atexit()
            first.stop.assert_called_once()
            second.stop.assert_called_once()
            assert cu_tool._backends == {}
