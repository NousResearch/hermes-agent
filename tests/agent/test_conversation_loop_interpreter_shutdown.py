"""Only a RuntimeError counts as the interpreter-shutdown signal (#93217, #93269).

The loop's behaviour on the real shutdown errors is covered in test_interpreter_shutdown_turn_exit.py.
"""
from __future__ import annotations

from agent.conversation_loop import _is_interpreter_shutdown_error

class TestInterpreterShutdownDetection:
    """Verify the interpreter-shutdown error matcher used by the
    conversation loop's outer except handler."""

    def test_does_not_match_non_runtime_error(self):
        """Non-RuntimeError exceptions must not match."""
        exc = ValueError("cannot schedule new futures")
        assert _is_interpreter_shutdown_error(exc) is False
