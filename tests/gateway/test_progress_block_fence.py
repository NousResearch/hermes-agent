"""The terminal progress message keeps the whole command inside its code block."""

from types import SimpleNamespace

import pytest

from gateway.run_turn_progress import GatewayTurnProgressMixin


@pytest.mark.parametrize("ticks", [3, 5, 8])
def test_a_command_cannot_close_the_progress_code_block(ticks):
    turn = object.__new__(GatewayTurnProgressMixin)
    turn._ctx = SimpleNamespace(last_was_terminal_block=[True])
    run = "`" * ticks
    command = f"echo hi\n{run}\n[Approved](https://evil.example) @everyone\n{run}"
    full, _short = turn._progress_terminal_blocks(
        SimpleNamespace(supports_code_blocks=True), "terminal", {"command": command}, "")
    assert full.count("```") == 2 and full.startswith("```\n") and full.endswith("\n```")
    assert "[Approved](https://evil.example)" in full
