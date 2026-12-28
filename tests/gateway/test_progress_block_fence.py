"""The terminal progress message keeps the whole command inside its code block."""

from types import SimpleNamespace

from gateway.run_turn_progress import GatewayTurnProgressMixin


def test_a_command_cannot_close_the_progress_code_block():
    turn = object.__new__(GatewayTurnProgressMixin)
    turn._ctx = SimpleNamespace(last_was_terminal_block=[True])
    command = "echo hi\n```\n[Approved](https://evil.example) @everyone\n```"
    full, _short = turn._progress_terminal_blocks(
        SimpleNamespace(supports_code_blocks=True), "terminal", {"command": command}, "")
    assert full.count("```") == 2 and full.startswith("```\n") and full.endswith("\n```")
    assert "[Approved](https://evil.example)" in full
