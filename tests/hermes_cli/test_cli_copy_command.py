"""Tests for CLI /copy command."""

from unittest.mock import MagicMock, patch

from cli import HermesCLI


def _make_cli() -> HermesCLI:
    cli_obj = HermesCLI.__new__(HermesCLI)
    cli_obj.config = {}
    cli_obj.console = MagicMock()
    cli_obj.agent = None
    cli_obj.conversation_history = []
    cli_obj.session_id = "sess-copy-test"
    cli_obj._pending_input = MagicMock()
    cli_obj._app = None
    return cli_obj


def test_copy_copies_latest_assistant_message():
    cli_obj = _make_cli()
    cli_obj.conversation_history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "first"},
        {"role": "assistant", "content": "latest"},
    ]

    with patch("hermes_cli.clipboard.write_clipboard_text", return_value=True) as mock_copy:
        result = cli_obj.process_command("/copy")

    assert result is True
    mock_copy.assert_called_once_with("latest")


def test_copy_with_index_uses_requested_assistant_message():
    cli_obj = _make_cli()
    cli_obj.conversation_history = [
        {"role": "assistant", "content": "one"},
        {"role": "assistant", "content": "two"},
    ]

    with patch("hermes_cli.clipboard.write_clipboard_text", return_value=True) as mock_copy:
        cli_obj.process_command("/copy 1")

    mock_copy.assert_called_once_with("one")


def test_copy_strips_reasoning_blocks_before_copy():
    cli_obj = _make_cli()
    cli_obj.conversation_history = [
        {
            "role": "assistant",
            "content": "<REASONING_SCRATCHPAD>internal</REASONING_SCRATCHPAD>\nVisible answer",
        }
    ]

    with patch("hermes_cli.clipboard.write_clipboard_text", return_value=True) as mock_copy:
        cli_obj.process_command("/copy")

    mock_copy.assert_called_once_with("Visible answer")


def test_copy_skips_failed_turn_boundary_notices():
    """A failed turn closes with a Hermes notice row; bare /copy takes the answer before it (pi#12121)."""
    from agent.turn_failure_copy import FAILED_TURN_DISPLAY_KIND, FAILED_TURN_NOTICE

    cli_obj = _make_cli()
    cli_obj.conversation_history = [
        {"role": "assistant", "content": "the real answer"},
        {"role": "user", "content": "again"},
        {"role": "assistant", "content": "typed notice", "display_kind": FAILED_TURN_DISPLAY_KIND},
        {"role": "user", "content": "again"},
        {"role": "assistant", "content": FAILED_TURN_NOTICE},  # stored before closers typed it
    ]

    with patch("hermes_cli.clipboard.write_clipboard_text", return_value=True) as mock_copy:
        cli_obj.process_command("/copy")

    mock_copy.assert_called_once_with("the real answer")




def test_copy_prefers_osc52_in_ssh_sessions():
    """Over SSH, native tools write the REMOTE clipboard — OSC 52 reaches
    the local terminal instead (#31528)."""
    cli_obj = _make_cli()
    cli_obj.conversation_history = [{"role": "assistant", "content": "remote answer"}]

    with patch("hermes_cli.clipboard.write_clipboard_text", return_value=True) as mock_native, \
         patch("hermes_cli.clipboard.is_remote_shell_session", return_value=True), \
         patch.object(cli_obj, "_write_osc52_clipboard") as mock_osc52:
        cli_obj.process_command("/copy")

    mock_osc52.assert_called_once_with("remote answer")
    mock_native.assert_not_called()


def test_copy_native_first_when_local():
    cli_obj = _make_cli()
    cli_obj.conversation_history = [{"role": "assistant", "content": "local answer"}]

    with patch("hermes_cli.clipboard.write_clipboard_text", return_value=True) as mock_native, \
         patch("hermes_cli.clipboard.is_remote_shell_session", return_value=False), \
         patch.object(cli_obj, "_write_osc52_clipboard") as mock_osc52:
        cli_obj.process_command("/copy")

    mock_native.assert_called_once_with("local answer")
    mock_osc52.assert_not_called()




def test_copy_scopes_copy_raw_code_block_and_executed_command():
    """/copy code N copies one fence's raw content (fence lines and other prose excluded) from the
    latest response that has blocks, not from a compaction summary; /copy cmd N copies a shell command the latest command-running
    turn executed, never one from an earlier turn or a non-shell tool, and never one the user denied or a
    guard blocked: those are skipped, and a turn with nothing else falls back to the turn before.
    The TUI reads the same verdict from the gateway's history row (``not_run``)."""
    from session_rules.turns import SUMMARY_PREFIX
    from tools.terminal_tool import _error_json
    from tools.terminal_tool_guards import _blocked_json
    from tui_gateway import server

    def refused(cid, command, **row):
        return [{"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "function": {"name": "terminal", "arguments": {"command": command}}}]},
            {"role": "tool", "tool_call_id": cid, **row}]

    cli_obj = _make_cli()
    cli_obj.conversation_history = [
        {"role": "user", "content": "old"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c0", "function": {"name": "terminal", "arguments": '{"command": "echo stale"}'}}]},
        {"role": "tool", "tool_call_id": "c0", "content": '{"output": "stale", "exit_code": 0}'},
        {"role": "user", "content": "do it"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "read_file", "arguments": '{"path": "x"}'}},
            {"id": "c1", "function": {"name": "terminal", "arguments": '{"command": "make  test"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"output": "", "exit_code": 1, "error": null}'},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "function": {"name": "terminal", "arguments": {"command": "git status"}}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"output": "clean", "exit_code": 0}'},
        *refused("c2", "rm -rf a", content=_error_json("BLOCKED: user denied", status="blocked")),
        {"role": "assistant", "content": "Run:\n```bash\n  pip install x\n```\nthen\n~~~py\nprint(1)\n~~~\n```unclosed"},
        {"role": "assistant", "content": f"{SUMMARY_PREFIX}\n```py\nfrom_summary\n```", "_compressed_summary": True},
        {"role": "assistant", "content": "done, no code here"},
        {"role": "user", "content": "clean up"},
        *refused("c3", "rm -rf b", content=_blocked_json("Blocked: lifecycle guard", "error")),
        *refused("c4", "rm -rf c", content="[Tool execution skipped]", effect_disposition="none"),
        *refused("c5", "rm -rf d", content="[terminal] `rm -rf d` BLOCKED, not run"),
    ]
    projected = [m for m in server._history_to_messages(cli_obj.conversation_history) if m.get("name") == "terminal"]
    assert [m.get("not_run", False) for m in projected] == [False] * 3 + [True] * 4

    with patch("hermes_cli.clipboard.write_clipboard_text", return_value=True) as mock_copy, \
         patch("hermes_cli.clipboard.is_remote_shell_session", return_value=False):
        for cmd in ("/copy code 1", "/copy code 2", "/copy cmd 2", "/copy cmd 1", "/copy code 3"):
            cli_obj.process_command(cmd)

    assert [c.args[0] for c in mock_copy.call_args_list] == [
        "  pip install x", "print(1)", "git status", "make  test"]


def test_copy_cmd_reads_codex_exec_command_and_skips_declined_ones():
    """Codex's projected ``exec_command`` is a shell tool; a declined CommandExecutionStatus is
    recorded as effect_disposition none and skipped both by the CLI selector and the gateway's
    ``not_run`` projection, exactly like a refused Hermes terminal call."""
    from agent.transports.codex_event_projector import CodexEventProjector
    from tui_gateway import server

    projector = CodexEventProjector()

    def project(item):
        return projector.project({"method": "item/completed", "params": {"item": item}}).messages

    ran = project({"type": "commandExecution", "id": "ran-1", "command": "pytest -q", "cwd": "/w",
                   "status": "completed", "exitCode": 0, "aggregatedOutput": "ok"})
    declined = project({"type": "commandExecution", "id": "den-1", "command": "rm -rf /", "cwd": "/w",
                        "status": "declined", "aggregatedOutput": None, "exitCode": None})

    assert ran[0]["tool_calls"][0]["function"]["name"] == "exec_command"
    assert declined[0]["tool_calls"][0]["function"]["name"] == "exec_command"
    assert ran[1].get("effect_disposition") is None
    assert declined[1].get("effect_disposition") == "none"

    history = [
        {"role": "user", "content": "check"},
        *ran,
        *declined,
    ]
    projected = [m for m in server._history_to_messages(history) if m.get("name") == "exec_command"]
    assert [(m["args"]["command"], m.get("not_run", False)) for m in projected] == [
        ("pytest -q", False),
        ("rm -rf /", True),
    ]

    cli_obj = _make_cli()
    cli_obj.conversation_history = history
    with patch("hermes_cli.clipboard.write_clipboard_text", return_value=True) as mock_copy, \
         patch("hermes_cli.clipboard.is_remote_shell_session", return_value=False):
        cli_obj.process_command("/copy cmd 1")

    mock_copy.assert_called_once_with("pytest -q")
