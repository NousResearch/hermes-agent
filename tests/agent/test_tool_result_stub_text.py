"""Recovery stubs retain the details needed to decide whether to open the original."""

import json

from agent.context_compressor import _PRUNE_MIN_CHARS, _is_summary_stub, _summarize_tool_result


def _summary(name, args, body):
    return _summarize_tool_result(name, json.dumps(args), body)


def test_failing_terminal_uses_decoded_lines_and_last_nonempty_line():
    last = "FAILED tests/test_example.py::test_x - AssertionError"
    output = "\n".join([f"progress {i}" for i in range(37)] + [last]) + "\n"
    body = json.dumps({"output": output, "exit_code": 1})
    assert _summary("terminal", {"command": "pytest tests/test_example.py -q"}, body) == (
        "[terminal] ran `pytest tests/test_example.py -q` -> exit 1, 38 lines output | last: " + last)


def test_terminal_stub_stays_under_the_prune_floor():
    """A stub at or over the floor would be summarised again by a later pass and lose its exit code."""
    body = json.dumps({"output": "ERROR " + "y" * 300, "exit_code": 127})
    stub = _summary("terminal", {"command": "c" * 200}, body)
    assert len(stub) < _PRUNE_MIN_CHARS
    assert "-> exit 127, 1 line output | last: ERROR yyy" in stub


def test_refused_terminal_call_is_not_summarised_as_ran(tmp_path):
    """A call the terminal tool refused before execution stays "did not run" in both stubs, so the
    model never reads a compacted refusal as a command that ran and failed."""
    from agent.context_compressor_prune import unread_excerpt_stub
    from tools.terminal_tool import terminal_tool

    marker = tmp_path / "receipt"
    args = {"command": f"printf OK > {marker}", "workdir": str(tmp_path / "missing")}
    body = terminal_tool(**args, task_id="refused-workdir-stub")
    assert not marker.exists()
    stub = _summary("terminal", args, body)
    assert stub.startswith("[terminal] did not run `printf OK > ")
    assert "| workdir " in stub and "exit" not in stub and len(stub) < _PRUNE_MIN_CHARS
    assert unread_excerpt_stub("terminal", json.dumps(args), body) == stub


def test_static_fallback_keeps_refusals_did_not_run(tmp_path):
    """The deterministic fallback must not turn a refusal into "ran": not when the refusal envelope is
    long enough to be elided, nor when an earlier prune already replaced it with its archived stub. A
    real exit 126, and an envelope that only quotes the marker in its output, still read as ran."""
    from agent.context_compressor import ContextCompressor
    from tools.results import ARCHIVE_POINTER_SEP
    from tools.terminal_tool import terminal_tool

    args = {"command": "printf OK > receipt", "workdir": str(tmp_path / ("x" * 220) / ("y" * 220) / "missing")}
    refused = terminal_tool(args["command"], workdir=args["workdir"], task_id="refused-long-workdir-fallback")
    assert len(refused) > 700  # past _FALLBACK_TURN_MAX_CHARS, so the old path parsed an elided envelope
    archived = _summary("terminal", args, refused) + ARCHIVE_POINTER_SEP + "~/.hermes/cache/pruned/t-1.txt"
    quoted = json.dumps({"output": f'{{"executed": false}}{ARCHIVE_POINTER_SEP}~/.hermes/cache/pruned/q.txt',
                         "exit_code": 0})
    bodies = [refused, archived, json.dumps({"output": "", "exit_code": 126}), quoted]
    turns = []
    for i, body in enumerate(bodies):
        call = {"id": f"t{i}", "type": "function", "function": {"name": "terminal", "arguments": json.dumps(args)}}
        turns += [{"role": "assistant", "content": "", "tool_calls": [call]},
                  {"role": "tool", "tool_call_id": f"t{i}", "content": body}]
    compressor = ContextCompressor(model="gpt-4o", config_context_length=131072, quiet_mode=True)
    actions = [a for a in compressor._fallback_anchors(turns)["completed"] if "[terminal]" in a]
    assert [a.split("] ", 1)[1].split(" `")[0] for a in actions] == ["did not run", "did not run", "ran", "ran"]
    assert "-> exit 126" in actions[2] and "-> exit 0" in actions[3]


def test_delegate_batch_names_count_and_first_goal():
    tasks = [{"goal": "a" * 80}, {"goal": "second"}, {"goal": "third"}]
    stub = _summary("delegate_task", {"tasks": tasks}, "done")
    assert stub == "[delegate_task] 3 tasks, first: '" + "a" * 57 + "...' (4 chars result)"
    assert _is_summary_stub(stub)


def test_generic_mcp_stub_keeps_issue_number():
    stub = _summary("mcp_github_get_issue", {"owner": "org", "repo": "project", "issue_number": 123}, "done")
    assert stub == "[mcp_github_get_issue] owner=org repo=project issue_number=123 (4 chars result)"
    assert _is_summary_stub(stub)


def test_generic_argument_preview_has_a_total_budget():
    args = {f"arg{i}": "v" * 80 for i in range(10)}
    stub = _summary("custom", args, "done")
    expected = (" arg0=" + "v" * 40 + " arg1=" + "v" * 40 + " arg2=" + "v" * 22)
    assert len(expected) == 120
    assert stub == "[custom]" + expected + " (4 chars result)"
    assert "\n" not in stub and len(stub) < 400
    assert _is_summary_stub(stub)
