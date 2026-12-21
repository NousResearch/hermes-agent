"""A parent is told what its subagent's checks actually returned, so it does not have to run them again."""
import json

from agent.completion_notices.rendering import _format_async_delegation
from agent.subagents.receipts import build_receipts


def _call(i, name, **args):
    return {"role": "assistant", "tool_calls": [{"id": f"c{i}", "function": {"name": name, "arguments": json.dumps(args)}}]}


def _result(i, **payload):
    return {"role": "tool", "tool_call_id": f"c{i}", "content": json.dumps(payload)}


def _transcript(*steps):
    return [m for i, (name, args, payload) in enumerate(steps) for m in (_call(i, name, **args), _result(i, **payload))]


def test_checks_come_from_tool_results_and_only_a_pass_on_the_final_tree_is_current():
    edit = ("patch", {"path": "/w/repo/a.py"}, {"success": True, "files_modified": ["/w/repo/a.py"]})
    red = ("terminal", {"command": "cd /w/repo && python -m pytest tests/a -q"}, {"exit_code": 1, "output": "1 failed, 2 passed in 0.3s"})
    green = ("terminal", {"command": "cd /w/repo && python -m pytest tests/a -q"}, {"exit_code": 0, "output": "....\n3 passed in 0.3s"})
    # `pytest | tail` exits 0 on a red suite: the verdict line decides, not the pipe's status.
    piped = ("terminal", {"command": "pytest tests/b | tail -3"}, {"exit_code": 0, "output": "2 failed, 9 passed in 1s"})
    other = ("terminal", {"command": "git status --short"}, {"exit_code": 0, "output": " M a.py"})

    checks = build_receipts(_transcript(edit, red, edit, green, piped, other))
    assert [(r["command"], r["passed"], r["current"], r["result"]) for r in checks["runs"]] == [
        ("python -m pytest tests/a -q", True, True, "3 passed in 0.3s"),
        ("pytest tests/b | tail -3", False, True, "2 failed, 9 passed in 1s")]
    assert checks["files_changed"] == ["/w/repo/a.py"]

    # An edit after the last run leaves the final tree unchecked, and the parent is told exactly that.
    stale = build_receipts(_transcript(edit, green, edit))
    assert [(r["passed"], r["current"]) for r in stale["runs"]] == [(True, False)]
    assert build_receipts(_transcript(other)) is None

    notice = _format_async_delegation({"delegation_id": "d1", "is_batch": True, "goals": ["fix a"], "results": [
        {"task_index": 0, "status": "completed", "summary": "All tests pass.", "checks": checks}]})
    assert "[passed, current] exit 0: `python -m pytest tests/a -q` -> 3 passed in 0.3s" in notice
    assert "[FAILED, current] exit 0: `pytest tests/b | tail -3`" in notice
    assert "not from its summary" in notice and "Files it changed (1): /w/repo/a.py" in notice
