"""A cron run whose every tool call was refused is booked as a failure (#135544)."""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from cron import scheduler as s

_TERMINAL_DENIED = json.dumps({"output": "", "exit_code": -1, "status": "blocked",
                               "error": "BLOCKED: Command flagged as dangerous"})
_TERMINAL_GUARD = json.dumps({"output": "", "exit_code": 1, "status": "blocked",
                              "error": "Blocked: skill 'x' is locked"})


def _tally(*outcomes):
    """Run each (name, blocked, dispatched, result) through the real middleware tally."""
    from agent import turn_tool_tally
    agent, result = SimpleNamespace(), {"final_response": "done", "completed": True}
    turn_tool_tally.reset(agent)
    for name, blocked, dispatched, body in outcomes:
        turn_tool_tally.track_attempt(lambda _a, **_k: SimpleNamespace(
            blocked=blocked, dispatched=dispatched, result=body))(agent, function_name=name)
    turn_tool_tally.export(agent, result)
    return result


@pytest.mark.parametrize("outcomes, answer, refused", [
    ([("terminal", True, False, "policy says no")], "done", True),
    ([("terminal", False, True, _TERMINAL_DENIED)], "done", True),
    ([("terminal", False, True, _TERMINAL_GUARD)], "done", True),
    ([("terminal", False, False, "cached result")], "done", False),
    ([("terminal", True, False, "no"), ("read_file", False, True, "ok")], "done", False),
    ([("terminal", False, True, json.dumps({"output": "", "exit_code": 1, "error": None}))], "done", False),
    ([("kanban_block", False, True, json.dumps({"status": "blocked", "ok": True}))], "done", False),
    ([("terminal", True, False, "no")], "[CRON_FAILURE]\nchild failed", False),
    ([], "hello", False),
])
def test_only_an_all_refused_turn_fails_the_run(outcomes, answer, refused):
    result = {**_tally(*outcomes), "final_response": answer}
    if refused:
        with pytest.raises(RuntimeError, match="Every tool call in this run was refused before it ran"):
            s._final_response_from_result(result, "job", "Job", MagicMock())
    else:
        assert s._final_response_from_result(result, "job", "Job", MagicMock()) == answer
