"""What the agent types into a running process stays out of progress lines, except a plain answer."""

import json

import pytest

from agent.display import (
    build_tool_label, build_tool_preview, get_cute_tool_message, get_tool_row_parts, prepare_tool_preview,
    redact_tool_args_for_display, verbose_tool_args_text,
)

SURFACES = {
    "args": redact_tool_args_for_display,
    "verbose": lambda name, args: verbose_tool_args_text(redact_tool_args_for_display(name, args), 0, True),
    "preview": build_tool_preview,
    "label": build_tool_label,
    "completion line": lambda name, args: get_cute_tool_message(name, args, 0.1),
    "row": get_tool_row_parts,
    "link": lambda name, args: prepare_tool_preview(name, args, fallback="", max_len=40),
}


def _call(data, action="submit"):
    return {"action": action, "session_id": "proc_1a2b", "data": data}


def _shapes(args):
    """The call itself, under its old name, and through the ``tool_call`` bridge in each form models send."""
    one = {"name": "process_manage", "arguments": args}
    return [("process_manage", args), ("process", args), ("tool_call", {"calls": [{"name": "todo_list", "arguments": {}}, one]}),
            ("tool_call", one), ("tool_call", {"calls": [{**one, "arguments": json.dumps(args)}]}),
            ("tool_call", {"calls": [{"name": "process", **args}]}), ("tool_call", {"calls": [one, "not a call"]})]


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("data", ["hunter2", "tulip", "482913", "123", "yes hunter2", "y\nhunter2", "nope", 482913])
@pytest.mark.parametrize("action", ["submit", "write"])
def test_typed_text_is_hidden(action, data, surface):
    for name, args in _shapes(_call(data, action)):
        before = json.dumps(args)
        assert str(data) not in str(SURFACES[surface](name, args)).replace("\\n", "\n"), name
        assert json.dumps(args) == before  # the process still gets the text


@pytest.mark.parametrize("data", ["y", "N", "yes", "No", "1", "42", "y\n", " 2 ", ""])
def test_a_plain_answer_stays_readable(data):
    for name, args in _shapes(_call(data)):
        assert redact_tool_args_for_display(name, args) == args


def test_the_preview_says_that_something_was_typed():
    assert build_tool_preview("process_manage", _call("hunter2")) == 'submit proc_1a2b "***"'
    assert build_tool_preview("process_manage", _call("y")) == 'submit proc_1a2b "y"'


@pytest.mark.parametrize("name, args", [
    ("process_manage", {"action": "handoff", "session_id": "proc_1a2b", "data": "Watches the build"}),
    ("process_manage", {"action": "poll", "session_id": "proc_1a2b"}),
    ("process_manage", {"action": "submit", "session_id": "proc_1a2b"}),  # only Enter
    ("terminal", {"command": "make build", "data": "hunter2"}),
    ("tool_call", {"calls": [{"name": "todo_list", "arguments": {"todos": []}}]}),
    ("tool_call", {"calls": "not a list"}),
])
def test_other_calls_are_not_touched(name, args):
    assert redact_tool_args_for_display(name, args) == args
