"""A machinery wake's bare silence verdict stays stored but never paints on a history read.

Delivery drops a successful bare ``[SILENT]`` that answers a process or delegation completion
(``gateway.response_filters.silence_allowed``), and the row stays in the transcript for role
alternation and crash recovery. Both display projections the Desktop hydrates from (REST
``/api/sessions/{id}/messages`` and ``session.resume``) must hide it, or the marker paints as the
bot's message on every reload (#167482). A human turn's marker row still shows.
"""

import pytest

from hermes_cli.web_routers.sessions import _project_for_display
from tui_gateway import server


def _rows(kind, reply):
    return [
        {"role": "user", "id": 1, "content": "start the watcher", "timestamp": 1.0},
        {"role": "assistant", "id": 2, "content": "Started.", "timestamp": 2.0},
        {"role": "user", "id": 3, "content": "[IMPORTANT: Background process proc_1 completed]",
         "display_kind": kind, "timestamp": 3.0},
        {"role": "assistant", "id": 4, "content": reply, "timestamp": 4.0},
    ]


@pytest.mark.parametrize("kind", ["process_complete", "async_delegation_complete", "internal_notification"])
def test_rest_projection_hides_a_wake_verdict_but_keeps_its_row(kind):
    projected = _project_for_display(_rows(kind, "[SILENT]"))
    by_id = {m["id"]: m for m in projected}
    assert len(projected) == 4  # offsets and row ids stay stable
    assert by_id[4]["display_kind"] == "hidden"
    assert by_id[4]["content"] == "[SILENT]"
    assert by_id[2].get("display_kind") is None


@pytest.mark.parametrize(("kind", "reply"), [
    (None, "[SILENT]"),  # a typed turn: the gateway did not honour it, the row shows
    ("process_complete", "Build failed: 3 tests."),  # a real answer to a wake
    ("process_complete", "The watcher printed [SILENT] twice."),  # prose that mentions it
])
def test_rest_projection_keeps_every_other_reply(kind, reply):
    by_id = {m["id"]: m for m in _project_for_display(_rows(kind, reply))}
    assert by_id[4].get("display_kind") is None
    assert by_id[4]["content"] == reply


def test_rest_projection_keeps_a_verdict_row_that_called_tools():
    rows = _rows("process_complete", "[SILENT]")
    rows[3]["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]
    by_id = {m["id"]: m for m in _project_for_display(rows)}
    assert by_id[4].get("display_kind") != "hidden"


def _texts(history):
    # Split-module functions run bound onto server.py's globals (method_ctx.bind_module).
    return [(m["role"], m.get("text")) for m in server._history_to_messages(history)]


def test_resume_projection_hides_a_wake_verdict():
    shown = _texts(_rows("process_complete", "[SILENT]"))
    assert ("assistant", "[SILENT]") not in shown
    assert ("assistant", "Started.") in shown


def test_resume_projection_keeps_a_typed_turns_marker():
    assert ("assistant", "[SILENT]") in _texts(_rows(None, "[SILENT]"))
