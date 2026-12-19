"""/v1/runs ``tool.completed`` carries what a client renders natively: the todo plan and a
patch diff.

Shared adapter helpers live in ``tests/gateway/test_api_server_runs.py``.
"""

import asyncio
import json

import pytest

from gateway.platforms.api_server_runs import _RunStream
from tests.gateway.test_api_server_runs import _make_adapter


@pytest.fixture
def adapter():
    return _make_adapter()


@pytest.mark.asyncio
async def test_todo_completion_carries_the_full_plan(adapter):
    """A plan longer than the 500-char preview still reaches the client whole, as ``todos``."""
    loop = asyncio.get_running_loop()
    adapter._run_streams["run_plan"] = _RunStream()
    callback = adapter._make_run_event_callback("run_plan", loop)
    todos = [{"id": str(i), "content": f"step {i} " + "x" * 60, "status": "pending"} for i in range(10)]
    todos[0]["status"] = "completed"

    callback("tool.completed", "todo_list", duration=0.01, is_error=False,
             result=json.dumps({"todos": todos, "summary": {"total": 10}}))
    await asyncio.sleep(0)
    _, event = adapter._run_streams["run_plan"].backlog[-1]

    assert event["todos"] == [{"id": t["id"], "content": t["content"], "status": t["status"]} for t in todos]
    assert len(event["preview"]) <= 500


@pytest.mark.asyncio
async def test_patch_completion_carries_a_redacted_diff(adapter):
    loop = asyncio.get_running_loop()
    adapter._run_streams["run_diff"] = _RunStream()
    callback = adapter._make_run_event_callback("run_diff", loop)
    diff = "--- a/app.env\n+++ b/app.env\n@@ -1 +1 @@\n-KEY=old\n+KEY=sk-abcdefghijklmnopqrstuvwxyz\n"

    callback("tool.completed", "patch", duration=0.01, is_error=False,
             result=json.dumps({"success": True, "diff": diff}))
    callback("tool.completed", "terminal", duration=0.01, is_error=False,
             result=json.dumps({"output": "--- a/x\n+++ b/x", "diff": "not a patch tool"}))
    await asyncio.sleep(0)
    (_, patch_event), (_, terminal_event) = list(adapter._run_streams["run_diff"].backlog)[-2:]

    assert patch_event["diff"].startswith("--- a/app.env\n+++ b/app.env")
    assert "abcdefghijklmnopqrstuvwxyz" not in patch_event["diff"]
    assert "diff" not in terminal_event and "todos" not in terminal_event


@pytest.mark.asyncio
async def test_admitted_turn_completion_carries_its_result(adapter):
    """The admission path (session-authority turns) forwards the tool result like the direct
    path, so the preview and the patch diff are not silently empty."""
    from gateway.platforms.api_server_runs import _admission_tool_callbacks

    loop = asyncio.get_running_loop()
    adapter._run_streams["run_adm"] = _RunStream()
    _, complete = _admission_tool_callbacks(adapter._make_run_event_callback("run_adm", loop))
    complete("call_1", "patch", {"path": "a.md"},
             json.dumps({"success": True, "diff": "--- a/a.md\n+++ b/a.md\n@@ -1 +1 @@\n-x\n+y\n"}))
    await asyncio.sleep(0)
    _, event = adapter._run_streams["run_adm"].backlog[-1]

    assert event["tool_call_id"] == "call_1"
    assert event["preview"] and event["diff"].startswith("--- a/a.md")
