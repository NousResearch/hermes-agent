"""A helper (an agent started by a subagent) reports its own tool calls to the chat, not just its start and end."""

from types import SimpleNamespace

from agent.subagents.progress import _build_child_progress_callback


def test_helper_steps_reach_the_chat_under_the_helpers_own_identity():
    seen = []
    chat = SimpleNamespace(
        _delegate_spinner=None,
        tool_progress_callback=lambda event, name=None, preview=None, args=None, **kw: seen.append(
            (event, name, kw.get("subagent_id"), kw.get("parent_id"), kw.get("tool_count"))),
    )
    worker_cb = _build_child_progress_callback(0, "worker", chat, subagent_id="worker", depth=0, session_ref={})
    worker = SimpleNamespace(_delegate_spinner=None, tool_progress_callback=worker_cb)
    helper_cb = _build_child_progress_callback(
        0, "helper", worker, subagent_id="helper", parent_id="worker", depth=1, session_ref={})

    helper_cb("tool.started", "terminal", "git status", {})
    helper_cb("_thinking", "hm")
    worker_cb("tool.started", "read_file", "a.py", {})

    assert seen == [
        ("subagent.tool", "terminal", "helper", "worker", 1),
        ("subagent.thinking", None, "helper", "worker", 1),
        ("subagent.tool", "read_file", "worker", None, 1),  # the helper's call is not counted as the worker's
    ]
