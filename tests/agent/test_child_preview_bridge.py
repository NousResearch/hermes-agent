"""A delegated worker of a Desktop session uses the in-app browser's typed tools through its parent.

A Desktop session limited to the typed preview tools (no terminal, file, code or browser_exec toolsets)
hands that same narrow surface to its workers. Their ``desktop_ui`` tools used to answer "only available
in the Hermes desktop app" because a child carries no GUI callbacks of its own.
"""

import json
import threading

from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext
from agent.subagents.spawn import _build_child_agent
from run_agent import AIAgent
from tools.context import window_request_stopped

_SCRIPT_SHELL_FILE = {"terminal", "process_manage", "execute_code", "browser_exec", "browser_cdp",
                      "read_file", "write_file", "patch", "search_files"}


def _desktop_parent(drive, read):
    return AIAgent(
        model="probe-model", base_url="http://127.0.0.1:9/v1", api_key="sk-loopback-unused", provider="custom",
        enabled_toolsets=["desktop_ui", "web", "delegation"], quiet_mode=True, skip_context_files=True,
        skip_memory=True, platform="desktop", drive_preview_callback=drive, read_preview_callback=read,
    )


def _worker(parent, **route):
    return _build_child_agent(task_index=0, goal="find a table for two", context=None, toolsets=None, model=None,
                              max_iterations=3, task_count=1, parent_agent=parent, **route)


def _call(agent, name, args):
    return json.loads(INLINE_TOOL_EXECUTORS[name](agent, args, InlineToolContext(effective_task_id="t")))


def test_typed_worker_drives_the_parent_preview_after_the_parent_turn(tmp_path):
    seen = []

    def drive(payload):
        seen.append(("act", payload["action"]))
        return json.dumps({"ok": True, "action": payload["action"]})

    def read(start=None, count=None):
        seen.append(("read", start))
        return json.dumps({"kind": "browser", "url": "http://127.0.0.1/reserve", "text": "7:00 pm - 2 guests"})

    parent = _desktop_parent(drive, read)
    worker = _worker(parent)
    from tools.toolsets import resolve_toolset
    worker_tools = {t for ts in worker.enabled_toolsets for t in resolve_toolset(ts)}
    assert {"drive_preview", "desktop_preview"} <= worker_tools
    assert not worker_tools & _SCRIPT_SHELL_FILE

    assert _call(worker, "drive_preview", {"action": "click", "ref": "btn-search"}) == {"ok": True, "action": "click"}
    assert _call(worker, "desktop_preview", {"action": "read"})["text"] == "7:00 pm - 2 guests"
    assert seen == [("act", "click"), ("read", None)]

    # A worker in another profile gets none of it: saved logins on the page are hidden per profile.
    (tmp_path / "other").mkdir()
    elsewhere = _worker(parent, profile_home=tmp_path / "other")
    assert "only available" in _call(elsewhere, "desktop_preview", {"action": "read"})["error"]

    # Desktop runs workers in the background: the parent's turn ends (its per-turn callbacks are taken off)
    # while the worker still browses through the session's bridge it was handed.
    parent.drive_preview_callback = None
    assert _call(worker, "drive_preview", {"action": "elements"}) == {"ok": True, "action": "elements"}


def test_one_pane_one_request_and_a_stopped_worker_sends_nothing():
    """The chat's agent and its workers share one pane: requests never overlap, saved-login fills included and also
    after a model switch rebuilt the chat's agent; a worker stopped in the queue returns at once, without acting."""
    held, release, sent, stops = threading.Event(), threading.Event(), [], []

    def drive(payload):
        sent.append(payload.get("ref") or payload["action"])
        if payload.get("ref") == "first":
            held.set()
            release.wait(30)
            parent.interrupt("stop")  # stopping the chat does not end its background worker's request
            stops.append(window_request_stopped(parent))
            first.interrupt("stop")
            stops.append(window_request_stopped(parent))
        return json.dumps({"ok": True})

    def start(agent, name, args):
        out = []
        thread = threading.Thread(target=lambda: out.append(_call(agent, name, args)), daemon=True)
        thread.start()
        return thread, out

    parent = _desktop_parent(drive, None)
    first, stopped = _worker(parent), _worker(parent)
    parent._active_children.clear()  # background workers: Stop in the chat does not reach them
    rebuilt = _desktop_parent(drive, None)
    rebuilt.session_id = parent.session_id
    running, _ = start(first, "drive_preview", {"action": "click", "ref": "first"})
    assert held.wait(10)
    try:
        queued, answer = start(stopped, "drive_preview", {"action": "click", "ref": "stopped"})
        chat, _ = start(rebuilt, "drive_preview", {"action": "click", "ref": "chat"})
        vault, _ = start(rebuilt, "browser_vault", {"action": "fill", "handle": "h", "target": "preview"})
        stopped.interrupt("stop")
        queued.join(10)
        assert not queued.is_alive() and "Stopped" in answer[0]["error"]
        assert sent == ["first"]
    finally:
        release.set()
    for thread in (running, chat, vault):
        thread.join(10)
    assert sorted(sent) == ["chat", "first", "vault"]
    assert stops == [False, True]
