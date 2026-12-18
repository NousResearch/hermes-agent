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

_SCRIPT_SHELL_FILE = {"terminal", "process_manage", "execute_code", "browser_exec", "browser_cdp",
                      "read_file", "write_file", "patch", "search_files"}


def _desktop_parent(drive, read):
    return AIAgent(
        model="probe-model", base_url="http://127.0.0.1:9/v1", api_key="sk-loopback-unused", provider="custom",
        enabled_toolsets=["desktop_ui", "web", "delegation"], quiet_mode=True, skip_context_files=True,
        skip_memory=True, platform="desktop", drive_preview_callback=drive, read_preview_callback=read,
    )


def _worker(parent):
    return _build_child_agent(task_index=0, goal="find a table for two", context=None, toolsets=None, model=None,
                              max_iterations=3, task_count=1, parent_agent=parent)


def _call(agent, name, args):
    return json.loads(INLINE_TOOL_EXECUTORS[name](agent, args, InlineToolContext(effective_task_id="t")))


def test_typed_worker_drives_the_parent_preview_after_the_parent_turn():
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

    # Desktop runs workers in the background: the parent's turn ends (its per-turn callbacks are taken off)
    # while the worker still browses through the session's bridge it was handed.
    parent.drive_preview_callback = None
    assert _call(worker, "drive_preview", {"action": "elements"}) == {"ok": True, "action": "elements"}


def test_worker_uploads_only_by_staged_id_through_the_parent_preview():
    sent = []

    def drive(payload):
        sent.append(payload)
        return json.dumps({"ok": True})

    worker = _worker(_desktop_parent(drive, None))
    # The worker names a file the person staged; the Desktop resolves it, re-checks it and asks the person.
    assert _call(worker, "drive_preview", {"action": "upload", "ref": "file-resume", "file": "f-1a2b"}) == {"ok": True}
    assert _call(worker, "drive_preview", {"action": "upload"}) == {"ok": True}
    assert sent == [{"action": "upload", "ref": "file-resume", "file": "f-1a2b"}, {"action": "upload"}]
    # A path is not something the tool can carry: only a staged id reaches the Desktop.
    _call(worker, "drive_preview", {"action": "upload", "ref": "file-resume", "path": "/home/someone/.ssh/id_ed25519"})
    assert "path" not in sent[-1] and "/home/someone" not in json.dumps(sent[-1])


def test_parallel_workers_take_turns_on_the_one_preview_pane():
    inside, overlap, results = threading.Semaphore(1), [], []

    def drive(payload):
        if not inside.acquire(blocking=False):
            overlap.append(payload["ref"])
            return json.dumps({"ok": False})
        try:
            threading.Event().wait(0.2)  # health: allow HX013 -- the held request IS the overlap window under test
            return json.dumps({"ok": True})
        finally:
            inside.release()

    parent = _desktop_parent(drive, None)
    workers = [_worker(parent) for _ in range(3)]
    threads = [threading.Thread(target=lambda w=w, i=i: results.append(
        _call(w, "drive_preview", {"action": "click", "ref": f"b{i}"}))) for i, w in enumerate(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert overlap == []
    assert results == [{"ok": True}] * 3
