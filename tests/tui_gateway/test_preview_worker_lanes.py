"""Parallel workers of one Desktop chat each get their own Browser tab.

The window tells workers apart by a lane the runtime stamps on every Browser request and open: the
worker's subagent id, never a tool argument. The chat's own agent carries no lane.
"""

import json

from agent.subagents.spawn import _build_child_agent
from run_agent import AIAgent
from tools import desktop_ui
from tui_gateway import server


def test_worker_requests_carry_the_runtime_lane_and_never_a_forged_one(monkeypatch):
    asked, emitted = [], []
    monkeypatch.setattr(server, "_ask", lambda method, sid, params, timeout: asked.append(params) or '{"ok":true}')
    monkeypatch.setattr(desktop_ui, "_emit", lambda sid, event, payload: emitted.append(payload))

    server._preview_action_request("s1", {"action": "click", "ref": "b", "lane": "sa-forged"})
    desktop_ui.emit("preview.open", {"url": "http://127.0.0.1:5173", "label": ""})
    with desktop_ui.preview_lane_scope("sa-0-build-a"):
        server._preview_action_request("s1", {"action": "click", "ref": "b", "lane": "sa-forged"})
        desktop_ui.emit("preview.open", {"url": "http://127.0.0.1:5174", "label": ""})

    assert [p.get("lane") for p in asked] == [None, "sa-0-build-a"]
    assert [p.get("lane") for p in emitted] == [None, "sa-0-build-a"]


def test_a_desktop_worker_gets_the_session_browser_bridge_bound_to_its_lane():
    lanes = []

    def drive(payload):
        lanes.append(("act", desktop_ui.preview_lane()))
        return json.dumps({"ok": True})

    def read(start=None, count=None):
        lanes.append(("read", desktop_ui.preview_lane()))
        return json.dumps({"text": ""})

    parent = AIAgent(
        model="probe-model", base_url="http://127.0.0.1:9/v1", api_key="sk-loopback-unused", provider="custom",
        enabled_toolsets=["desktop_ui", "delegation"], quiet_mode=True, skip_context_files=True,
        skip_memory=True, platform="desktop", drive_preview_callback=drive, read_preview_callback=read,
    )
    worker = _build_child_agent(task_index=0, goal="test build A", context=None, toolsets=None, model=None,
                                max_iterations=3, task_count=2, parent_agent=parent)
    # Bound at creation: the lane rides along even from a thread that never entered the worker's scope.
    import threading
    t = threading.Thread(target=lambda: (worker.drive_preview_callback({"action": "elements"}),
                                         worker.read_preview_callback()))
    t.start()
    t.join(10)
    assert lanes == [("act", worker._subagent_id), ("read", worker._subagent_id)] and worker._subagent_id
    assert parent.drive_preview_callback is drive  # the chat's own agent carries no lane
