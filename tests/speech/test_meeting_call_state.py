"""The call-state adapter a meeting/calendar plugin uses: a real plugin, loaded by the real plugin
manager, reaches connected clients as ``plugin.<id>.meeting.call_state`` stamped with its profile."""

import json
import shutil
from pathlib import Path

import pytest

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "plugins" / "meeting-call-state"


class _Capture:
    def __init__(self):
        self.frames = []

    def write(self, frame):
        self.frames.append(frame if isinstance(frame, dict) else json.loads(frame))
        return True

    def close(self):
        pass


def test_fixture_plugin_command_broadcasts_profile_stamped_call_state(tmp_path, monkeypatch):
    home = tmp_path / "home"
    shutil.copytree(FIXTURE, home / "plugins" / "meeting-call-state")
    (home / "config.yaml").write_text("plugins:\n  enabled: [meeting-call-state]\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli.plugins import PluginManager
    from tui_gateway import server

    mgr = PluginManager()
    mgr.discover_and_load()
    handler = mgr._plugin_commands["call-state"]["handler"]
    capture = _Capture()
    server.register_live_transport(capture)
    try:
        handler("started evt-1 uid-1 https://meet.example.com/abc")
    finally:
        server.unregister_live_transport(capture)

    [frame] = capture.frames
    params = frame["params"]
    assert params["type"] == "plugin.meeting-call-state.meeting.call_state"
    payload = params["payload"]
    assert payload["source"] == "meeting-call-state" and payload["state"] == "started"
    assert payload["ical_uid"] == "uid-1" and payload["schema"] == 1
    assert payload["profile"]  # stamped from the plugin's active scope


def test_malformed_reports_are_refused_before_emit():
    from speech.meetings.call_state import build_call_state_payload

    with pytest.raises(ValueError):
        build_call_state_payload("cal", call_id="x", state="recording", profile="p")
    with pytest.raises(ValueError):
        build_call_state_payload("cal", call_id=" ", state="started", profile="p")
    with pytest.raises(ValueError):
        build_call_state_payload("cal", call_id="x", state="started", scheduled_start=float("nan"), profile="p")
