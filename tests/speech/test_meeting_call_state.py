"""The call-state adapter a meeting/calendar plugin uses: a real plugin, loaded by the real plugin
manager, reports through the real gateway broadcast; only connections that opted in for the
reporting profile receive a frame, and that frame carries no title, UID or join link."""

import json
import shutil
from pathlib import Path

import pytest

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "plugins" / "meeting-call-state"
JOIN = "https://alice:hunter2@meet.example.com/abc-defg?pwd=S3cretPass#frag"


class _Capture:
    def __init__(self):
        self.frames = []

    def write(self, frame):
        self.frames.append(frame if isinstance(frame, dict) else json.loads(frame))
        return True

    def close(self):
        pass


def _subscribe(server, transport, profile, enabled=True):
    return server.dispatch({"jsonrpc": "2.0", "id": 1, "method": "meeting.call_reminders.subscribe",
                            "params": {"profile": profile, "enabled": enabled}}, transport)


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    """Two real profile homes (default + ``work``), the fixture plugin enabled in default, and four
    live connections: opted in, never opted in, opted in for ``work`` only, opted in then out."""
    home = tmp_path / "home" / ".hermes"
    shutil.copytree(FIXTURE, home / "plugins" / "meeting-call-state")
    (home / "config.yaml").write_text("plugins:\n  enabled: [meeting-call-state]\n")
    (home / "profiles" / "work").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in ("HERMES_PROFILE", "HERMES_PROFILE_NAME", "HERMES_COMPUTE_HOST_CHILD"):
        monkeypatch.delenv(name, raising=False)
    from hermes_cli.plugins import PluginManager
    from tui_gateway import server

    mgr = PluginManager()
    mgr.discover_and_load()
    peers = {name: _Capture() for name in ("opted_in", "disabled", "other_profile", "opted_out")}
    for peer in peers.values():
        server.register_live_transport(peer)
    try:
        yield server, mgr._plugin_commands["call-state"]["handler"], peers, home
    finally:
        for peer in peers.values():
            server.unregister_live_transport(peer)


def test_only_opted_in_connection_for_the_profile_receives_tokenized_frame(gateway):
    server, report, peers, home = gateway
    assert _subscribe(server, peers["opted_in"], "default")["result"] == {"profile": "default", "enabled": True}
    assert "result" in _subscribe(server, peers["other_profile"], "work")
    assert "result" in _subscribe(server, peers["opted_out"], "default")
    assert "result" in _subscribe(server, peers["opted_out"], "default", enabled=False)

    report(f"started evt-1 UID-1@example.com {JOIN}")

    assert peers["disabled"].frames == [] and peers["other_profile"].frames == []
    assert peers["opted_out"].frames == []
    [frame] = peers["opted_in"].frames
    params = frame["params"]
    assert params["type"] == "plugin.meeting-call-state.meeting.call_state"
    payload = params["payload"]
    assert set(payload) == {"schema", "source", "call_id", "state", "title", "scheduled_start",
                            "ical_uid", "join_url", "profile"}
    assert payload["title"] is None and payload["state"] == "started" and payload["profile"] == "default"
    wire = json.dumps(frame)
    for secret in ("Standup", "evt-1", "UID-1", "uid-1", "example.com", "hunter2", "S3cretPass", "alice", "abc-defg"):
        assert secret not in wire
    from speech.meetings.call_state import TOKEN_RE, build_call_state_payload
    assert all(TOKEN_RE.match(payload[k]) for k in ("call_id", "ical_uid", "join_url"))

    # The same call from a second plugin: shared identities tokenize equal (one reminder), and a
    # link differing only in its passcode or trailing slash is still the same call.
    other = build_call_state_payload("my-calendar", call_id="cal-9", state="starting", ical_uid="uid-1@EXAMPLE.com",
                                     join_url="https://meet.example.com/abc-defg/?pwd=other", home=home)
    assert other["ical_uid"] == payload["ical_uid"] and other["join_url"] == payload["join_url"]
    assert other["call_id"] != payload["call_id"]
    # Another profile's key: the same call is unlinkable across profiles.
    work = build_call_state_payload("my-calendar", call_id="cal-9", state="starting", ical_uid="uid-1@example.com",
                                    home=home / "profiles" / "work", profile="work")
    assert work["ical_uid"] != payload["ical_uid"]


def test_deny_by_default_raw_payloads_and_unknown_profiles(gateway):
    server, report, peers, home = gateway
    report("started evt-1 uid-1 https://meet.example.com/abc")  # nobody subscribed
    assert all(peer.frames == [] for peer in peers.values())

    assert "error" in _subscribe(server, peers["opted_in"], "ghost")  # no such profile home
    assert "error" in _subscribe(server, peers["opted_in"], "../etc")
    assert "result" in _subscribe(server, peers["opted_in"], "default")

    # A plugin bypassing the adapter with raw identities is dropped even for a subscriber.
    from hermes_cli.plugin_events import broadcast_plugin_event
    broadcast_plugin_event("meeting-call-state", "meeting.call_state", {
        "schema": 1, "source": "meeting-call-state", "call_id": "evt-raw", "state": "started", "title": "Board",
        "scheduled_start": None, "ical_uid": None, "join_url": JOIN, "profile": "default"})
    # A tokenized report stamped with an unresolvable profile reaches nobody.
    from speech.meetings.call_state import build_call_state_payload
    ghost = build_call_state_payload("meeting-call-state", call_id="x", state="started", profile="ghost", home=home)
    broadcast_plugin_event("meeting-call-state", "meeting.call_state", ghost)
    assert all(peer.frames == [] for peer in peers.values())

    # A disconnect forgets the opt-in: the client must re-subscribe on reconnect.
    server.unregister_live_transport(peers["opted_in"])
    server.register_live_transport(peers["opted_in"])
    report("started evt-2")
    assert peers["opted_in"].frames == []


def test_malformed_reports_are_refused_before_emit():
    from speech.meetings.call_state import build_call_state_payload

    with pytest.raises(ValueError):
        build_call_state_payload("cal", call_id="x", state="recording", profile="p")
    with pytest.raises(ValueError):
        build_call_state_payload("cal", call_id=" ", state="started", profile="p")
    with pytest.raises(ValueError):
        build_call_state_payload("cal", call_id="x", state="started", scheduled_start=float("nan"), profile="p")
