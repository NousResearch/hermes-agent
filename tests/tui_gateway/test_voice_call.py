"""/call over the TUI gateway: ``voice.call`` takes the machine-wide call for one session, the mic loop
runs without the silence limit and sends what is said straight away (``call`` flag), the record key /
spoken hang-up / ``/call off`` / session close / ``/voice off`` all release it, and a second session is
refused. Real handlers; only the microphone is fake."""

import asyncio
import sys
import time
from types import SimpleNamespace

import pytest

from gateway import run_api
from gateway.config import Platform
from gateway.slash_commands import GatewaySlashCommandsMixin
from hermes_cli import voice_call
from tui_gateway import server
from tui_gateway.transport import bind_transport, reset_transport


class _Mic:
    def __init__(self):
        self.active, self.stops, self.starts, self.callbacks = False, 0, 0, {}

    def start_continuous(self, **kw):
        if not self.active:
            self.active, self.callbacks = True, kw
            self.starts += 1
        return True

    def is_continuous_active(self):
        return self.active

    def stop_continuous(self, **kw):
        self.active = False
        self.stops += 1

    def set_voice_busy_probe(self, *a):
        pass


class _Sink:
    def __init__(self):
        self.frames = []

    def write(self, obj):
        self.frames.append(obj)
        return True

    def close(self):
        pass


class _Runner:
    def __init__(self, sessions):
        self._voice_mode = {}
        self.session_authority = SimpleNamespace(sessions=sessions)

    def _voice_key_for_source(self, source):
        return source.chat_id

    def _delivery_adapter_for(self, source):
        return None

    def _save_voice_modes(self):
        pass

    def _get_guild_id(self, event):
        return None


@pytest.fixture
def owner(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    voice_call.release()
    mic, sink = _Mic(), _Sink()
    monkeypatch.setitem(sys.modules, "hermes_cli.voice", mic)
    monkeypatch.setattr(server, "_load_cfg", dict)
    monkeypatch.setattr(server, "_tts_lease_async", lambda *a: None)
    monkeypatch.setattr(server, "_tts_stream_stop", lambda user_barge=False: None)
    monkeypatch.setattr(server, "_stdio_transport", sink)
    monkeypatch.setattr(server, "_voice_event_sid", "")
    monkeypatch.setattr(server, "_running_sessions", list)
    monkeypatch.setenv("HERMES_VOICE", "0")
    sources = {sid: SimpleNamespace(chat_id=sid, platform=Platform.LOCAL) for sid in ("owner", "other")}
    runner = _Runner({sid: SimpleNamespace(source=src) for sid, src in sources.items()})
    monkeypatch.setattr(run_api, "_ACTIVE_RUNNER", runner)

    def rpc(method, **params):
        token = bind_transport(sink)
        try:
            return server.handle_request({"id": method, "method": method, "params": params})
        finally:
            reset_transport(token)

    def slash(sid, arg):
        event = SimpleNamespace(source=sources[sid], get_command_args=lambda: arg)
        return asyncio.run(GatewaySlashCommandsMixin._handle_voice_command(runner, event))

    yield SimpleNamespace(mic=mic, sink=sink, runner=runner, rpc=rpc, slash=slash)
    voice_call.release()


def _transcripts(sink):
    return [f["params"]["payload"] for f in sink.frames if f.get("params", {}).get("type") == "voice.transcript"]


def _call(owner, sid="owner"):
    owner.slash(sid, "on")
    return owner.rpc("voice.call", action="on", session_id=sid)["result"]


def test_call_on_listens_without_a_silence_limit_and_sends_straight_away(owner):
    assert _call(owner)["status"] == "active"
    assert voice_call.is_active("owner")
    kw = owner.mic.callbacks
    assert kw["no_speech_limit"] == 0 and kw["quiet"] is True
    assert "colgar" in kw["extra_stop_phrases"] and "stop" in kw["extra_stop_phrases"]
    kw["on_transcript"]("hola hermes")
    assert _transcripts(owner.sink) == [{"text": "hola hermes", "call": True}]


def test_plain_voice_is_unchanged(owner):
    owner.slash("owner", "on")
    owner.rpc("voice.record", action="start", session_id="owner")
    kw = owner.mic.callbacks
    assert "no_speech_limit" not in kw and "extra_stop_phrases" not in kw
    kw["on_transcript"]("hola")
    assert _transcripts(owner.sink) == [{"text": "hola"}], "no call flag: draft mode still applies"
    assert not voice_call.is_active()


def test_a_second_session_is_refused_and_left_alone(owner):
    assert _call(owner)["status"] == "active"
    owner.slash("other", "on")
    reply = owner.rpc("voice.call", action="on", session_id="other")["result"]
    assert reply == {"status": "busy", "holder": "owner"}
    assert voice_call.holder() == "owner" and owner.mic.starts == 1
    assert owner.rpc("voice.call", action="status", session_id="other")["result"] == {
        "active": False, "holder": "owner"}


def test_call_off_releases_and_another_session_can_call(owner):
    _call(owner)
    assert owner.rpc("voice.call", action="off", session_id="owner")["result"]["status"] == "ended"
    assert not voice_call.is_active() and owner.mic.active is False
    assert owner.rpc("voice.call", action="off", session_id="owner")["result"]["status"] == "idle"
    owner.mic.active = False
    assert _call(owner, "other")["status"] == "active"
    assert voice_call.holder() == "other"


def test_off_from_another_session_does_not_hang_up_this_call(owner):
    _call(owner)
    assert owner.rpc("voice.call", action="off", session_id="other")["result"]["status"] == "idle"
    assert voice_call.is_active("owner")


def test_the_record_key_hangs_up_the_call(owner):
    _call(owner)
    r = owner.rpc("voice.record", action="start", session_id="owner")["result"]
    assert r == {"status": "stopped", "call": "ended"}
    assert not voice_call.is_active()


def test_a_spoken_hang_up_releases_the_call(owner):
    _call(owner)
    owner.mic.callbacks["on_stop_phrase"]("colgar")
    assert not voice_call.is_active()
    assert _transcripts(owner.sink)[-1]["stop_phrase"] is True


def test_voice_off_and_session_close_release_the_call(owner):
    _call(owner)
    owner.slash("owner", "off")
    assert not voice_call.is_active()
    owner.mic.active = False
    _call(owner)
    owner.rpc("session.close", session_id="owner")
    assert not voice_call.is_active()


def test_closing_another_session_keeps_the_call(owner):
    _call(owner)
    owner.rpc("session.close", session_id="other")
    assert voice_call.is_active("owner")


def test_the_keeper_listens_again_when_the_capture_ended(owner, monkeypatch):
    monkeypatch.setattr(server, "_CALL_REARM_GAP", 0.05)
    _call(owner)
    assert owner.mic.starts == 1
    owner.mic.active = False  # a silent capture ended on its own
    deadline = time.monotonic() + 5
    while owner.mic.starts < 2 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert owner.mic.starts == 2 and owner.mic.callbacks["no_speech_limit"] == 0
    owner.rpc("voice.call", action="off", session_id="owner")


def test_the_keeper_waits_while_a_turn_runs(owner, monkeypatch):
    monkeypatch.setattr(server, "_CALL_REARM_GAP", 0.05)
    busy = [True]
    monkeypatch.setattr(server, "_running_sessions", lambda: [object()] if busy[0] else [])
    _call(owner)
    owner.mic.active = False
    time.sleep(0.8)
    assert owner.mic.starts == 1, "must not listen while the agent is answering"
    busy[0] = False
    deadline = time.monotonic() + 5
    while owner.mic.starts < 2 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert owner.mic.starts == 2
    owner.rpc("voice.call", action="off", session_id="owner")
