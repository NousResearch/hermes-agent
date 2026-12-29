"""The Grok Voice Python client (``speech.voice.grok_live_client``) against a local stand-in of
xAI's realtime socket: what goes on the wire, in what order, and how refusals end a call."""

from __future__ import annotations

import base64
import json
import threading
import time

import pytest

from tests.waiting import wait_until

pytest.importorskip("websockets.sync.server")
from websockets.sync.server import serve

from speech.voice.grok_live_client import GrokVoiceSession, load_surface_config

SESSION_UPDATE = {"type": "session.update", "session": {"voice": "ara"}}


class _Mic:
    opened: list[_Mic] = []

    def __init__(self, on_frame):
        self.on_frame = on_frame
        _Mic.opened.append(self)

    def close(self):
        pass


class _Sink:
    written: list[bytes] = []

    def write(self, chunk):
        _Sink.written.append(chunk)

    def close(self):
        pass


class _StandIn:
    """Records what the client sends; scripted replies go out through ``push``."""

    def __init__(self):
        self.received: list[dict] = []
        self.subprotocols: list[str] = []
        self.connected = threading.Event()
        self._ws = None
        self._server = serve(self._handle, "127.0.0.1", 0,
                             select_subprotocol=lambda conn, offered: offered[0] if offered else None)
        self.url = f"ws://127.0.0.1:{self._server.socket.getsockname()[1]}/v1/realtime"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def _handle(self, ws):
        self._ws = ws
        self.subprotocols.append(ws.subprotocol)
        self.connected.set()
        for raw in ws:
            self.received.append({**json.loads(raw), "_conn": len(self.subprotocols)})

    def push(self, event):
        assert self._ws is not None
        self._ws.send(json.dumps(event))

    def drop(self):
        """Close the client's connection from the server side (a network drop)."""
        assert self._ws is not None
        self._ws.close()

    def wait_for(self, predicate, timeout=5.0):
        return wait_until(lambda: [e for e in self.received if predicate(e)], timeout=timeout,
                          what=f"a matching client event; got {[e.get('type') for e in self.received]}")

    def close(self):
        self._server.shutdown()


def _forced(event):
    return event.get("item", {}).get("type") == "force_message"


@pytest.fixture
def standin():
    server = _StandIn()
    yield server
    server.close()


def _session(mint, on_transcript=lambda text, utterance: None, on_state=None, on_function_call=None,
             greeting=True):
    return GrokVoiceSession(load_surface_config({"greeting": greeting}), mint_fn=mint, on_transcript=on_transcript,
                            on_state=on_state, on_function_call=on_function_call, mic_factory=_Mic,
                            playout_sink_factory=_Sink, require_local_audio=False)


def test_call_uses_the_engines_grant_and_queues_forced_speech(standin):
    heard: list[str] = []
    session = _session(lambda voice, history: {"url": standin.url, "token": "eph-123",
                                               "session_update": SESSION_UPDATE},
                       on_transcript=lambda text, utterance: heard.append(text))
    session.start()
    session.set_armed(True)
    try:
        assert standin.connected.wait(5)
        assert standin.subprotocols == ["xai-client-secret.eph-123"]
        first = standin.wait_for(lambda e: True)[0]
        assert {k: v for k, v in first.items() if k != "_conn"} == SESSION_UPDATE

        standin.push({"type": "session.updated"})
        assert standin.wait_for(_forced)[0]["item"]["content"][0]["text"] == "Hey, what can I do?"
        standin.push({"type": "response.created"})
        session.speak_verbatim("Second line.")
        time.sleep(0.3)  # health: allow HX013 -- a negative check: the queued line must NOT go out before response.done
        assert len([e for e in standin.received if _forced(e)]) == 1  # waits for the greeting
        standin.push({"type": "response.done"})
        forced = standin.wait_for(lambda e: _forced(e) and e["item"]["content"][0]["text"] == "Second line.")
        assert len(forced) == 1

        # xAI repeats "completed" with status in_progress while the user is still talking.
        standin.push({"type": "conversation.item.input_audio_transcription.completed",
                      "transcript": "what is", "status": "in_progress"})
        standin.push({"type": "conversation.item.input_audio_transcription.completed",
                      "transcript": "what is the time"})
        wait_until(lambda: heard, what="the final transcript")
        assert heard == ["what is the time"]
    finally:
        session.stop()


def test_refused_mint_ends_the_call_without_retrying():
    mints, states = [], []

    def _refuse(voice, history):
        mints.append(1)
        raise RuntimeError('xAI rejected the realtime token request (400): {"error":"Incorrect API key provided"}')

    session = _session(_refuse, on_state=lambda state, detail: states.append((state, detail)))
    session.start()
    wait_until(lambda: states, what="the session state")
    session.stop()
    assert len(mints) == 1
    assert states and states[0][0] == "dead" and "Incorrect API key" in states[0][1]


def _text(event):
    return event["item"]["content"][0]["text"]


def test_an_answer_finished_during_a_reconnect_is_said_on_the_next_connection(standin):
    states: list[str] = []
    session = _session(lambda voice, history: {"url": standin.url, "token": "eph",
                                               "session_update": SESSION_UPDATE},
                       on_state=lambda state, detail: states.append(state))
    session.start()
    session.set_armed(True)
    try:
        assert standin.connected.wait(5)
        standin.wait_for(lambda e: True)
        standin.push({"type": "session.updated"})
        standin.wait_for(_forced)  # the greeting
        standin.push({"type": "response.done"})

        standin.drop()
        wait_until(lambda: "reconnecting" in states, what="the client to notice the drop")
        assert session.speak_verbatim("The build passed.")  # accepted, not lost

        wait_until(lambda: len(standin.subprotocols) == 2, timeout=10, what="the reconnect")
        standin.wait_for(lambda e: e["_conn"] == 2)  # its session.update
        assert [e for e in standin.received if _forced(e) and e["_conn"] == 2] == []  # waits for session.updated
        standin.push({"type": "session.updated"})
        said = standin.wait_for(lambda e: _forced(e) and e["_conn"] == 2)
        assert [_text(e) for e in said] == ["The build passed."]
    finally:
        session.stop()


def test_an_answer_finished_while_paused_is_said_on_resume(standin):
    session = _session(lambda voice, history: {"url": standin.url, "token": "eph",
                                               "session_update": SESSION_UPDATE})
    session.start()
    session.set_armed(True)
    try:
        assert standin.connected.wait(5)
        standin.wait_for(lambda e: True)
        standin.push({"type": "session.updated"})
        standin.wait_for(_forced)  # the greeting
        standin.push({"type": "response.done"})
        wait_until(lambda: session._slot == "free", what="the greeting to finish")  # an idle call

        session.set_armed(False)  # Ctrl+B: its audio would be dropped while paused
        assert session.speak_verbatim("The build passed.")
        session.system_note("sync")  # sent in order after anything speak_verbatim sent
        standin.wait_for(lambda e: e.get("item", {}).get("role") == "system")
        assert [_text(e) for e in standin.received if _forced(e)] == ["Hey, what can I do?"]

        session.set_armed(True)  # resume
        said = standin.wait_for(lambda e: _forced(e) and _text(e) == "The build passed.")
        assert len(said) == 1
        assert session.take_unsaid() == []
    finally:
        session.stop()


def test_an_answer_still_waiting_when_the_paused_call_ends_is_handed_back(standin):
    session = _session(lambda voice, history: {"url": standin.url, "token": "eph",
                                               "session_update": SESSION_UPDATE})
    session.start()
    session.set_armed(True)
    try:
        assert standin.connected.wait(5)
        standin.wait_for(lambda e: True)
        standin.push({"type": "session.updated"})
        standin.wait_for(_forced)
        standin.push({"type": "response.done"})
        session.set_armed(False)
        assert session.speak_verbatim("The build passed.")
    finally:
        session.stop()
    assert session.take_unsaid() == ["The build passed."]
    assert session.take_unsaid() == []  # handed back once


def _grant(standin):
    return lambda voice, history: {"url": standin.url, "token": "eph", "session_update": SESSION_UPDATE}


def _connected(standin, **kwargs):
    session = _session(_grant(standin), greeting=False, **kwargs)
    session.start()
    session.set_armed(True)
    assert standin.connected.wait(5)
    standin.wait_for(lambda e: True)
    standin.push({"type": "session.updated"})
    wait_until(lambda: session._ready, what="the session config")
    return session


def _call_item(call_id, status):
    return {"type": "function_call", "call_id": call_id, "name": "ask_hermes", "status": status,
            "arguments": json.dumps({"request": "check the build"})}


def _arguments_done(call_id, response_id):
    return {"type": "response.function_call_arguments.done", "response_id": response_id, "call_id": call_id,
            "name": "ask_hermes", "arguments": json.dumps({"request": "check the build"})}


def test_a_tool_call_runs_only_once_its_item_completes_never_from_an_interrupted_response(standin):
    calls: list[str] = []
    session = _connected(standin, on_function_call=lambda name, call_id, args: calls.append(call_id))
    try:
        # The user barges in while the voice is calling the tool: the call's arguments finished, but
        # its response was cancelled, so the work must never start.
        standin.push({"type": "response.created", "response": {"id": "r1"}})
        standin.push(_arguments_done("c1", "r1"))
        standin.push({"type": "response.done", "response": {
            "id": "r1", "status": "cancelled", "output": [_call_item("c1", "incomplete")]}})
        # A completed call runs once, though both its item and its response report it.
        standin.push({"type": "response.created", "response": {"id": "r2"}})
        standin.push(_arguments_done("c2", "r2"))
        standin.push({"type": "response.output_item.done", "item": _call_item("c2", "completed")})
        standin.push({"type": "response.done", "response": {
            "id": "r2", "status": "completed", "output": [_call_item("c2", "completed")]}})
        wait_until(lambda: calls, what="the completed call")
        time.sleep(0.3)  # health: allow HX013 -- a negative check: no second dispatch, none for c1
        assert calls == ["c2"]
    finally:
        session.stop()


def _turns(standin):
    return [e for e in standin.received if _forced(e) or e.get("type") == "response.create"]


def test_one_response_at_a_time_and_none_of_ours_while_the_user_speaks(standin):
    session = _connected(standin)
    try:
        # Reserved on send: a forced line asked for while a requested response is not yet
        # acknowledged waits for that response to finish.
        session.send_function_output("c1", {"status": "working"})
        standin.wait_for(lambda e: e.get("type") == "response.create")
        session.speak_verbatim("The build passed.")
        time.sleep(0.3)  # health: allow HX013 -- a negative check: nothing may start over the unacknowledged response
        assert len(_turns(standin)) == 1
        standin.push({"type": "response.created", "response": {"id": "r1"}})
        standin.push({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        standin.wait_for(lambda e: _forced(e) and _text(e) == "The build passed.")
        standin.push({"type": "response.created", "response": {"id": "r2"}})
        standin.push({"type": "response.done", "response": {"id": "r2", "status": "completed"}})
        wait_until(lambda: session._slot == "free", what="the forced line to finish")

        # The user talks: deferred work waits through their utterance AND the server's answer to it.
        standin.push({"type": "input_audio_buffer.speech_started", "item_id": "u1"})
        wait_until(lambda: session._user_speaking, what="the speech start")
        session.send_function_output("c2", {"status": "working"})
        session.speak_verbatim("Still working on it.")
        standin.push({"type": "input_audio_buffer.speech_stopped", "item_id": "u1"})
        standin.push({"type": "response.created", "response": {"id": "r3"}})  # the answer to the user
        time.sleep(0.3)  # health: allow HX013 -- a negative check: nothing of ours during the user's turn
        assert len(_turns(standin)) == 2
        standin.push({"type": "response.done", "response": {"id": "r3", "status": "completed"}})
        standin.wait_for(lambda e: _forced(e) and _text(e) == "Still working on it.")
    finally:
        session.stop()


def test_audio_held_through_a_reconnect_is_dropped_when_the_call_is_paused(standin):
    states: list[str] = []
    _Mic.opened = []
    session = _connected(standin, on_state=lambda state, detail: states.append(state))
    try:
        standin.drop()
        wait_until(lambda: "reconnecting" in states, what="the client to notice the drop")
        mic = _Mic.opened[-1]
        for _ in range(3):  # the user was still talking when the network went
            mic.on_frame(b"\x01\x00" * 1600)
        wait_until(lambda: session._prebuffer, what="the held audio")
        session.set_armed(False)  # Ctrl+B
        wait_until(lambda: len(standin.subprotocols) == 2, timeout=10, what="the reconnect")
        standin.wait_for(lambda e: e["_conn"] == 2)  # its session.update
        time.sleep(0.3)  # health: allow HX013 -- a negative check: no paused audio reaches the new connection
        assert [e for e in standin.received if e["_conn"] == 2 and e["type"] == "input_audio_buffer.append"] == []
    finally:
        session.stop()


def _audio(item_id, seconds):
    pcm = b"\x00\x00" * int(24_000 * seconds)
    return {"type": "response.output_audio.delta", "item_id": item_id, "content_index": 0,
            "delta": base64.b64encode(pcm).decode("ascii")}


def test_a_barge_in_cuts_each_reply_item_at_what_was_heard_through_an_underrun(standin):
    _Sink.written = []
    session = _connected(standin)
    try:
        standin.push({"type": "response.created", "response": {"id": "r1"}})
        standin.push(_audio("a1", 0.2))
        wait_until(lambda: len(_Sink.written) == 1, what="the first chunk to play")
        time.sleep(1.5)  # health: allow HX013 -- the network stalls: an underrun the user hears as silence
        standin.push(_audio("a1", 1.0))
        standin.push(_audio("a2", 0.5))  # queued behind a1, never heard
        wait_until(lambda: len(_Sink.written) == 3, what="the rest to reach the speaker")
        standin.push({"type": "input_audio_buffer.speech_started", "item_id": "u1"})
        standin.wait_for(lambda e: e.get("type") == "conversation.item.truncate" and e.get("item_id") == "a2")
        cuts = {e["item_id"]: e for e in standin.received if e.get("type") == "conversation.item.truncate"}
        # 0.2 s before the stall plus part of the 1 s after it; the 1.5 s of silence was not speech.
        assert 200 <= cuts["a1"]["audio_end_ms"] < 1200
        assert cuts["a1"]["content_index"] == 0
        assert cuts["a2"]["audio_end_ms"] == 0
    finally:
        session.stop()


def test_heard_time_skips_the_gap_of_an_underrun():
    from speech.voice.grok_live_client import _HeardLedger

    ledger = _HeardLedger()
    ledger.queued("a1", 0, now=0.0)
    ledger.played("a1", 0.2, now=0.0)
    ledger.queued("a1", 0, now=1.7)  # the stall: a1's first chunk ended at 0.2
    ledger.played("a1", 1.0, now=1.7)
    ledger.queued("a2", 0, now=1.7)
    ledger.played("a2", 0.5, now=1.7)
    ledger.queued("a3", 0, now=1.7)  # still in the queue
    cut = {item.item_id: item.heard_ms(2.0) for item in ledger.cut(now=2.0)}
    assert cut == {"a1": 500, "a2": 0, "a3": 0}
    assert ledger.cut(now=2.0) == []


@pytest.mark.asyncio
async def test_openai_discord_call_uses_profile_key_and_routes_audio_and_tasks(standin, monkeypatch):
    from gateway.voice_realtime.calls import GrokVoiceCalls, voice_channel_config
    from tests.waiting import async_wait_until

    monkeypatch.setattr("speech.voice.openai_realtime._ENDPOINT", standin.url)
    monkeypatch.setenv("VOICE_TOOLS_OPENAI_KEY", "test-voice-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-other-key")
    cfg = voice_channel_config({"greeting": False, "openai_realtime": {
        "discord": True, "model": "test-model", "voice": "cedar", "wake_names": ["Orion"]}})
    assert cfg is not None

    class Transport:
        def open_mic(self, guild_id, on_frame, *, input_rate):
            self.rate = input_rate
            self.mic = _Mic(on_frame)
            return self.mic

        def open_speaker(self, guild_id):
            return _Sink()

        def forget(self, guild_id):
            pass

        def utterance_speaker(self, guild_id):
            return 42

        def human_count(self, guild_id):
            return 2

        def bot_name(self):
            return "Hermes"

    transport = Transport()
    fired = []
    calls = GrokVoiceCalls(transport, lambda guild, name, call_id, args: fired.append((guild, name, call_id)))
    assert calls.start(7, cfg)
    try:
        update = standin.wait_for(lambda e: e["type"] == "session.update")[0]["session"]
        assert standin._ws.request.headers["Authorization"] == "Bearer test-voice-key"
        assert standin._ws.request.path == "/v1/realtime?model=test-model"
        assert standin.subprotocols == [None]
        assert update["type"] == "realtime"
        assert update["audio"]["input"]["format"]["rate"] == transport.rate == 24000
        assert update["audio"]["input"]["turn_detection"]["type"] == "server_vad"
        assert update["audio"]["input"]["transcription"]["model"]
        assert update["audio"]["output"]["voice"] == "cedar"
        assert {t["name"] for t in update["tools"]} == {"ask_hermes", "steer_hermes", "cancel_hermes"}
        standin.push({"type": "session.updated"})
        frame = b"\xff\x00" * 2400
        transport.mic.on_frame(frame)
        standin.wait_for(lambda e: e.get("audio") == base64.b64encode(frame).decode())
        standin.wait_for(lambda e: e.get("audio") == base64.b64encode(bytes(len(frame))).decode())
        standin.push({"type": "input_audio_buffer.speech_stopped", "item_id": "i"})
        standin.push({"type": "response.created", "response": {"id": "r"}})
        standin.push({"type": "response.done", "response": {
            "id": "r", "status": "completed", "output": [_call_item("c", "completed")]}})
        standin.push({"type": "conversation.item.input_audio_transcription.completed",
                      "item_id": "i", "transcript": "Orion, check the build"})
        await async_wait_until(lambda: fired, what="the wake-gated hand-off")
        assert fired == [(7, "ask_hermes", "c")]
        session = calls.session(7)
        session.send_function_output("c", {"status": "working"}, respond=False)
        session.speak_verbatim("Build passed.")
        response = standin.wait_for(lambda e: e["type"] == "response.create")[0]["response"]
        assert response["tool_choice"] == "none" and response["conversation"] == "none"
        assert response["input"][0]["content"][0]["text"] == "Build passed."
        assert not any(_forced(e) for e in standin.received)
        standin.push({"type": "response.output_audio.delta", "item_id": "a",
                      "delta": base64.b64encode(frame).decode()})
        await async_wait_until(lambda: frame in _Sink.written, what="the OpenAI audio reaching the speaker")
    finally:
        calls.stop(7)


@pytest.mark.parametrize("has_key", [True, False])
def test_unavailable_openai_session_falls_back_without_retrying(standin, monkeypatch, has_key):
    from speech.voice.openai_realtime import OPENAI_REALTIME

    monkeypatch.setattr("speech.voice.openai_realtime._ENDPOINT", standin.url)
    monkeypatch.setattr("speech.voice.openai_realtime.resolve_openai_audio_api_key",
                        lambda: "test-voice-key" if has_key else "")
    states = []
    session = GrokVoiceSession(load_surface_config({}, provider="openai"), protocol=OPENAI_REALTIME,
                               on_transcript=lambda *_: None, on_state=lambda state, detail: states.append(state),
                               mic_factory=_Mic, playout_sink_factory=_Sink, require_local_audio=False)
    session.start()
    try:
        if has_key:
            standin.wait_for(lambda e: e["type"] == "session.update")
            standin.push({"type": "error", "error": {"code": "invalid_value"}})
        wait_until(lambda: "dead" in states, what="classic fallback after session rejection")
        assert not session.alive and "reconnecting" not in states
        assert standin.connected.is_set() == has_key
    finally:
        session.stop()
