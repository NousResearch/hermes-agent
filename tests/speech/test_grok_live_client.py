"""The Grok Voice Python client (``speech.voice.grok_live_client``) against a local stand-in of
xAI's realtime socket: what goes on the wire, in what order, and how refusals end a call."""

from __future__ import annotations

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
    def __init__(self, on_frame):
        self.on_frame = on_frame

    def close(self):
        pass


class _Sink:
    def write(self, chunk):
        pass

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


def _session(mint, on_transcript=lambda text: None, on_state=None):
    return GrokVoiceSession(load_surface_config({"greeting": True}), mint_fn=mint, on_transcript=on_transcript,
                            on_state=on_state, mic_factory=_Mic, playout_sink_factory=_Sink,
                            require_local_audio=False)


def test_call_uses_the_engines_grant_and_queues_forced_speech(standin):
    heard: list[str] = []
    session = _session(lambda voice, history: {"url": standin.url, "token": "eph-123",
                                               "session_update": SESSION_UPDATE},
                       on_transcript=heard.append)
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
        wait_until(lambda: not session._active_response, what="the greeting to finish")  # an idle call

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
