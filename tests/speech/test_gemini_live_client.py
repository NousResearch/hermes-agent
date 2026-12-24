"""Unit tests for the Python Gemini Live voice client and Discord voice-channel routing."""

from __future__ import annotations

import asyncio
import base64
import json
import threading
from typing import Any

import pytest

from gateway.voice_realtime.calls import GrokVoiceCalls, voice_channel_config
from speech.voice import gemini_live, gemini_live_client
from speech.voice.gemini_live_client import (
    GeminiVoiceSession,
    GeminiVoiceSurfaceConfig,
    load_gemini_surface_config,
)
from speech.voice.grok_live_client import GrokVoiceSurfaceConfig
from speech.voice.live_auth import KeyRejected
from speech.voice.live_policy import DEFAULT_GREETING


class _FakeSink:
    def __init__(self) -> None:
        self.writes: list[bytes] = []
        self.clears = 0
        self.closed = False
        self.is_pending = False

    def write(self, chunk: bytes) -> None:
        self.writes.append(chunk)

    def clear(self) -> None:
        self.clears += 1
        self.is_pending = False

    def pending(self) -> bool:
        return self.is_pending

    def close(self) -> None:
        self.closed = True


class _FakeMic:
    def __init__(self, on_frame: Any) -> None:
        self.on_frame = on_frame
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _LocalWsServer:
    """Minimal real ``websockets`` server running on a background thread for loop tests."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._stop_fut: asyncio.Future[None] | None = None
        self.port = 0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> _LocalWsServer:
        self._thread.start()
        assert self._ready.wait(timeout=5.0), "local ws server did not start"
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._stop_fut is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(
                lambda: self._stop_fut.set_result(None) if self._stop_fut and not self._stop_fut.done() else None
            )
        self._thread.join(timeout=5.0)

    def _run(self) -> None:
        import websockets

        asyncio.set_event_loop(self._loop)

        async def _serve() -> None:
            self._stop_fut = self._loop.create_future()
            async with websockets.serve(self._handler, "127.0.0.1", 0) as server:
                self.port = server.sockets[0].getsockname()[1]
                self._ready.set()
                await self._stop_fut

        try:
            self._loop.run_until_complete(_serve())
        finally:
            self._loop.close()


def test_load_gemini_surface_config_defaults_and_parsing():
    default_cfg = load_gemini_surface_config({})
    assert default_cfg.discord is False
    assert default_cfg.voice == "Kore"
    assert default_cfg.require_wake_name == "auto"
    assert default_cfg.wake_names == ()
    assert default_cfg.greeting == DEFAULT_GREETING

    parsed = load_gemini_surface_config({
        "greeting": False,
        "gemini_live": {
            "discord": True,
            "model": "gemini-live-1",
            "voice": "Puck",
            "require_wake_name": "always",
            "wake_names": "Jarvis, Friday",
            "discord_text_mirror": True,
        },
    })
    assert parsed.discord is True
    assert parsed.model == "gemini-live-1"
    assert parsed.voice == "Puck"
    assert parsed.require_wake_name == "true"
    assert parsed.wake_names == ("Jarvis", "Friday")
    assert parsed.discord_text_mirror is True
    assert parsed.greeting == ""

    # Malformed numeric / explicit None values fall back to safe defaults without raising
    malformed = load_gemini_surface_config({
        "gemini_live": {
            "full_duplex": None,
            "idle_pause_seconds": "not-a-number",
            "discord": None,
        }
    })
    assert malformed.full_duplex is True
    assert malformed.idle_pause_seconds == 0.0
    assert malformed.discord is False

    negative_or_bool = load_gemini_surface_config({
        "gemini_live": {"idle_pause_seconds": True}
    })
    assert negative_or_bool.idle_pause_seconds == 0.0


def test_voice_channel_config_precedence():
    assert voice_channel_config({}) is None

    gemini_only = voice_channel_config({"gemini_live": {"discord": True, "idle_pause_seconds": 60}})
    assert isinstance(gemini_only, GeminiVoiceSurfaceConfig)
    assert gemini_only.full_duplex is True
    assert gemini_only.idle_pause_seconds == 0.0

    grok_only = voice_channel_config({"grok_live": {"discord": True}})
    assert isinstance(grok_only, GrokVoiceSurfaceConfig)
    assert grok_only.full_duplex is True
    assert grok_only.idle_pause_seconds == 0.0

    both_prefer_gemini = voice_channel_config({
        "voice_chat_mode": "gemini-live",
        "gemini_live": {"discord": True},
        "grok_live": {"discord": True},
    })
    assert isinstance(both_prefer_gemini, GeminiVoiceSurfaceConfig)

    both_prefer_grok = voice_channel_config({
        "voice_chat_mode": "grok-live",
        "gemini_live": {"discord": True},
        "grok_live": {"discord": True},
    })
    assert isinstance(both_prefer_grok, GrokVoiceSurfaceConfig)


def test_handle_frame_audio_barge_in_transcript_and_resumption():
    sink = _FakeSink()
    started = []
    stopped = []
    transcripts = []

    session = GeminiVoiceSession(
        GeminiVoiceSurfaceConfig(discord=True),
        on_speech_started=lambda: started.append(True),
        on_speech_stopped=lambda u: stopped.append(u),
        on_transcript=lambda text, u: transcripts.append((text, u)),
    )
    session._sink = sink

    # Input transcription opens an utterance
    assert session._handle_frame({
        "serverContent": {"inputTranscription": {"text": "Hello "}}
    }) is False
    assert session._handle_frame({
        "serverContent": {"inputTranscription": {"text": "Hermes"}}
    }) is False
    assert len(started) == 1

    # Model audio closes the utterance and streams 24kHz PCM to sink
    pcm = b"\x01\x02\x03\x04" * 8
    assert session._handle_frame({
        "serverContent": {
            "modelTurn": {
                "parts": [{
                    "inlineData": {
                        "mimeType": "audio/pcm;rate=24000",
                        "data": base64.b64encode(pcm).decode("ascii"),
                    }
                }]
            }
        }
    }) is False
    assert sink.writes == [pcm]
    assert stopped == ["u1"]
    assert transcripts == [("Hello Hermes", "u1")]

    # Barge-in flushes playout sink
    assert session._handle_frame({"serverContent": {"interrupted": True}}) is False
    assert sink.clears == 1

    # Turn complete marks last_response_spoke
    assert session._handle_frame({
        "serverContent": {
            "outputTranscription": {"text": "Hi there"},
            "turnComplete": True,
        }
    }) is False
    assert session.last_response_spoke is True

    # Session resumption handle stored; goAway requests rotation
    assert session._handle_frame({
        "sessionResumptionUpdate": {"resumable": True, "newHandle": "handle-abc-123"}
    }) is False
    assert session._resume_handle == "handle-abc-123"
    assert session._handle_frame({"goAway": {"timeLeft": "5s"}}) is True


def test_tool_call_response_and_post_result_system_note_suppression():
    calls = []
    session = GeminiVoiceSession(
        GeminiVoiceSurfaceConfig(discord=True),
        on_function_call=lambda name, cid, args: calls.append((name, cid, json.loads(args))),
    )
    session._alive = True

    session._handle_frame({
        "toolCall": {
            "functionCalls": [{
                "id": "call-42",
                "name": "ask_hermes",
                "args": {"request": "check git status"},
            }]
        }
    })
    assert calls == [("ask_hermes", "call-42", {"request": "check git status"})]

    session.send_function_output("call-42", {"status": "working"}, respond=False)
    frame = session._ctrl_queue.get_nowait()
    assert frame == {
        "toolResponse": {
            "functionResponses": [{
                "id": "call-42",
                "name": "ask_hermes",
                "response": {"status": "working"},
                "scheduling": "SILENT",
            }]
        }
    }

    # speak_verbatim followed immediately by redundant completion system_note suppresses the latter
    assert session.speak_verbatim("All tests passed.") is True
    session.system_note("Status (do not read out): the task is finished and its result was just said to the user: All tests passed.")
    first = session._ctrl_queue.get_nowait()
    assert "realtimeInput" in first
    assert "All tests passed." in first["realtimeInput"]["text"]
    assert session._ctrl_queue.empty()

    # Normal mid-task status note still queues
    session.system_note("Status (do not read out): still working, now running terminal.")
    note = session._ctrl_queue.get_nowait()
    assert note["clientContent"]["turnComplete"] is False
    assert "still working" in note["clientContent"]["turns"][0]["parts"][0]["text"]


def test_tool_cancellation_silent_receipts_and_unique_fallback_ids():
    calls: list[tuple[str, str, dict[str, Any]]] = []
    session = GeminiVoiceSession(
        GeminiVoiceSurfaceConfig(discord=True),
        on_function_call=lambda name, cid, args: calls.append((name, cid, json.loads(args))),
    )
    session._alive = True

    # toolCallCancellation suppresses matching toolCall (both prior and same-frame)
    session._handle_frame({"toolCallCancellation": {"ids": ["c9"]}})
    session._handle_frame({
        "toolCallCancellation": {"ids": ["c10"]},
        "toolCall": {
            "functionCalls": [
                {"id": "c9", "name": "ask_hermes", "args": {"request": "dropped 1"}},
                {"id": "c10", "name": "ask_hermes", "args": {"request": "dropped 2"}},
                {"name": "steer_hermes", "args": {"message": "first"}},
                {"name": "cancel_hermes", "args": {}},
            ]
        },
    })
    assert [c[0] for c in calls] == ["steer_hermes", "cancel_hermes"]
    assert calls[0][1] != calls[1][1]  # fallback IDs never collide within same millisecond

    # Hand-off receipts (steered/cancelled/working) always carry scheduling=SILENT even with respond=True
    session.send_function_output(calls[0][1], {"status": "steered"}, respond=True)
    session.send_function_output(calls[1][1], {"status": "cancelled"}, respond=True)
    # Errors and busy responses omit scheduling so Gemini can inform the user
    session.send_function_output("err-1", {"error": "Unknown tool: foo"}, respond=True)

    steered = session._ctrl_queue.get_nowait()["toolResponse"]["functionResponses"][0]
    cancelled = session._ctrl_queue.get_nowait()["toolResponse"]["functionResponses"][0]
    err_resp = session._ctrl_queue.get_nowait()["toolResponse"]["functionResponses"][0]
    assert steered["scheduling"] == "SILENT"
    assert cancelled["scheduling"] == "SILENT"
    assert "scheduling" not in err_resp


def test_go_away_defers_until_turn_and_playout_drain():
    sink = _FakeSink()
    session = GeminiVoiceSession(GeminiVoiceSurfaceConfig(discord=True))
    session._sink = sink

    pcm = b"\x01\x02" * 8
    sink.is_pending = True
    assert session._handle_frame({
        "serverContent": {
            "modelTurn": {
                "parts": [{
                    "inlineData": {
                        "mimeType": "audio/pcm;rate=24000",
                        "data": base64.b64encode(pcm).decode("ascii"),
                    }
                }]
            }
        }
    }) is False

    # goAway mid-turn defers rotation instead of cutting off playback
    assert session._handle_frame({"goAway": {"timeLeft": "5s"}}) is False
    # turnComplete alone still waits while the mixer sink has buffered audio
    assert session._handle_frame({"serverContent": {"turnComplete": True}}) is False
    # Once the sink finishes draining, rotation becomes ready
    sink.is_pending = False
    assert session._go_away_ready() is True


def test_clean_close_1000_backs_off_and_exhausts_without_spinning(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(gemini_live_client, "RECONNECT_DELAYS", (0.02, 0.02))
    monkeypatch.setattr(gemini_live_client, "_STABLE_CONNECTION_S", 5.0)

    mints = 0
    ws_connections = 0
    states: list[tuple[str, str]] = []
    dead = threading.Event()

    async def handler(ws: Any) -> None:
        nonlocal ws_connections
        ws_connections += 1
        await ws.recv()  # setup frame
        await ws.send(json.dumps({"setupComplete": {}}))
        await ws.close(code=1000, reason="normal closure")

    with _LocalWsServer(handler) as srv:
        def fake_mint(**_kwargs: Any) -> dict[str, Any]:
            nonlocal mints
            mints += 1
            return {
                "token": f"tok-{mints}",
                "ws_url": f"ws://127.0.0.1:{srv.port}",
                "model": "gemini-3.8-live",
                "voice": "Kore",
            }

        monkeypatch.setattr(gemini_live, "create_gemini_session", fake_mint)

        def on_state(state: str, detail: str) -> None:
            states.append((state, detail))
            if state == "dead":
                dead.set()

        session = GeminiVoiceSession(
            GeminiVoiceSurfaceConfig(discord=True, greeting=""),
            on_state=on_state,
        )
        session.start()
        try:
            assert dead.wait(timeout=5.0), f"session did not reach dead; states={states}"
        finally:
            session.stop()

    # Initial attempt + 2 backoff retries = 3 total connections, never a spin storm
    assert ws_connections == 3
    assert mints == 3
    assert session.alive is False
    assert [s for s, _ in states].count("reconnecting") == 2
    assert states[-1][0] == "dead"


def test_immediate_go_away_counts_against_reconnect_budget(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(gemini_live_client, "RECONNECT_DELAYS", (0.02, 0.02))
    monkeypatch.setattr(gemini_live_client, "_STABLE_CONNECTION_S", 5.0)

    ws_connections = 0
    dead = threading.Event()

    async def handler(ws: Any) -> None:
        nonlocal ws_connections
        ws_connections += 1
        await ws.recv()  # setup frame
        await ws.send(json.dumps({"setupComplete": {}}))
        await ws.send(json.dumps({"goAway": {"timeLeft": "1s"}}))
        await ws.wait_closed()

    with _LocalWsServer(handler) as srv:
        monkeypatch.setattr(
            gemini_live,
            "create_gemini_session",
            lambda **_kw: {
                "token": "tok",
                "ws_url": f"ws://127.0.0.1:{srv.port}",
                "model": "gemini-3.8-live",
                "voice": "Kore",
            },
        )
        session = GeminiVoiceSession(
            GeminiVoiceSurfaceConfig(discord=True, greeting=""),
            on_state=lambda s, _d: dead.set() if s == "dead" else None,
        )
        session.start()
        try:
            assert dead.wait(timeout=5.0)
        finally:
            session.stop()

    assert ws_connections == 3
    assert session.alive is False


@pytest.mark.parametrize(
    "exc",
    [
        gemini_live.MissingGeminiApiKeyError("no Gemini API key"),
        KeyRejected("Gemini Live", "Gemini", 401, "API key not valid", "GEMINI_API_KEY"),
        RuntimeError("Gemini Live API request failed (403): Generative Language API disabled"),
        RuntimeError("Gemini Live API request failed (404): model not found"),
    ],
)
def test_permanent_credential_failure_goes_dead_immediately(monkeypatch: pytest.MonkeyPatch, exc: Exception):
    attempts = 0
    states: list[tuple[str, str]] = []
    dead = threading.Event()

    def failing_mint(**_kwargs: Any) -> dict[str, Any]:
        nonlocal attempts
        attempts += 1
        raise exc

    monkeypatch.setattr(gemini_live, "create_gemini_session", failing_mint)

    def on_state(state: str, detail: str) -> None:
        states.append((state, detail))
        if state == "dead":
            dead.set()

    session = GeminiVoiceSession(GeminiVoiceSurfaceConfig(discord=True), on_state=on_state)
    session.start()
    try:
        assert dead.wait(timeout=2.0), f"expected immediate dead state; got {states}"
    finally:
        session.stop()

    assert attempts == 1
    assert session.alive is False
    assert [s for s, _ in states] == ["connecting", "dead"]


def test_session_loop_audio_tools_and_resumption_rotation(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(gemini_live_client, "_STABLE_CONNECTION_S", 0.0)
    monkeypatch.setattr(gemini_live_client, "RECONNECT_DELAYS", (0.02,))

    received_frames: list[dict[str, Any]] = []
    resume_handles_seen: list[str] = []
    rotated_connected = threading.Event()
    got_tool_response = threading.Event()
    got_audio_stream_end = threading.Event()
    conn_num = 0
    sink = _FakeSink()
    mic_holder: list[_FakeMic] = []
    tool_calls: list[tuple[str, str, str]] = []

    async def handler(ws: Any) -> None:
        nonlocal conn_num
        conn_num += 1
        this_conn = conn_num
        setup_frame = json.loads(await ws.recv())
        received_frames.append(setup_frame)
        await ws.send(json.dumps({"setupComplete": {}}))

        if this_conn == 1:
            # Read greeting frame + mic audio frame + audioStreamEnd
            greeting_frame = json.loads(await ws.recv())
            received_frames.append(greeting_frame)
            audio_frame = json.loads(await ws.recv())
            received_frames.append(audio_frame)
            end_frame = json.loads(await ws.recv())
            received_frames.append(end_frame)
            if end_frame.get("realtimeInput", {}).get("audioStreamEnd") is True:
                got_audio_stream_end.set()

            # Send 24kHz audio + toolCall + resumption handle + goAway
            await ws.send(json.dumps({
                "serverContent": {
                    "modelTurn": {
                        "parts": [{
                            "inlineData": {
                                "mimeType": "audio/pcm;rate=24000",
                                "data": base64.b64encode(b"\x10\x20" * 4).decode("ascii"),
                            }
                        }]
                    },
                    "turnComplete": True,
                },
                "toolCall": {
                    "functionCalls": [{"id": "c1", "name": "ask_hermes", "args": {"request": "hi"}}]
                },
            }))
            tool_resp = json.loads(await ws.recv())
            received_frames.append(tool_resp)
            got_tool_response.set()

            await ws.send(json.dumps({
                "sessionResumptionUpdate": {"resumable": True, "newHandle": "resume-xyz"},
                "goAway": {"timeLeft": "2s"},
            }))
            await ws.wait_closed()
        else:
            rotated_connected.set()
            await ws.wait_closed()

    with _LocalWsServer(handler) as srv:
        def fake_mint(**kwargs: Any) -> dict[str, Any]:
            resume_handles_seen.append(str(kwargs.get("resume_handle") or ""))
            return {
                "token": "tok",
                "ws_url": f"ws://127.0.0.1:{srv.port}",
                "model": "gemini-3.8-live",
                "voice": "Kore",
            }

        monkeypatch.setattr(gemini_live, "create_gemini_session", fake_mint)

        def on_fc(name: str, cid: str, args_json: str) -> None:
            tool_calls.append((name, cid, args_json))
            session.send_function_output(cid, {"status": "working"}, respond=True)

        connected_once = threading.Event()
        session = GeminiVoiceSession(
            GeminiVoiceSurfaceConfig(discord=True, greeting="Hello from profile"),
            on_state=lambda s, _d: connected_once.set() if s == "connected" else None,
            on_function_call=on_fc,
            mic_factory=lambda cb: (mic_holder.append(_FakeMic(cb)), mic_holder[-1])[1],
            playout_sink_factory=lambda: sink,
        )
        session.start()
        session.set_armed(True)
        try:
            assert connected_once.wait(timeout=5.0)
            mic_holder[0].on_frame(b"\x00\x01" * 160)
            assert got_audio_stream_end.wait(timeout=3.0)
            assert got_tool_response.wait(timeout=3.0)
            assert rotated_connected.wait(timeout=3.0)
        finally:
            session.stop()

    assert received_frames[0] == {"setup": {"model": "models/gemini-3.8-live"}}
    assert "Hello from profile" in received_frames[1]["realtimeInput"]["text"]
    assert received_frames[2]["realtimeInput"]["audio"]["mimeType"] == "audio/pcm;rate=16000"
    assert received_frames[3] == {"realtimeInput": {"audioStreamEnd": True}}
    assert sink.writes == [b"\x10\x20" * 4]
    assert tool_calls == [("ask_hermes", "c1", '{"request": "hi"}')]
    assert received_frames[4]["toolResponse"]["functionResponses"][0]["scheduling"] == "SILENT"
    assert resume_handles_seen[:2] == ["", "resume-xyz"]
    assert mic_holder[0].closed is True
    assert sink.closed is True


def test_grok_voice_calls_starts_and_stops_gemini_session(monkeypatch: pytest.MonkeyPatch):
    opened: dict[str, int] = {"mic": 0, "speaker": 0, "forgot": 0}
    dead = threading.Event()

    class _FakeTransport:
        def open_mic(self, guild_id: int, on_frame: Any) -> _FakeMic:
            del guild_id
            opened["mic"] += 1
            return _FakeMic(on_frame)

        def open_speaker(self, guild_id: int) -> _FakeSink:
            del guild_id
            opened["speaker"] += 1
            return _FakeSink()

        def forget(self, guild_id: int) -> None:
            del guild_id
            opened["forgot"] += 1

        async def post_line(self, guild_id: int, text: str) -> None:
            del guild_id, text
            dead.set()

        def bot_name(self) -> str:
            return "Hermes"

        def human_count(self, guild_id: int) -> int:
            del guild_id
            return 1

        def speaker_id(self, guild_id: int) -> int:
            del guild_id
            return 42

        def utterance_started(self, guild_id: int) -> None:
            del guild_id

        def utterance_speaker(self, guild_id: int) -> int:
            del guild_id
            return 42

        def touch(self, guild_id: int) -> None:
            del guild_id

    monkeypatch.setattr(
        gemini_live,
        "create_gemini_session",
        lambda **_kw: (_ for _ in ()).throw(gemini_live.MissingGeminiApiKeyError("missing")),
    )

    async def _exercise() -> None:
        calls = GrokVoiceCalls(_FakeTransport(), lambda *_args: None)
        cfg = GeminiVoiceSurfaceConfig(discord=True)
        assert calls.start(123, cfg) is True
        assert calls.has_session(123) is True
        assert isinstance(calls._sessions[123], GeminiVoiceSession)
        # Wait briefly for permanent MissingGeminiApiKeyError -> dead -> post_line
        for _ in range(50):
            if dead.is_set():
                break
            await asyncio.sleep(0.02)
        assert dead.is_set()
        calls.stop(123)
        assert calls.has_session(123) is False

    asyncio.run(_exercise())
    assert opened == {"mic": 1, "speaker": 1, "forgot": 1}


def test_reset_connection_state_drains_stale_audio_and_tool_responses_only():
    session = GeminiVoiceSession(GeminiVoiceSurfaceConfig(discord=True))
    session._alive = True
    session.set_armed(True)
    session._on_mic_frame(b"\x01\x02" * 80)
    session.send_function_output("old-call", {"status": "working"})
    session.speak_verbatim("Final answer to keep.")
    session.system_note("Status (do not read out): still working.")

    session._reset_connection_state()

    assert session._audio_queue.empty()
    remaining = []
    while not session._ctrl_queue.empty():
        remaining.append(session._ctrl_queue.get_nowait())
    assert len(remaining) == 2
    assert "realtimeInput" in remaining[0]
    assert "clientContent" in remaining[1]


def test_stop_during_wait_setup_complete_exits_promptly(monkeypatch: pytest.MonkeyPatch):
    setup_received = threading.Event()
    states: list[str] = []

    async def handler(ws: Any) -> None:
        await ws.recv()  # setup frame; intentionally never send setupComplete
        setup_received.set()
        await ws.wait_closed()

    with _LocalWsServer(handler) as srv:
        monkeypatch.setattr(
            gemini_live,
            "create_gemini_session",
            lambda **_kw: {
                "token": "tok",
                "ws_url": f"ws://127.0.0.1:{srv.port}",
                "model": "gemini-3.8-live",
                "voice": "Kore",
            },
        )
        session = GeminiVoiceSession(
            GeminiVoiceSurfaceConfig(discord=True, greeting=""),
            on_state=lambda s, _d: states.append(s),
        )
        session.start()
        assert setup_received.wait(timeout=3.0)
        session.stop()

    assert session._thread is None
    assert "connected" not in states


def test_mixin_voice_realtime_config_fallback_honors_gemini_text_mirror(monkeypatch: pytest.MonkeyPatch):
    from gateway.voice_realtime import mixin as mixin_mod

    monkeypatch.setattr(
        mixin_mod,
        "load_config_readonly",
        lambda: {
            "voice": {
                "gemini_live": {"discord": True, "discord_text_mirror": True},
                "grok_live": {"discord": False, "discord_text_mirror": False},
            }
        },
    )
    cfg = mixin_mod.GatewayVoiceRealtimeMixin._voice_realtime_config()
    assert isinstance(cfg, GeminiVoiceSurfaceConfig)
    assert cfg.discord_text_mirror is True
