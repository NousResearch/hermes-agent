"""Unit tests for the Python Gemini Live voice client and Discord voice-channel routing."""

from __future__ import annotations

import base64
import json
import time

from gateway.voice_realtime.calls import voice_channel_config
from speech.voice.gemini_live_client import (
    GeminiVoiceSession,
    GeminiVoiceSurfaceConfig,
    load_gemini_surface_config,
)
from speech.voice.grok_live_client import GrokVoiceSurfaceConfig


class _FakeSink:
    def __init__(self) -> None:
        self.writes: list[bytes] = []
        self.clears = 0
        self.closed = False

    def write(self, chunk: bytes) -> None:
        self.writes.append(chunk)

    def clear(self) -> None:
        self.clears += 1

    def pending(self) -> bool:
        return False

    def close(self) -> None:
        self.closed = True


def test_load_gemini_surface_config_defaults_and_parsing():
    default_cfg = load_gemini_surface_config({})
    assert default_cfg.discord is False
    assert default_cfg.voice == "Kore"
    assert default_cfg.require_wake_name == "auto"
    assert default_cfg.wake_names == ()

    parsed = load_gemini_surface_config({
        "gemini_live": {
            "discord": True,
            "model": "gemini-live-1",
            "voice": "Puck",
            "require_wake_name": "always",
            "wake_names": "Jarvis, Friday",
            "discord_text_mirror": True,
        }
    })
    assert parsed.discord is True
    assert parsed.model == "gemini-live-1"
    assert parsed.voice == "Puck"
    assert parsed.require_wake_name == "true"
    assert parsed.wake_names == ("Jarvis", "Friday")
    assert parsed.discord_text_mirror is True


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
