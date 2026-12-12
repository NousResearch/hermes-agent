"""Crowded Discord voice channels: with two or more people in the call, Grok Voice may hand work
to Hermes only for an utterance addressed to it by a wake name (``voice/grok_voice.py``). SDK-free:
the gate runs on the adapter's channel roster and the session's tool calls."""

from __future__ import annotations

import asyncio
import json

from plugins.platforms.discord.voice.grok_voice import DiscordGrokVoice
from speech.voice.grok_live_client import load_surface_config

GUILD = 111


class _Session:
    alive = True
    config = load_surface_config({})

    def __init__(self):
        self.outputs: list[tuple[str, dict, bool]] = []
        self.cancelled = 0

    def send_function_output(self, call_id, output, *, respond=True):
        self.outputs.append((call_id, output, respond))

    def cancel_response(self):
        self.cancelled += 1


class _Adapter:
    _client = None
    _voice_sources: dict = {}

    def __init__(self, humans: int):
        self.members = [{"is_bot": False}] * humans + [{"is_bot": True}]
        self.fired: list[tuple] = []

    def get_voice_channel_info(self, guild_id):
        return {"members": self.members}

    def _voice_function_call_callback(self, guild_id, name, call_id, args_json):
        self.fired.append((name, call_id, json.loads(args_json)["request"]))


def _call(humans: int, utterance: str):
    adapter = _Adapter(humans)
    grok = DiscordGrokVoice(adapter)
    session = _Session()
    grok._sessions[GUILD] = session
    grok.last_speaker[GUILD] = 42
    asyncio.run(grok._on_transcript(GUILD, utterance))
    grok._gate_function_call(GUILD, "ask_hermes", "c1", json.dumps({"request": "check the weather"}), loop=None)
    return adapter, session


def test_crowded_room_ignores_a_hand_off_nobody_addressed():
    adapter, session = _call(2, "what's the weather like")
    assert adapter.fired == []
    assert session.outputs == [("c1", session.outputs[0][1], False)] and session.outputs[0][1]["status"] == "ignored"
    assert session.cancelled >= 1


def test_wake_name_or_a_one_person_call_lets_the_hand_off_through():
    for humans, utterance in ((2, "Hermes, what's the weather like"), (1, "what's the weather like")):
        adapter, session = _call(humans, utterance)
        assert adapter.fired == [("ask_hermes", "c1", "check the weather")]
        assert session.outputs == []
