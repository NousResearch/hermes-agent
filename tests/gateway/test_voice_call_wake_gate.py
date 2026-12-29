"""Crowded voice channels: with two or more people in the call, Grok Voice may hand work to Hermes
only for an utterance addressed to it by a wake name (``gateway/voice_realtime/calls.py``).
SDK-free: the gate runs on the transport's roster and the session's tool calls."""

from __future__ import annotations

import asyncio
import json

from gateway.voice_realtime.calls import GrokVoiceCalls
from speech.voice.grok_live_client import load_surface_config

GUILD = 111


class _Session:
    alive = True
    last_response_spoke = False
    config = load_surface_config({})

    def __init__(self):
        self.outputs: list[tuple[str, dict, bool]] = []
        self.cancelled = 0

    def send_function_output(self, call_id, output, *, respond=True):
        self.outputs.append((call_id, output, respond))

    def cancel_response(self):
        self.cancelled += 1


class _Transport:
    def __init__(self, humans: int):
        self.humans = humans

    def human_count(self, guild_id):
        return self.humans

    def bot_name(self):
        return "Athena"

    def speaker_id(self, guild_id):
        return 42

    def touch(self, guild_id):
        pass

    def utterance_started(self, guild_id):
        pass

    def utterance_speaker(self, guild_id):
        return 42


def _call(humans: int, utterance: str):
    fired: list[tuple] = []
    calls = GrokVoiceCalls(_Transport(humans),
                           lambda guild, name, call_id, args: fired.append((name, call_id, json.loads(args)["request"])))
    session = _Session()
    calls._sessions[GUILD] = session
    calls._on_speech_stopped(GUILD, "item_1")
    asyncio.run(calls._on_transcript(GUILD, utterance, "item_1"))
    calls._gate_function_call(GUILD, "ask_hermes", "c1", json.dumps({"request": "check the weather"}), loop=None)
    return fired, session, calls


def test_crowded_room_ignores_a_hand_off_nobody_addressed():
    fired, session, _calls = _call(2, "what's the weather like")
    assert fired == []
    assert [(c, o["status"], r) for c, o, r in session.outputs] == [("c1", "ignored", False)]
    assert session.cancelled >= 1


def test_wake_name_bot_name_or_a_one_person_call_lets_the_hand_off_through():
    for humans, utterance in ((2, "Hermes, what's the weather like"), (2, "what's the weather like, Athena"),
                              (1, "what's the weather like")):
        fired, session, calls = _call(humans, utterance)
        assert fired == [("ask_hermes", "c1", "check the weather")]
        assert session.outputs == []
        assert calls.speaker_id(GUILD) == 42  # the hand-off's turn goes to the speaker of that utterance


class _Loop:
    """Scheduling is recorded, never run: the hand-off's fallback timer must not fire here."""

    def call_soon_threadsafe(self, fn, *args):
        pass

    def call_later(self, delay, fn):
        pass


def test_a_new_utterance_is_never_judged_by_the_previous_ones_wake_decision():
    fired, session, calls = _call(2, "Hermes, what's the weather like")  # A: addressed, its ask ran
    calls._on_speech_started(GUILD, _Loop())  # B starts: a side conversation
    calls._on_speech_stopped(GUILD, "item_2")
    calls._gate_function_call(GUILD, "ask_hermes", "c2", json.dumps({"request": "book it"}), loop=_Loop())
    assert len(fired) == 1  # B's ask waits for B's own transcript instead of riding A's
    asyncio.run(calls._on_transcript(GUILD, "yeah book it for Friday", "item_2"))
    assert len(fired) == 1 and session.outputs[-1][0] == "c2" and session.outputs[-1][1]["status"] == "ignored"


def test_gateway_gives_each_voice_capable_adapter_one_call_owner_bound_to_it():
    from types import SimpleNamespace

    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    dispatched: list[tuple] = []
    runner._handle_voice_channel_function_call = lambda *args, adapter: dispatched.append((*args, adapter))
    adapter = SimpleNamespace(voice_call_transport=_Transport(1), _voice_live_calls=None)
    plain = SimpleNamespace()  # a platform without voice calls gets nothing

    runner._bind_voice_input_callback(adapter)
    runner._bind_voice_input_callback(plain)
    calls = adapter._voice_live_calls
    assert isinstance(calls, GrokVoiceCalls) and calls.transport is adapter.voice_call_transport
    assert not hasattr(plain, "_voice_live_calls")

    runner._bind_voice_input_callback(adapter)  # a reconnect re-binds: live calls survive it
    assert adapter._voice_live_calls is calls
    calls._fire(GUILD, "ask_hermes", "c9", "{}")
    assert dispatched == [(GUILD, "ask_hermes", "c9", "{}", adapter)]


def test_only_the_hand_off_turn_itself_goes_voice_only():
    """Decided per turn at its start: a typed turn beside a running hand-off keeps its text."""
    from types import SimpleNamespace

    from gateway.run import GatewayRunner
    from gateway.run_turn_runner import TurnRunner
    from gateway.turn_context import TurnContext
    from speech.voice.live_delegation import LiveDelegationController

    class _Runner:
        def submit(self, task):
            return True

        def is_busy(self):
            return True

        def is_queue_empty(self):
            return True

    ctrl = LiveDelegationController(_Session(), _Runner())
    ctrl.on_function_call("ask_hermes", "c1", json.dumps({"request": "check the build"}))
    runner = object.__new__(GatewayRunner)
    runner._voice_realtime_controllers = {("default", GUILD): ctrl}
    runner._voice_realtime_binding_for_chat = lambda source: (SimpleNamespace(), GUILD)
    runner._voice_realtime_controller = lambda adapter, guild: ctrl
    runner._voice_discord_text_mirror = lambda controller, reload=True: False

    typed = TurnContext(source=SimpleNamespace(chat_id="123"), message="what's for lunch")
    runner._voice_consult_mark_turn(typed, "text")
    assert not typed.voice_consult_turn and not typed.voice_consult_silent

    spoken = TurnContext(source=SimpleNamespace(chat_id="123"), message="check the build")
    runner._voice_consult_mark_turn(spoken, "text")
    assert spoken.voice_consult_turn and spoken.voice_consult_silent
    # No streamed draft or commentary for it: the final send alone could not hold those back.
    assert TurnRunner(runner, spoken)._setup_stream_consumer("discord") == (None, None, None, False)


class _Room(_Transport):
    """Two people take turns; ``talker`` is who is speaking right now."""

    def __init__(self):
        super().__init__(2)
        self.talker = 0
        self.started: list[int] = []

    def utterance_started(self, guild_id):
        self.started.append(self.talker)

    def utterance_speaker(self, guild_id):
        return self.talker

    def speaker_id(self, guild_id):
        return self.talker


def test_a_hand_off_is_credited_to_the_person_whose_utterance_caused_it():
    """require_wake_name: off with two speakers. Alice speaks, then Bob asks for work; Bob's tool
    call lands on the session thread before either transcript has run on the loop, and Alice is
    still the room's latest transcribed speaker. The turn must be Bob's."""
    room = _Room()
    credited: list[int] = []
    calls = GrokVoiceCalls(room, lambda guild, name, call_id, args: credited.append(calls.speaker_id(guild)))
    session = _Session()
    session.config = load_surface_config({"grok_live": {"require_wake_name": "off"}})
    calls._sessions[GUILD] = session

    for user in (1001, 2002):  # Alice, then Bob: started -> audio -> stopped, on the session thread
        room.talker = user
        calls._on_speech_started(GUILD, _Loop())
        calls._on_speech_stopped(GUILD, f"item_{user}")
    room.talker = 1001  # Alice starts talking again before Bob's hand-off is dispatched
    calls._gate_function_call(GUILD, "ask_hermes", "c1", json.dumps({"request": "book it"}), loop=None)
    asyncio.run(calls._on_transcript(GUILD, "Alice: sounds good", "item_1001"))  # late, out of order: changes nothing
    asyncio.run(calls._on_transcript(GUILD, "Bob: book it for Friday", "item_2002"))
    assert credited == [2002]
    assert calls._dispatch_speaker == {}  # the dispatch-scoped speaker never outlives its hand-off


def test_one_speakers_late_wake_name_never_releases_another_speakers_hand_off():
    """Alice says "Hermes, hello"; Bob, in a side conversation, says "check the build" and the voice
    calls ask_hermes for it before either transcript reached the loop. Alice's transcript (wake name)
    lands first: it decides Alice's utterance, never Bob's held hand-off."""
    room = _Room()
    fired: list[str] = []
    calls = GrokVoiceCalls(room, lambda guild, name, call_id, args: fired.append(call_id))
    session = _Session()
    calls._sessions[GUILD] = session
    for user in (1001, 2002):
        room.talker = user
        calls._on_speech_started(GUILD, _Loop())
        calls._on_speech_stopped(GUILD, f"item_{user}")
    calls._gate_function_call(GUILD, "ask_hermes", "c-bob", json.dumps({"request": "check the build"}), loop=_Loop())
    asyncio.run(calls._on_transcript(GUILD, "Hermes, hello", "item_1001"))
    assert fired == []  # Alice's wake name is Alice's, not a pass for Bob's request
    assert session.cancelled == 0  # nor does it cut the reply in flight
    asyncio.run(calls._on_transcript(GUILD, "check the build", "item_2002"))
    assert fired == []
    assert [(c, o["status"]) for c, o, _r in session.outputs] == [("c-bob", "ignored")]


def test_discord_realtime_is_opt_in_and_uses_the_selected_profiles_wake_policy(tmp_path, monkeypatch):
    from gateway.voice_realtime.calls import voice_channel_config

    assert voice_channel_config({"voice_chat_mode": "gpt-live"}) is None
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "voice:\n  openai_realtime:\n    discord: true\n    wake_names: [Orion]\n"
        "    require_wake_name: true\n    discord_text_mirror: true\n", encoding="utf-8")
    cfg = GrokVoiceCalls.load_config()
    assert cfg is not None and cfg.provider == "openai"
    assert cfg.full_duplex and not cfg.idle_pause_seconds
    assert cfg.require_wake_name == "true" and cfg.wake_names == ("Orion",)
    assert cfg.discord_text_mirror
    assert voice_channel_config({"grok_live": {"discord": True}}).provider == "grok"
    assert voice_channel_config({"grok_live": {"discord": True}, "openai_realtime": {"discord": True}}) is None
