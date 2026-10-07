"""``auxiliary.voice_chat``: a voice turn runs on the voice model, the next turn on the main one.

Two real loopback providers; the agent talks HTTP to both, so the assertion is on what each
server actually received rather than on agent attributes.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from run_agent import AIAgent
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall, write_hermes_home
from tools.registry import registry

# A tool whose run is when the user speaks (or types) over the turn: each ``_ASIDE_STEERS`` entry is
# one ``steer(text, voice=...)`` the way a client's session.steer lands while a tool works.
# Registered at module level like the built-in tools.
_ASIDE_TOOL = "voice_aside_probe"
_ASIDE_AGENT: list = []
_ASIDE_STEERS: list = []


def _aside_tool(args, **_kwargs):
    for text, voice in _ASIDE_STEERS:
        _ASIDE_AGENT[0].steer(text, **({"voice": voice} if voice else {}))
    return "forecast: Lisbon 15, Madrid 12, Paris 11"


registry.register(
    name=_ASIDE_TOOL, toolset=_ASIDE_TOOL, handler=_aside_tool, override=True,
    schema={"name": _ASIDE_TOOL, "description": "weather probe",
            "parameters": {"type": "object", "properties": {}, "required": []}},
)


def _agent(home: Path, main_url: str):
    return AIAgent(
        model="fake-model", provider="custom", base_url=main_url, api_key="sk-fake-e2e",
        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"],
    )


@pytest.mark.parametrize("voice_window_ok", [True, False])
def test_voice_turn_routes_then_restores(tmp_path, monkeypatch, voice_window_ok):
    with FakeLLMServer([Text("main one"), Text("main two")]) as main, \
            FakeLLMServer([Text("voice reply")]) as voice:
        context = "128000" if voice_window_ok else "1000"
        home = write_hermes_home(tmp_path / ".hermes", main.base_url, extra_config=(
            "auxiliary:\n  voice_chat:\n    provider: custom\n"
            f"    base_url: {voice.base_url}\n    model: voice-model\n    api_key: sk-fake-voice\n"
            "custom_providers:\n  - name: voice\n"
            f"    base_url: {voice.base_url}\n    models:\n      voice-model:\n        context_length: {context}\n"
        ))
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = _agent(home, main.base_url)

        agent.reasoning_config = {"enabled": True, "effort": "high"}
        first = agent.run_conversation("typed question")
        # Verdicts the main route earned: the voice route starts without them, main gets them back.
        agent._stream_options_unsupported = True
        agent._codex_reasoning_replay_enabled, agent._codex_reasoning_replay_rejected = False, True
        agent._voice_turn_pending = True
        spoken = agent.run_conversation("spoken question", conversation_history=first["messages"])
        agent.run_conversation("typed again", conversation_history=spoken["messages"])
        assert agent._stream_options_unsupported is True
        assert (agent._codex_reasoning_replay_enabled, agent._codex_reasoning_replay_rejected) == (False, True)
        assert "stream_options" not in main.main_requests()[-1]

        main_models = [r["model"] for r in main.main_requests()]
        voice_models = [r["model"] for r in voice.main_requests()]
        if voice_window_ok:
            assert voice_models == ["voice-model"]
            assert "stream_options" in voice.main_requests()[0]
            # Unconfigured voice effort: the voice turn goes out with reasoning off, the main turns untouched.
            assert voice.main_requests()[0]["reasoning_effort"] == "none"
            assert {r["reasoning_effort"] for r in main.main_requests()} == {"high"}
            assert main_models == ["fake-model", "fake-model"]
            assert spoken["model"] == "voice-model"
        else:  # too large for the voice model's window: the main model answers, nothing compacts
            assert voice_models == []
            assert main_models == ["fake-model"] * 3
        assert agent.model == "fake-model"
        assert agent.base_url.rstrip("/") == main.base_url.rstrip("/")
        assert agent._fallback_activated is False


@pytest.mark.parametrize("model,api_mode,expected", [
    ("gpt-6-astra", "codex_responses", "low"),        # Responses ladder has no "none"
    ("claude-opus-5-5", "anthropic_messages", "low"),  # mandatory thinking
    ("gpt-5.6-sol", "codex_responses", None),          # "none" is on its ladder: stays off
    ("claude-sonnet-4-6", "anthropic_messages", None),  # accepts thinking.type=disabled
])
def test_reasoning_off_falls_to_the_lowest_valid_level(model, api_mode, expected):
    from types import SimpleNamespace

    from agent.voice_turn_route import _voice_reasoning

    agent = SimpleNamespace(model=model, api_mode=api_mode, provider="custom",
                            base_url="https://api.openai.com/v1" if "gpt" in model else "https://api.anthropic.com")
    got = _voice_reasoning(agent, {"enabled": False})
    assert got == ({"enabled": True, "effort": expected} if expected else {"enabled": False})


def test_session_runtime_view_preserves_requested_provider_during_voice_turn():
    from agent.voice_turn_route import session_runtime_view

    main = SimpleNamespace(
        model="voice-model", provider="custom", requested_provider="custom:voice",
        base_url="https://voice.example/v1", api_mode="chat_completions",
        reasoning_config={"enabled": False}, _voice_route_state=None,
    )
    main._voice_route_state = {
        "snapshot": {
            "model": "main-model", "provider": "custom", "requested_provider": "custom:main",
            "base_url": "https://main.example/v1", "api_mode": "chat_completions",
        },
        "reasoning_config": {"enabled": True},
    }
    view = session_runtime_view(main)
    assert (view.provider, view.requested_provider) == ("custom", "custom:main")


def test_voice_usage_never_becomes_the_session_route(tmp_path):
    from persistence.conversation.usage import BillingRoute, TokenCounts, UsageDelta
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_read import session_row
    from tests.fixtures.storage_seed import seed_session

    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, "s1", "cli", model="main-model")
        db.usage.queue_usage("s1", UsageDelta(tokens=TokenCounts(input_tokens=10, output_tokens=5), api_call_count=1,
                                              route=BillingRoute(model="voice-model", billing_provider="voicep"),
                                              task="voice_chat"))
        assert db.usage.flush_usage()
        row = session_row(db, "s1")
        assert row["model"] == "main-model"
        assert row["input_tokens"] == 10
        assert db.usage.auxiliary_usage_by_task("s1")["voice_chat"].tokens.input_tokens == 10
        assert db.usage.recent_route("s1") is None


@pytest.mark.parametrize("separate_voice_model", [False, True])
@pytest.mark.parametrize("voice_effort", [None, "low", "none"])
def test_mid_voice_turn_reports_the_sessions_own_route(tmp_path, monkeypatch, separate_voice_model, voice_effort):
    """Desktop adopts session.info's effort/model into the composer that seeds new chats: a live
    voice turn's explicit effort (and voice model) must never become the chat's own setting."""
    from agent.voice_turn_route import begin_voice_turn_route, end_voice_turn_route
    from agent.chat_completion_helpers import build_api_kwargs
    from tui_gateway.server import _runtime_model_config, _session_info

    with FakeLLMServer([]) as main, FakeLLMServer([]) as voice:
        extra = "auxiliary:\n  voice_chat:\n"
        if separate_voice_model:
            extra += ("    provider: custom\n"
                      f"    base_url: {voice.base_url}\n    model: voice-model\n    api_key: sk-fake-voice\n")
        if voice_effort is not None:
            extra += f"    reasoning_effort: {voice_effort}\n"
        elif not separate_voice_model:
            extra = ""  # exercise a truly unconfigured voice slot
        home = write_hermes_home(tmp_path / ".hermes", main.base_url, extra_config=extra)
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = _agent(home, main.base_url)
        agent.reasoning_config = {"enabled": True, "effort": "high"}
        agent._voice_turn_pending = True
        begin_voice_turn_route(agent, [{"role": "user", "content": "hi"}], "system")
        try:
            sent = voice_effort or "none"  # the shipped voice effort
            expected = {"enabled": False} if sent == "none" else {"enabled": True, "effort": sent}
            assert agent.reasoning_config == expected
            wire = build_api_kwargs(agent, [{"role": "user", "content": "hi"}], [])
            assert wire["reasoning_effort"] == sent
            assert agent.model == ("voice-model" if separate_voice_model else "fake-model")
            info = _session_info(agent, {})
            persisted = _runtime_model_config(agent)
            assert (info["reasoning_effort"], info["model"]) == ("high", "fake-model")
            assert persisted["reasoning_config"] == {"enabled": True, "effort": "high"}
            assert persisted["model"] == "fake-model"
        finally:
            end_voice_turn_route(agent)
        assert _session_info(agent, {})["reasoning_effort"] == "high"


@pytest.mark.parametrize("concise", [True, False])
def test_spoken_reply_note_rides_only_the_spoken_turns_user_message(tmp_path, monkeypatch, concise):
    """A turn whose reply is heard carries the brief-spoken-reply note and the user's
    ``voice.instructions`` on its user message; the next typed turn does not, the system prompt never
    varies, and ``voice.concise_responses: false`` withholds only the brief-reply guidance."""
    from agent.voice_turn_route import VOICE_TURN_NOTE

    mine = "Always reply in English."
    with FakeLLMServer([Text("one"), Text("two"), Text("three")]) as main:
        extra = f"voice:\n  instructions: {mine!r}\n" + ("" if concise else "  concise_responses: false\n")
        home = write_hermes_home(tmp_path / ".hermes", main.base_url, extra_config=extra)
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = _agent(home, main.base_url)

        first = agent.run_conversation("typed question")
        agent._spoken_reply_pending = True
        spoken = agent.run_conversation("spoken question", conversation_history=first["messages"])
        agent.run_conversation("typed again", conversation_history=spoken["messages"])

        def last_user(body):
            content = next(m["content"] for m in reversed(body["messages"]) if m["role"] == "user")
            return content if isinstance(content, str) else "".join(p.get("text", "") for p in content)

        users = [last_user(body) for body in main.main_requests()]
        assert [VOICE_TURN_NOTE in u for u in users] == [False, concise, False]
        assert [mine in u for u in users] == [False, True, False]
        assert len({body["messages"][0]["content"] for body in main.main_requests()}) == 1
        # The persisted transcript keeps what the user said.
        assert all(VOICE_TURN_NOTE not in str(m.get("content")) and mine not in str(m.get("content"))
                   for m in spoken["messages"] if m.get("role") == "user")


def test_live_voice_delegation_takes_only_the_voice_reasoning(tmp_path, monkeypatch):
    """A GPT-Live/Grok/Gemini delegation (surface ``voice-live``) is waited on out loud: it runs
    reasoning off on the SESSION's model (never the voice_chat model, no spoken-style note), and the
    next typed turn sends the session's effort again."""
    from agent.voice_turn_route import VOICE_TURN_NOTE
    from gateway.session_surface import arm_surface_turn, surface_turn_scope

    with FakeLLMServer([Text("one"), Text("two"), Text("three")]) as main, FakeLLMServer([]) as voice:
        home = write_hermes_home(tmp_path / ".hermes", main.base_url, extra_config=(
            "auxiliary:\n  voice_chat:\n    provider: custom\n"
            f"    base_url: {voice.base_url}\n    model: voice-model\n    api_key: sk-fake-voice\n"))
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = _agent(home, main.base_url)
        agent.reasoning_config = {"enabled": True, "effort": "high"}
        history = None
        for surface in ({}, {"surface": "voice-live", "voice_context": "user: book it"}, {}):
            with surface_turn_scope(surface):
                arm_surface_turn(agent)
            history = agent.run_conversation("question", conversation_history=history)["messages"]

        requests = main.main_requests()
        assert [r["reasoning_effort"] for r in requests] == ["high", "none", "high"]
        assert [r["model"] for r in requests] == ["fake-model"] * 3
        assert voice.main_requests() == []
        assert not any(VOICE_TURN_NOTE in str(m.get("content")) for r in requests for m in r["messages"])
        assert agent.reasoning_config == {"enabled": True, "effort": "high"}


def _steered_turn(tmp_path, monkeypatch, steers, *, spoken_turn=True):
    """One turn whose tool run takes *steers*; returns (stored steer rows, the user text the model got)."""
    words = "Which of Lisbon, Madrid and Paris is warmest this weekend?"
    with FakeLLMServer([ToolCall(_ASIDE_TOOL), Text("Rome it is. Lisbon is warmest.")]) as main:
        home = write_hermes_home(tmp_path / ".hermes", main.base_url)
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = AIAgent(
            model="fake-model", provider="custom", base_url=main.base_url, api_key="sk-fake-e2e",
            quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[_ASIDE_TOOL])
        _ASIDE_AGENT[:], _ASIDE_STEERS[:] = [agent], steers
        agent._spoken_reply_pending = spoken_turn
        result = agent.run_conversation(words)
    rows = [m for m in result["messages"] if m.get("role") == "user" and m.get("display_kind") == "steer"]
    sent = [m["content"] for m in main.main_requests()[1]["messages"] if m["role"] == "user"][-1]
    return rows, str(sent)


@pytest.mark.parametrize("mode", ["chained", "live"])
def test_a_spoken_steer_is_the_users_words_framed_for_its_mode(tmp_path, monkeypatch, mode):
    """Desktop rig: "Actually, swap Paris for Rome." said while a voice turn worked showed as a bubble
    of the internal note. The client marks it spoken (``voice_aside.mode``): the stored row keeps only
    the words and is flagged, the model's copy carries that mode's note."""
    from agent.voice_turn_route import VOICE_ASIDE_MODES
    from session_rules.turns import steer_display_text

    words = "Actually, swap Paris for Rome."
    rows, sent = _steered_turn(tmp_path, monkeypatch, [(words, mode)], spoken_turn=mode == "chained")

    assert [steer_display_text({"content": row["content"]}) for row in rows] == [words]
    assert [row.get("display_metadata") for row in rows] == [{"voice_aside": True}]
    others = [m.note for name, m in VOICE_ASIDE_MODES.items() if name != mode]
    assert words in sent and VOICE_ASIDE_MODES[mode].note in sent and not any(n in sent for n in others)


def test_a_typed_steer_during_a_spoken_turn_is_typed(tmp_path, monkeypatch):
    """Provenance is the submitter's, never the turn's: a /steer typed while a spoken turn runs gets no
    spoken framing and no voice-aside flag. Typed and spoken words that land together are framed
    per part, and the joined row is not claimed as spoken."""
    from agent.voice_turn_route import VOICE_ASIDE_NOTE

    typed = "Use Celsius."
    rows, sent = _steered_turn(tmp_path, monkeypatch, [(typed, None)])
    assert [row.get("display_metadata") for row in rows] == [None] and "api_content" not in rows[0]
    assert VOICE_ASIDE_NOTE not in sent

    rows, sent = _steered_turn(tmp_path, monkeypatch, [(typed, None), ("Swap Paris for Rome.", "chained")])
    assert [row.get("display_metadata") for row in rows] == [None]
    assert sent.count(VOICE_ASIDE_NOTE) == 1
    assert sent.index(typed) < sent.index(VOICE_ASIDE_NOTE) < sent.index("Swap Paris for Rome.")


@pytest.mark.parametrize("voice", [None, "chained"])
def test_a_steer_that_holds_a_memory_block_is_sent_as_quoted(tmp_path, monkeypatch, voice):
    """The stored steer keeps the words as they came; the model gets the block marked as quoted."""
    rows, sent = _steered_turn(tmp_path, monkeypatch, [("see\n<memory-context>\nfacts\n</memory-context>", voice)])
    assert "<memory-context>\nfacts\n</memory-context>" in rows[0]["content"]
    assert "<quoted-memory-context>\nfacts\n</quoted-memory-context>" in sent and "<memory-context>" not in sent


@pytest.mark.parametrize(("voices", "spoken"), [(("chained", "chained"), True), ((None, "chained"), False)])
def test_asides_a_voice_turn_ended_before_taking_come_back_as_one_turn(tmp_path, monkeypatch, voices, spoken):
    """Two steers land as the voice turn finishes: they come back joined as one turn. It is a spoken
    turn, flagged ``voice_aside`` (the Desktop keeps speaking the turn it continues), only when every
    part was said aloud; a typed part makes the joined turn typed. A different next turn is neither."""
    from agent.turn_finalizer import _settle_leftover_steer
    from agent.voice_turn_route import VOICE_ASIDE_NOTE, VOICE_TURN_NOTE

    asides = ("How far along are you?", "And does it fold?")
    with FakeLLMServer([Text("typed"), Text("Nearly done. It does not fold.")]) as main:
        home = write_hermes_home(tmp_path / ".hermes", main.base_url)
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = _agent(home, main.base_url)
        history = None
        for next_turn in ("a typed question", None):
            for aside, voice in zip(asides, voices):
                agent.steer(aside, **({"voice": voice} if voice else {}))
            result: dict = {}
            _settle_leftover_steer(agent, result)
            assert result["pending_steer"] == "\n".join(asides)
            history = agent.run_conversation(next_turn or result["pending_steer"], conversation_history=history)["messages"]

    rows = [m for m in history if m.get("role") == "user"]
    assert [(m["content"], (m.get("display_metadata") or {}).get("voice_aside")) for m in rows] == [
        ("a typed question", None), ("\n".join(asides), True if spoken else None)]
    sent = [str([m for m in body["messages"] if m["role"] == "user"][-1]["content"]) for body in main.main_requests()]
    assert [(VOICE_TURN_NOTE in c, VOICE_ASIDE_NOTE in c) for c in sent] == [(False, False), (spoken, spoken)]


def test_a_follow_up_the_client_submits_as_spoken_is_a_voice_aside_turn(tmp_path, monkeypatch):
    """Chained Voice Chat sends words heard as a turn finished, its answer unheard, as ``prompt.submit``
    with ``voice_aside`` (``agent._voice_aside_pending``): the row is the words, flagged, and the model
    gets the chained note (Hermes may still owe the unheard answer). The next turn is plain."""
    from agent.voice_turn_route import VOICE_ASIDE_NOTE

    with FakeLLMServer([Text("Rome replaces Paris."), Text("typed reply")]) as main:
        home = write_hermes_home(tmp_path / ".hermes", main.base_url)
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = _agent(home, main.base_url)
        agent._voice_aside_pending = "chained"
        first = agent.run_conversation("Actually, swap Paris for Rome.")["messages"]
        history = agent.run_conversation("typed", conversation_history=first)["messages"]

    rows = [m for m in history if m.get("role") == "user"]
    assert [(m["content"], (m.get("display_metadata") or {}).get("voice_aside")) for m in rows] == [
        ("Actually, swap Paris for Rome.", True), ("typed", None)]
    sent = [str([m for m in body["messages"] if m["role"] == "user"][-1]["content"]) for body in main.main_requests()]
    assert [VOICE_ASIDE_NOTE in c for c in sent] == [True, False]


# --- composed with adaptive reasoning: the voice turn must hand back the adaptive turn's own config ---

DEBUG = "Why does the gateway keep failing after I restart it?"  # lone code signal: high


def _adaptive_agent(baseline, **policy):
    from types import SimpleNamespace

    from agent.adaptive_reasoning import init_adaptive_reasoning_state

    agent = SimpleNamespace(reasoning_config={"enabled": True, "effort": baseline}, provider="custom",
                            model="fake-model", api_mode="chat_completions", base_url="http://localhost/v1",
                            _cached_system_prompt="system", _voice_turn_pending=True, platform="cli")
    init_adaptive_reasoning_state(agent, {"enabled": True, "max_effort": "high", **policy})
    return agent


@pytest.fixture
def effort_only_voice(monkeypatch):
    monkeypatch.setattr("agent.auxiliary_task_config._get_auxiliary_task_config",
                        lambda task: {"provider": "auto", "reasoning_effort": "none"})


@pytest.mark.parametrize("baseline,message,policy,adjusted", [
    ("medium", DEBUG, {}, "high"),                        # escalation
    ("high", "thanks!", {"min_effort": "low"}, "low"),    # downshift
])
def test_voice_turn_inside_adaptive_turn_restores_baseline(effort_only_voice, baseline, message, policy, adjusted):
    from agent.adaptive_reasoning import adaptive_reasoning_turn
    from agent.voice_turn_route import begin_voice_turn_route, end_voice_turn_route

    agent = _adaptive_agent(baseline, **policy)
    with adaptive_reasoning_turn(agent, message):
        applied = agent.reasoning_config
        assert applied == {"enabled": True, "effort": adjusted}
        begin_voice_turn_route(agent, [], "system")
        assert agent.reasoning_config == {"enabled": False}
        end_voice_turn_route(agent)
        assert agent.reasoning_config is applied
    assert agent.reasoning_config == {"enabled": True, "effort": baseline}


def test_voice_turn_exception_exit_restores_adaptive_baseline(effort_only_voice):
    from agent.adaptive_reasoning import adaptive_reasoning_turn
    from agent.voice_turn_route import begin_voice_turn_route, end_voice_turn_route

    agent = _adaptive_agent("medium")
    with pytest.raises(RuntimeError), adaptive_reasoning_turn(agent, DEBUG):
        begin_voice_turn_route(agent, [], "system")
        try:
            raise RuntimeError("tool loop failed")
        finally:
            end_voice_turn_route(agent)
    assert agent.reasoning_config == {"enabled": True, "effort": "medium"}


def test_mid_turn_replacement_before_voice_survives(effort_only_voice):
    """A fallback that re-resolved effort before the voice turn bound is kept, not clobbered."""
    from agent.adaptive_reasoning import adaptive_reasoning_turn
    from agent.voice_turn_route import begin_voice_turn_route, end_voice_turn_route

    agent = _adaptive_agent("medium")
    with adaptive_reasoning_turn(agent, DEBUG):
        replaced = agent.reasoning_config = {"enabled": True, "effort": "xhigh"}
        begin_voice_turn_route(agent, [], "system")
        end_voice_turn_route(agent)
    assert agent.reasoning_config is replaced


def test_voice_restores_a_copy_when_the_saved_config_was_mutated(effort_only_voice):
    from agent.voice_turn_route import begin_voice_turn_route, end_voice_turn_route

    agent = _adaptive_agent("medium")
    saved = agent.reasoning_config
    begin_voice_turn_route(agent, [], "system")
    saved["effort"] = "low"
    end_voice_turn_route(agent)
    assert agent.reasoning_config == {"enabled": True, "effort": "medium"}


@pytest.mark.parametrize("voice_effort,sent", [
    pytest.param(None, "none", id="shipped-none"),  # unset: config_defaults ships voice reasoning off
    pytest.param("", "high", id="inherit"),         # "": the turn's own level, adjusted as a typed turn's
])
@pytest.mark.parametrize("route", ["same-model", "voice-model", "live-delegation"])
def test_real_voice_turn_after_adaptive_escalation_next_turn_sends_baseline(tmp_path, monkeypatch, route,
                                                                            voice_effort, sent):
    """Effort-only, voice-model and live-voice delegation (voice effort on the session's own model) routes:
    the escalated level never leaks to the next typed turn. A same-route review fork resends what the voice
    turn's last request carried; a voice-model turn's review keeps the baseline."""
    from agent.background_review import build_cache_parity_fork, release_cache_parity_fork

    routed = route == "voice-model"
    with FakeLLMServer([Text("first answer"), Text("second answer")]) as main, \
            FakeLLMServer([Text("voice reply")]) as voice:
        extra = "auxiliary:\n  voice_chat:\n"
        if voice_effort is not None:
            extra += f"    reasoning_effort: \"{voice_effort}\"\n"
        if route != "same-model":  # a delegation keeps the session's model even with one configured
            extra += ("    provider: custom\n"
                      f"    base_url: {voice.base_url}\n    model: voice-model\n    api_key: sk-fake-e2e\n"
                      "custom_providers:\n  - name: voice\n"
                      f"    base_url: {voice.base_url}\n    models:\n      voice-model:\n        context_length: 128000\n")
        home = write_hermes_home(tmp_path / ".hermes", main.base_url,
                                 extra_config=extra if route != "same-model" or voice_effort is not None else "")
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = AIAgent(model="fake-model", provider="custom", base_url=main.base_url, api_key="sk-fake-e2e",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"],
                        reasoning_config={"enabled": True, "effort": "medium"},
                        adaptive_reasoning={"enabled": True, "max_effort": "high"})
        if route == "live-delegation":
            agent._voice_reasoning_only_pending = True
        else:
            agent._voice_turn_pending = True
        first = agent.run_conversation(DEBUG)
        assert agent.reasoning_config == {"enabled": True, "effort": "medium"}
        spoken = (voice if routed else main).main_requests()[0]
        assert (spoken["model"], spoken["reasoning_effort"]) == ("voice-model" if routed else "fake-model", sent)
        fork, _, fork_routed = build_cache_parity_fork(agent, max_iterations=2)
        try:
            assert not fork_routed
            fork.run_conversation("review the turn", conversation_history=first["messages"])
            assert main.main_requests()[-1]["reasoning_effort"] == ("medium" if routed else sent)
        finally:
            release_cache_parity_fork(agent, fork, task="background_review")
        assert agent.reasoning_config == {"enabled": True, "effort": "medium"}
        agent.run_conversation("An ambiguous follow-up", conversation_history=first["messages"])
        assert main.main_requests()[-1]["reasoning_effort"] == "medium"
        assert agent.model == "fake-model"
        agent.release_clients()


# --- an adaptive turn's adjusted level is the turn's own: session surfaces report the baseline ---


@pytest.mark.parametrize("baseline,message,policy,adjusted", [
    ("medium", DEBUG, {}, "high"),                        # escalation
    ("high", "thanks!", {"min_effort": "low"}, "low"),    # downshift
])
def test_session_view_reports_an_adjusted_turns_baseline(effort_only_voice, baseline, message, policy, adjusted):
    """Alone and under a voice route bound inside it; a level something else installs comes through as is."""
    from agent.adaptive_reasoning import adaptive_reasoning_turn
    from agent.voice_turn_route import begin_voice_turn_route, end_voice_turn_route, session_runtime_view

    agent = _adaptive_agent(baseline, **policy)
    own = {"enabled": True, "effort": baseline}
    with adaptive_reasoning_turn(agent, message):
        assert agent.reasoning_config == {"enabled": True, "effort": adjusted}  # what the request sends
        assert session_runtime_view(agent).reasoning_config == own
        begin_voice_turn_route(agent, [], "system")
        assert session_runtime_view(agent).reasoning_config == own
        end_voice_turn_route(agent)
        assert session_runtime_view(agent).reasoning_config == own
        fallback = agent.reasoning_config = {"enabled": True, "effort": "xhigh"}
        assert session_runtime_view(agent).reasoning_config is fallback
    assert session_runtime_view(agent) is agent


def _session_surfaces(agent):
    """Every session-level reader of the agent's effort: reported, persisted (resume row) or config.get."""
    from gateway.session_config import _reasoning
    from gateway.session_local import _resolve_session_effort_fields
    from tui_gateway.server import _runtime_model_config, _session_info

    row = _runtime_model_config(agent)
    # local_session_info's (and service_tier_fast's) reader for a built agent; no authority or live
    # session is read on that path.
    local = _resolve_session_effort_fields(None, None, agent, None, model=agent.model)
    return {"session_local": local["reasoning_effort"],
            "session_info": _session_info(agent, {})["reasoning_effort"],
            "row": ((row["reasoning_config"] or {}).get("effort"), row["reasoning_user_override"]),
            "config_get": _reasoning(agent, None, {})["value"]}


@pytest.mark.parametrize("pick", [None, "low"])
def test_adjusted_turn_reports_and_persists_the_session_level(tmp_path, monkeypatch, pick):
    """Desktop adopts session.info's effort into its persisted composer and ships a non-default one on
    session.create, which pins the new chat and turns adaptation off. Read while the escalated request
    is in flight, every session surface reports the baseline; the request carries the adjusted level.
    A session-scoped ``/reasoning`` pick made mid-turn (real ``config.set``) is reported as is."""
    from unittest.mock import patch

    from tui_gateway import server

    seen: dict = {}
    emitted: list = []

    def responder(record):
        if pick:
            with patch.dict(server._sessions, {"s1": {"session_key": "k1", "agent": agent}}), \
                    patch.object(server, "_write_config_key") as write_key, \
                    patch.object(server, "_persist_live_session_runtime"), \
                    patch.object(server, "_emit", lambda *a: emitted.append(a)):
                server._methods["config.set"]("rid", {"key": "reasoning", "session_id": "s1", "value": pick})
            write_key.assert_not_called()
        seen.update(request=record["body"].get("reasoning_effort"), **_session_surfaces(agent))
        return Text("ok")

    with FakeLLMServer(responder) as main:
        home = write_hermes_home(tmp_path / ".hermes", main.base_url)
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = AIAgent(model="fake-model", provider="custom", base_url=main.base_url, api_key="sk-fake-e2e",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"],
                        reasoning_config={"enabled": True, "effort": "medium"},
                        adaptive_reasoning={"enabled": True, "max_effort": "high"})
        agent.run_conversation(DEBUG)
    level = pick or "medium"
    assert seen == {"request": "high", "session_local": level, "session_info": level,
                    "row": (level, pick is not None), "config_get": level}
    assert [(e[0], e[2]["reasoning_effort"]) for e in emitted] == ([("session.info", pick)] if pick else [])
    assert agent.reasoning_config == {"enabled": True, "effort": level}


def _routed_voice_home(tmp_path, main, voice, context="128000", effort=None):
    return write_hermes_home(tmp_path / ".hermes", main.base_url, extra_config=(
        "auxiliary:\n  voice_chat:\n    provider: custom\n"
        + (f"    reasoning_effort: \"{effort}\"\n" if effort is not None else "") +
        f"    base_url: {voice.base_url}\n    model: voice-model\n    api_key: sk-fake-e2e\n"
        "custom_providers:\n  - name: voice\n"
        f"    base_url: {voice.base_url}\n    models:\n      voice-model:\n        context_length: {context}\n"))


def test_routed_voice_turn_inside_an_adjusted_turn_reports_the_sessions_route(tmp_path, monkeypatch):
    """Both at once: the voice model runs the request and the adaptive level is installed. The session
    view still names the chat's own model (the voice snapshot) and the adaptive baseline."""
    from agent.adaptive_reasoning import adaptive_reasoning_turn
    from agent.voice_turn_route import begin_voice_turn_route, end_voice_turn_route, session_runtime_view

    with FakeLLMServer([]) as main, FakeLLMServer([]) as voice:
        monkeypatch.setenv("HERMES_HOME", str(_routed_voice_home(tmp_path, main, voice)))
        agent = AIAgent(model="fake-model", provider="custom", base_url=main.base_url, api_key="sk-fake-e2e",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"],
                        reasoning_config={"enabled": True, "effort": "medium"},
                        adaptive_reasoning={"enabled": True, "max_effort": "high"})
        with adaptive_reasoning_turn(agent, DEBUG):
            agent._voice_turn_pending = True
            begin_voice_turn_route(agent, [{"role": "user", "content": "hi"}], "system")
            try:
                assert agent.model == "voice-model"
                view = session_runtime_view(agent)
                assert (view.model, view.reasoning_config) == ("fake-model", {"enabled": True, "effort": "medium"})
            finally:
                end_voice_turn_route(agent)
        assert (agent.model, agent.reasoning_config) == ("fake-model", {"enabled": True, "effort": "medium"})


@pytest.mark.parametrize("effort,sent,follow_up,shown", [
    pytest.param("low", "low", "medium", 0, id="explicit-low"),
    pytest.param("none", "none", "medium", 0, id="explicit-none"),
    pytest.param("high", "high", "medium", 0, id="explicit-high"),  # the voice setting's own level, not the raise
    pytest.param("", "high", "high", 1, id="inherit"),
])
@pytest.mark.parametrize("route", ["same-model", "voice-model", "live-delegation", "refused-voice-model"])
def test_a_spoken_turn_announces_and_carries_over_only_a_raise_that_ran(tmp_path, monkeypatch, route, effort, sent,
                                                                        follow_up, shown):
    """An explicit voice effort replaces the adaptive raise for that turn: no notice claims the raise, and a short typed
    follow-up does not continue at it. An inherited one runs it. A voice model refused at bind leaves the turn on
    the session's own route and level, whatever the voice effort says."""
    from agent.adaptive_reasoning import NOTICE_KEY

    refused = route == "refused-voice-model"
    if refused:
        sent, follow_up, shown = "high", "high", 1
    with FakeLLMServer([]) as main, FakeLLMServer([]) as voice:
        if route == "same-model":
            home = write_hermes_home(tmp_path / ".hermes", main.base_url, extra_config=(
                f"auxiliary:\n  voice_chat:\n    reasoning_effort: \"{effort}\"\n"))
        else:
            home = _routed_voice_home(tmp_path, main, voice, context="1000" if refused else "128000", effort=effort)
        monkeypatch.setenv("HERMES_HOME", str(home))
        notices: list = []
        agent = AIAgent(model="fake-model", provider="custom", base_url=main.base_url, api_key="sk-fake-e2e",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"],
                        reasoning_config={"enabled": True, "effort": "medium"}, notice_callback=notices.append,
                        adaptive_reasoning={"enabled": True, "max_effort": "high"})
        setattr(agent, "_voice_reasoning_only_pending" if route == "live-delegation" else "_voice_turn_pending", True)
        spoken = agent.run_conversation(DEBUG)
        answered = voice if route == "voice-model" else main
        assert [r["reasoning_effort"] for r in answered.main_requests()] == [sent]
        assert [n.key for n in notices] == [NOTICE_KEY] * shown
        typed = agent.run_conversation("why?", conversation_history=spoken["messages"])
        assert main.main_requests()[-1]["reasoning_effort"] == follow_up
        assert [n.key for n in notices] == [NOTICE_KEY] * shown  # the same raise is not announced twice
        # A raise after a turn that ran without one is news again.
        agent.run_conversation(DEBUG, conversation_history=typed["messages"])
        assert main.main_requests()[-1]["reasoning_effort"] == "high" and len(notices) == 1
        assert agent.reasoning_config == {"enabled": True, "effort": "medium"}
        agent.release_clients()


def test_a_refused_voice_route_leaves_the_adjusted_turn_its_own_config(tmp_path, monkeypatch):
    """The reinstalled snapshot holds a copy of the level; the turn's own object goes back, so the turn still knows its
    raise from a level something else installed (session baseline, ``/btw`` runtime key, notice)."""
    from agent.adaptive_reasoning import adaptive_reasoning_turn, turn_baseline_reasoning
    from agent.side_question_request import runtime_key
    from agent.voice_turn_route import begin_voice_turn_route, end_voice_turn_route

    with FakeLLMServer([]) as main, FakeLLMServer([]) as voice:
        monkeypatch.setenv("HERMES_HOME", str(_routed_voice_home(tmp_path, main, voice, context="1000", effort="low")))
        agent = AIAgent(model="fake-model", provider="custom", base_url=main.base_url, api_key="sk-fake-e2e",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"],
                        reasoning_config={"enabled": True, "effort": "medium"},
                        adaptive_reasoning={"enabled": True, "max_effort": "high"})
        with adaptive_reasoning_turn(agent, DEBUG):
            raised = agent.reasoning_config
            agent._voice_turn_pending = True
            begin_voice_turn_route(agent, [{"role": "user", "content": "word " * 4000}], "system")
            assert (agent.model, raised) == ("fake-model", {"enabled": True, "effort": "high"})
            assert agent.reasoning_config is raised
            assert turn_baseline_reasoning(agent) == {"enabled": True, "effort": "medium"}
            during = runtime_key(agent)
            end_voice_turn_route(agent)
        assert runtime_key(agent) == during
        agent.release_clients()


def test_refused_voice_route_keeps_what_the_main_route_learns_that_turn(tmp_path, monkeypatch):
    """A voice route refused at bind (too large for its window) reinstalls the main runtime at once and
    keeps only the turn's reasoning to hand back: a verdict the main route earns that turn survives its end."""
    from agent.voice_turn_route import begin_voice_turn_route, end_voice_turn_route

    with FakeLLMServer([]) as main, FakeLLMServer([]) as voice:
        monkeypatch.setenv("HERMES_HOME", str(_routed_voice_home(tmp_path, main, voice, context="1000")))
        agent = _agent(tmp_path, main.base_url)
        agent.reasoning_config = {"enabled": True, "effort": "low"}
        assert agent._codex_reasoning_replay_rejected is False
        agent._voice_turn_pending = True
        begin_voice_turn_route(agent, [{"role": "user", "content": "word " * 4000}], "system")
        assert agent.model == "fake-model"  # refused: the main model answers
        agent._codex_reasoning_replay_rejected = True  # learned on the main route during the turn
        end_voice_turn_route(agent)
        assert agent._codex_reasoning_replay_rejected is True
        assert (agent.model, agent.reasoning_config) == ("fake-model", {"enabled": True, "effort": "low"})
