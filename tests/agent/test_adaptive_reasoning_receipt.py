"""Adaptive reasoning's receipt: the notice and the carry-over follow the level a turn really started with.

Real ``AIAgent`` turns against a loopback provider. Each step pairs the effort the request carried with what
the user was told, and the next short follow-up ("why?") shows what was carried over.
"""
from __future__ import annotations

import re
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.adaptive_reasoning import (
    CACHE_NOTICE_KEY, NOTICE_KEY, adaptive_reasoning_turn, init_adaptive_reasoning_state, settle_adaptive_turn)
from run_agent import AIAgent
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home

DEBUG = "Why does the gateway keep failing after I restart it?"  # lone code signal: high
DEBUG_ERROR = f"{DEBUG} error: connection refused"  # corroborated: xhigh
PLAIN = "An ambiguous follow-up"
RESULT = "[IMPORTANT: Background process proc_1 completed (exit code 0).\nOutput:\nok]"
POLICY = {"enabled": True, "max_effort": "xhigh"}
MEDIUM = {"enabled": True, "effort": "medium"}


class _Chat:
    """One session: ``say`` runs a turn and returns the efforts its requests carried, ``shown`` what was announced."""

    def __init__(self, server, **kwargs):
        self.server, self.history, self.shown, self.shown_at_request = server, None, [], []
        self.agent = AIAgent(**{
            "model": "fake-model", "provider": "custom", "base_url": server.base_url, "api_key": "sk-fake-e2e",
            "quiet_mode": True, "skip_context_files": True, "skip_memory": True, "enabled_toolsets": ["memory"],
            "reasoning_config": dict(MEDIUM), "adaptive_reasoning": POLICY, "notice_callback": self.notice, **kwargs})

    def notice(self, notice):
        self.shown.append(re.search(r"(?:raised|lowered) to \w+", notice.text)[0])

    def answer(self, _record):
        self.shown_at_request.append(list(self.shown))
        return Text("ok")

    def say(self, text):
        start = len(self.server.main_requests())
        result = self.agent.run_conversation(text, conversation_history=self.history)
        self.history = result["messages"]
        return [request.get("reasoning_effort") for request in self.server.main_requests()[start:]]


@pytest.fixture
def chat(tmp_path, monkeypatch):
    opened: list = []
    with FakeLLMServer(lambda record: opened[0].answer(record)) as server:
        def open_chat(extra="", **kwargs):
            home = write_hermes_home(tmp_path / ".hermes", server.base_url, extra_config=extra)
            monkeypatch.setenv("HERMES_HOME", str(home))
            opened.append(_Chat(server, **kwargs))
            return opened[0]

        open_chat.url = server.base_url
        yield open_chat
        opened[0].agent.release_clients()


def test_the_notice_precedes_the_request_and_the_level_carries_to_a_short_follow_up(chat):
    session = chat()
    assert session.say(DEBUG) == ["high"]
    assert session.shown_at_request == [["raised to High"]]
    assert session.say("why?") == ["high"]
    assert session.shown == ["raised to High"]
    assert session.say(PLAIN) == ["medium"]


# --- a turn that runs without adaptive ---

INERT = {
    "policy-off": {"adaptive_reasoning": None},
    "session-pick": {"reasoning_user_override": True},
    "no-baseline": {"reasoning_config": None},
    "thinking-off": {"reasoning_config": {"enabled": False}},
    "unknown-effort": {"reasoning_config": {"enabled": True, "effort": "turbo"}},
    "persistent": {"reasoning_config": {"enabled": True, "effort": "persistent"}},
}


@pytest.mark.parametrize("inert", list(INERT.values()), ids=list(INERT))
@pytest.mark.parametrize("between,follow_up,shown", [
    pytest.param(PLAIN, "medium", 2, id="user-turn"),  # ends the raised task: the next adjustment is a new one
    pytest.param(RESULT, "high", 1, id="background-result"),  # nobody wrote it: transparent
])
def test_an_unadjusted_turn_retires_the_carry_over_only_when_the_user_wrote_it(chat, inert, between, follow_up, shown):
    session = chat()
    assert session.say(DEBUG) == ["high"]
    adaptive = {name: getattr(session.agent, name) for name in inert}
    vars(session.agent).update(inert)
    assert session.say(between) and session.shown == ["raised to High"]
    vars(session.agent).update(adaptive)
    assert session.say("why?") == [follow_up]
    assert session.say(DEBUG) == ["high"]
    assert session.shown == ["raised to High"] * shown


def test_an_agent_without_the_feature_never_has_its_messages_read():
    agent = _stand_in()
    agent.adaptive_reasoning = None
    with patch("agent.adaptive_reasoning._human_text") as read, adaptive_reasoning_turn(agent, DEBUG):
        settle_adaptive_turn(agent)
    read.assert_not_called()


# --- the primary runtime restored inside the turn ---


def _after_a_fallback(agent, primary, fallback):
    """What a fallback turn leaves for the next one: the primary's snapshot, restored at that turn's start."""
    agent._primary_runtime["reasoning_config"] = {"enabled": True, "effort": primary}
    agent.model, agent._fallback_activated = "fallback-model", True
    agent.reasoning_config = {"enabled": True, "effort": fallback}


def test_a_restored_primary_already_at_the_level_is_no_adjustment_to_announce(chat):
    session = chat()
    _after_a_fallback(session.agent, primary="high", fallback="medium")
    assert session.say(DEBUG) == ["high"]  # the primary's own level
    assert session.shown == [] and session.agent.reasoning_config == {"enabled": True, "effort": "high"}


def test_a_turn_rederived_from_the_primary_is_announced_once_and_stays_deduplicated(chat):
    session = chat()
    _after_a_fallback(session.agent, primary="medium", fallback="low")
    assert session.say(DEBUG) == ["high"] and session.shown == ["raised to High"]
    # Admitted on a fallback already at high the turn looks unadjusted; what counts is the restored primary.
    _after_a_fallback(session.agent, primary="medium", fallback="high")
    assert session.say("why?") == ["high"]
    assert session.shown == ["raised to High"] and session.agent.reasoning_config == MEDIUM


# --- a turn that ends before its first request ---


def _vetoed():
    return patch("hermes_cli.lifecycle.invoke_hook",
                 side_effect=lambda name, **_: [{"action": "block", "message": "no"}] if name == "pre_llm_call" else [])


def _too_large():
    from agent.turn_context import PreflightCompressionTimedOut
    return patch("agent.compaction.turn.preflight_flow.run_turn_start_compaction",
                 side_effect=PreflightCompressionTimedOut("too large"))


@pytest.mark.parametrize("ends_early", [_vetoed, _too_large])
def test_a_turn_that_never_sent_a_request_announces_nothing_and_can_be_tried_again(chat, ends_early):
    session = chat()
    with ends_early():
        assert session.say(DEBUG) == []
    assert session.shown == [] and session.agent.reasoning_config == MEDIUM
    assert session.say("try again") == ["high"]  # the level the refused request had earned
    assert session.shown == ["raised to High"]


def test_a_codex_app_server_turn_is_announced_before_it_runs_and_not_again_on_its_fallback(chat, monkeypatch):
    from agent.transports.codex_app_server_session import CodexAppServerSession, TurnResult

    ran = []

    def run_turn(self, user_input, **kwargs):
        ran.append((kwargs["reasoning_effort"], list(session.shown)))
        return TurnResult(final_text="", projected_messages=[], turn_id="t", thread_id="th",
                          error="You've hit your usage limit. Try again later.")

    monkeypatch.setattr(CodexAppServerSession, "run_turn", run_turn)
    monkeypatch.setattr(CodexAppServerSession, "ensure_started", lambda self: "th")
    session = chat(api_mode="codex_app_server", provider="openai", model="gpt-5.4", base_url="https://stub.invalid",
                   fallback_model=[{"provider": "custom", "model": "fake-model", "base_url": chat.url,
                                    "api_key": "sk-fake-e2e"}])
    with patch.object(session.agent, "_spawn_background_review", return_value=None):
        assert len(session.say(DEBUG)) == 1
    assert ran == [("high", ["raised to High"])]
    assert session.shown == ["raised to High"]


# --- the level the route is sent ---


@pytest.mark.parametrize("baseline,shown", [("medium", ["raised to High"]), ("high", [])])
def test_the_notice_names_the_level_the_route_is_sent(chat, baseline, shown):
    """The route declares no xhigh: the request goes out at high, which is no change from a high baseline."""
    session = chat(reasoning_config={"enabled": True, "effort": baseline}, extra=(
        f"custom_providers:\n  - name: relay\n    base_url: {chat.url}\n    models:\n      fake-model:\n"
        "        reasoning_efforts: [low, medium, high]\n"))
    assert session.say(DEBUG_ERROR) == ["high"] and session.shown == shown
    assert session.say("fix it") == ["high"] and session.shown == shown


# --- delivery ---


def _stand_in(**overrides):
    agent = SimpleNamespace(reasoning_config=dict(MEDIUM), provider="anthropic", model="claude", platform="cli",
                            api_mode="anthropic_messages", base_url="https://api.anthropic.com", **overrides)
    init_adaptive_reasoning_state(agent, POLICY)
    return agent


def _adjusted_turns(agent, count):
    for _ in range(count):
        with adaptive_reasoning_turn(agent, DEBUG):
            settle_adaptive_turn(agent)
            assert agent.reasoning_config == {"enabled": True, "effort": "high"}
        assert agent.reasoning_config == MEDIUM


def test_a_notice_its_rail_refused_is_shown_on_a_later_turn(chat):
    session = chat()
    session.agent.notice_callback = lambda _notice: 1 / 0
    assert session.say(DEBUG) == ["high"]
    session.agent.notice_callback = session.notice
    assert session.say("why?") == ["high"] and session.shown == ["raised to High"]
    assert session.say("why?") == ["high"] and session.shown == ["raised to High"]


def test_each_notice_counts_as_shown_only_once_its_own_delivery_succeeded():
    tried = []

    def rail(notice):
        tried.append(notice.key)
        if tried.count(notice.key) == 1:
            raise RuntimeError("driver died")

    _adjusted_turns(_stand_in(notice_callback=rail), 6)
    assert tried == [NOTICE_KEY, NOTICE_KEY, CACHE_NOTICE_KEY, CACHE_NOTICE_KEY]


def test_without_a_rail_nothing_counts_as_shown():
    agent = _stand_in()
    _adjusted_turns(agent, 2)
    shown = []
    agent.notice_callback = lambda notice: shown.append(notice.key)  # bound later, as the messaging gateway does
    _adjusted_turns(agent, 3)
    assert shown == [NOTICE_KEY, CACHE_NOTICE_KEY]


def test_settling_outside_a_turn_does_nothing():
    agent = _stand_in(notice_callback=lambda _notice: pytest.fail("announced outside a turn"))
    settle_adaptive_turn(agent)
    with adaptive_reasoning_turn(agent, DEBUG):
        pass
    settle_adaptive_turn(agent)
    assert agent._adaptive_prev_effort == "high" and agent.reasoning_config == MEDIUM


def test_a_subagent_adjusts_silently_and_claims_no_notice():
    shown = []
    agent = _stand_in(notice_callback=shown.append, _vprint=lambda *a, **k: shown.append(a))
    agent.platform = "subagent"
    _adjusted_turns(agent, 3)
    assert shown == [] and agent._adaptive_last_notified_effort is None and agent._adaptive_cache_warned is False
    assert agent._adaptive_prev_effort == "high"  # a continued child still follows up at its level
