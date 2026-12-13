"""The host reaches Hermes and the Codex app-server through one ``AgentRuntime`` boundary.

``steer()``, ``redirect()`` and ``interrupt()`` on an agent hand the same call to whichever runtime runs its turns
(``agent.runtimes.send`` / ``interrupt``), and each runtime reports honestly where the text went: a running Codex
turn takes the user's guidance through ``turn/steer`` and the Hermes loop queues it.
"""

import threading

import pytest

from agent.runtimes import CODEX_APP_SERVER, HERMES, RUNTIMES, Fate, PreparedTurn, runtime_for_api_mode, start_turn
from run_agent import AIAgent


def _bare_agent(api_mode: str) -> AIAgent:
    agent = object.__new__(AIAgent)
    agent._pending_steer = None
    agent._pending_steer_lock = threading.Lock()
    agent._pending_redirect = None
    agent._pending_redirect_lock = threading.Lock()
    agent._model_request_active = threading.Event()
    agent._executing_tools = False
    agent._execution_thread_id = None
    agent._interrupt_thread_signal_pending = False
    agent._interrupt_requested = False
    agent._interrupt_message = None
    agent._active_children = []
    agent._active_children_lock = threading.Lock()
    agent._tool_worker_threads = None
    agent._tool_worker_threads_lock = None
    agent.quiet_mode = True
    agent.api_mode = api_mode
    return agent


class _CodexSession:
    """The app-server session surface the Codex runtime drives: an active turn takes ``turn/steer``."""

    def __init__(self, active: bool = True):
        self.active, self.steered, self.interrupts = active, [], 0

    def request_steer(self, text):
        if self.active:
            self.steered.append(text)
        return self.active

    def request_interrupt(self):
        self.interrupts += 1


@pytest.mark.parametrize("runtime", list(RUNTIMES.values()), ids=list(RUNTIMES))
def test_steer_redirect_and_interrupt_reach_the_turns_runtime_through_one_boundary(runtime, monkeypatch):
    agent = _bare_agent(runtime.api_mode or "chat_completions")
    calls = []
    for each in RUNTIMES.values():
        monkeypatch.setattr(each, "send", lambda a, text, *, rt=each, **kw: calls.append(
            (rt.name, a, text, kw)) or Fate.QUEUED)
        monkeypatch.setattr(each, "interrupt", lambda a, rt=each: calls.append((rt.name, a, "interrupt")))

    assert agent.steer(" look at migrations ", ticket="t1", voice="aside") is True
    assert agent.redirect("stop, use sqlite") is True
    agent.interrupt()

    assert calls == [
        (runtime.name, agent, "look at migrations",
         {"redirect": False, "ticket": "t1", "voice": "aside"}),
        (runtime.name, agent, "stop, use sqlite", {"redirect": True, "ticket": None, "voice": None}),
        (runtime.name, agent, "interrupt"),
    ]


def test_a_missed_send_is_not_reported_as_taken(monkeypatch):
    agent = _bare_agent("chat_completions")
    monkeypatch.setattr(HERMES, "send", lambda *a, **kw: Fate.MISSED)
    assert agent.steer("later") is False and agent.redirect("now") is False
    assert not getattr(agent, "_turn_user_intervened", False)


def test_a_running_codex_turn_takes_steer_and_redirect_natively():
    agent = _bare_agent(CODEX_APP_SERVER.api_mode)
    agent._codex_session = session = _CodexSession()

    assert agent.steer("use sqlite") is True
    assert agent.redirect("no, postgres") is True
    agent.interrupt()

    assert session.steered == ["use sqlite", "no, postgres"] and session.interrupts == 1
    assert agent._pending_steer is None  # nothing was parked in the Hermes loop's buffer, which codex never reads


def test_codex_without_a_running_turn_or_after_a_stop_takes_nothing():
    agent = _bare_agent(CODEX_APP_SERVER.api_mode)
    agent._codex_session = _CodexSession(active=False)
    assert agent.steer("between turns") is False  # the caller keeps it (busy input queues a next turn)

    agent._codex_session = session = _CodexSession()
    agent._interrupt_requested = True
    assert agent.redirect("too late") is False and session.steered == []


def test_hermes_queues_a_steer_and_redirects_only_a_live_model_request():
    agent = _bare_agent("chat_completions")
    assert HERMES.send(agent, "also check docs") is Fate.QUEUED
    assert agent._pending_steer == "also check docs"
    assert HERMES.send(agent, "redirect me", redirect=True) is Fate.MISSED  # no model request in flight
    agent._model_request_active.set()
    assert HERMES.send(agent, "redirect me", redirect=True) is Fate.QUEUED
    assert agent._pending_redirect == "redirect me"


@pytest.mark.parametrize("api_mode", ["chat_completions", "codex_responses", "anthropic_messages", "bedrock_converse", ""])
def test_any_provider_transport_runs_on_hermes(api_mode):
    assert runtime_for_api_mode(api_mode) is HERMES
    assert runtime_for_api_mode("codex_app_server") is CODEX_APP_SERVER


class _Agent:
    api_mode = "chat_completions"


def test_start_turn_runs_the_runtime_of_the_api_mode_and_releases_the_others_once(monkeypatch):
    ran, released = [], []
    for each in RUNTIMES.values():
        monkeypatch.setattr(each, "run_turn", lambda a, turn, rt=each: ran.append(rt.name) or {"final_response": rt.name})
        monkeypatch.setattr(each, "release_binding", lambda a, rt=each: released.append(rt.name))
    agent, turn = _Agent(), PreparedTurn(user_message="hi", original_user_message="hi", messages=[],
                                         effective_task_id="t", turn_id=1)

    assert start_turn(agent, turn)["final_response"] == "hermes"
    assert start_turn(agent, turn)["final_response"] == "hermes"
    agent.api_mode = "codex_app_server"
    assert start_turn(agent, turn)["final_response"] == "codex_app_server"
    agent.api_mode = "codex_responses"
    start_turn(agent, turn)

    assert ran == ["hermes", "hermes", "codex_app_server", "hermes"]
    # Each change of runtime releases the other one's hold on the session, once.
    assert released == ["codex_app_server", "hermes", "codex_app_server"]


@pytest.mark.parametrize("api_mode", ["codex_app_server", "chat_completions"], ids=["on_codex", "route_moved_by_fallback"])
def test_an_abandoned_worker_drain_stops_the_live_codex_turn_whatever_the_route_names(api_mode):
    """A delegation deadline abandons the worker while it may still be in a codex turn, also after a rate-limit
    fallback moved the route to a provider transport: the drain reaches the runtime that holds the live session."""
    agent = _bare_agent(api_mode)
    agent.client, agent._client_lock, agent._active_request_abort = None, threading.RLock(), None
    agent._codex_session = session = _CodexSession()
    agent._drain_transports_after_abandonment(reason="delegate_timeout_test")
    assert session.interrupts == 1


def test_an_abandoned_hermes_worker_drain_needs_no_native_session():
    agent = _bare_agent("chat_completions")
    agent.client, agent._client_lock, agent._active_request_abort = None, threading.RLock(), None
    assert agent._drain_transports_after_abandonment(reason="delegate_timeout_test") == 0
