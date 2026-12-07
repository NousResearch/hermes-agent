"""call_engine: plugin engine code runs with a deadline the framework enforces."""

import contextvars
import threading

import pytest

from agent.local_engine import EngineBusy, EngineUnavailable
from agent.local_engine_call import call_engine
from tests._fixtures.local_engine import FakeEngine


@pytest.fixture
def engine():
    return FakeEngine("aaa")


def test_returns_what_the_plugin_returns(engine):
    assert call_engine(engine, "list_models", lambda: ["m"], 5) == ["m"]


@pytest.mark.parametrize("error", [EngineBusy("loading"), EngineUnavailable("stopped"), ValueError("plugin bug")])
def test_plugin_exceptions_reach_the_caller_unchanged(engine, error):
    def boom():
        raise error

    with pytest.raises(type(error)) as ei:
        call_engine(engine, "op", boom, 5)
    assert ei.value is error


def test_a_hung_call_becomes_engine_unavailable(engine):
    release = threading.Event()
    try:
        with pytest.raises(EngineUnavailable, match=r"'aaa' did not answer \(ensure_ready q\)"):
            call_engine(engine, "ensure_ready q", lambda: release.wait(10), 0.05)
    finally:
        release.set()


def test_a_call_still_in_flight_is_joined_not_restarted(engine):
    started, release = [], threading.Event()

    def hang():
        started.append(1)
        release.wait(10)
        return "late"

    try:
        for _ in range(3):
            with pytest.raises(EngineUnavailable):
                call_engine(engine, "list_models", hang, 0.05)
        assert started == [1]  # one worker thread, however many turns waited on it
        with pytest.raises(EngineUnavailable):
            call_engine(engine, "eject q", hang, 0.05)  # another operation is its own call
        assert started == [1, 1]
    finally:
        release.set()
    assert call_engine(engine, "list_models", hang, 5) == "late"  # the joined call's answer


def test_a_finished_call_is_run_again(engine):
    calls = []
    call_engine(engine, "list_models", lambda: calls.append(1), 5)
    call_engine(engine, "list_models", lambda: calls.append(1), 5)
    assert calls == [1, 1]


def test_the_callers_context_reaches_the_plugin(engine):
    scope = contextvars.ContextVar("scope", default="none")
    token = scope.set("profile-a")
    try:
        assert call_engine(engine, "op", scope.get, 5) == "profile-a"
    finally:
        scope.reset(token)
