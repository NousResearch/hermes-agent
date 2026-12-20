"""The live network wait records read-only evidence through the bound admission sink, for its own
agent only, and drops it before every exit: the resumed call, Stop, a redirect and giving up."""
import logging
from types import SimpleNamespace

import pytest

from agent import turn_recovery_autorecover as autorecover
from agent.turn_retry_state import TurnRetryState
from agent.turn_wait_evidence import WaitBinding, admission_wait
from persistence import AuthorityRefusal, FenceStale, StaleFenceKind


class _Agent:
    log_prefix = ""
    platform = "telegram"
    session_id = "s1"
    base_url = "http://192.0.2.1:9/v1"
    _delegate_depth = 0
    _current_streamed_assistant_text = ""
    _interrupt_requested = False

    def __init__(self):
        self.statuses = []

    def _has_content_after_think_block(self, text):
        return bool(text.strip())

    def _emit_diagnostic_status(self, text):
        self.statuses.append(text)

    def _emit_diagnostic_wait(self, text):
        pass

    def _client_log_context(self):
        return ""

    def _touch_activity(self, label):
        pass


class _Sink:
    def __init__(self, owner="s1", fail=None):
        self.events, self.owner, self.fail = [], owner, fail

    def binding(self):
        def record(first, deadline):
            if self.fail is not None:
                raise self.fail
            self.events.append(("record", deadline - first))
        return WaitBinding(owns=lambda agent: agent.session_id == self.owner and not agent._delegate_depth,
                           record=record, clear=lambda: self.events.append(("clear",)))


def _connect_failure():
    import httpx
    import openai
    err = openai.APIConnectionError(request=httpx.Request("POST", "http://192.0.2.1:9/v1/chat/completions"))
    err.__cause__ = httpx.ConnectError("refused")
    return err


def _run(monkeypatch, agent, sink, *, polls, sleep=None, retry=None):
    """``polls`` are the probe verdicts in order; the sleep sees the sink's events mid-wait."""
    verdicts, seen = list(polls), []
    monkeypatch.setattr(autorecover, "offline_wait_seconds", lambda: 3600.0)
    monkeypatch.setattr(autorecover, "first_hop", lambda a: ("192.0.2.1", 9))
    monkeypatch.setattr(autorecover, "hop_reachable", lambda a, hop, **kwargs: verdicts.pop(0))

    def fake_sleep(agent, slice_s, _retry, **kw):
        seen.append(list(sink.events))
        return sleep(agent, _retry) if sleep else None
    monkeypatch.setattr("agent.turn_interrupt_exit.interruptible_backoff_sleep", fake_sleep)
    classified = SimpleNamespace(reason=next(iter(autorecover.TRANSIENT_REASONS)), status_code=None)
    token = admission_wait.set(sink.binding())
    try:
        verdict = autorecover.wait_for_network(agent, _connect_failure(), classified, retry or TurnRetryState(),
                                               messages=[], conversation_history=[], api_call_count=1)
    finally:
        admission_wait.reset(token)
    return verdict, seen


def test_the_wait_is_recorded_while_waiting_and_dropped_before_the_same_call_resumes(monkeypatch):
    sink = _Sink()
    verdict, seen = _run(monkeypatch, _Agent(), sink, polls=[False, False, True])
    assert verdict == {"action": "continue"}
    assert seen[0] == [("record", 3600.0)]  # the remaining budget, not a fresh window
    assert sink.events == [("record", 3600.0), ("clear",)]


def test_cleanup_uses_the_original_claim_even_if_the_session_changes(monkeypatch):
    sink = _Sink()

    def rotate(agent, retry):
        agent.session_id = "another-session"

    verdict, _ = _run(monkeypatch, _Agent(), sink, polls=[False, True], sleep=rotate)
    assert verdict == {"action": "continue"}
    assert sink.events == [("record", 3600.0), ("clear",)]


def test_a_second_wait_in_the_same_call_records_only_the_remaining_budget(monkeypatch):
    sink = _Sink()
    _run(monkeypatch, _Agent(), sink, polls=[False, True], retry=TurnRetryState(offline_waited_s=600.0))
    assert sink.events[0] == ("record", 3000.0)


@pytest.mark.parametrize("ending", ["stop", "redirect", "budget"])
def test_stop_redirect_and_giving_up_drop_the_record(monkeypatch, ending):
    sink = _Sink()
    if ending == "stop":
        verdict, _ = _run(monkeypatch, _Agent(), sink, polls=[False], sleep=lambda a, r: {"interrupted": True})
        assert verdict["action"] == "return"
    elif ending == "redirect":
        def redirect(agent, retry):
            retry.restart_with_redirected_messages = True
        verdict, _ = _run(monkeypatch, _Agent(), sink, polls=[False], sleep=redirect)
        assert verdict == {"action": "break"}
    else:
        clock = [0.0]
        monkeypatch.setattr(autorecover, "time", SimpleNamespace(monotonic=lambda: clock[0]))

        def elapse(agent, retry):
            clock[0] += 10.0
        verdict, _ = _run(monkeypatch, _Agent(), sink, polls=[False, False], sleep=elapse,
                          retry=TurnRetryState(offline_waited_s=3600.0 - 5.0))
        assert verdict is None
    assert sink.events[-1] == ("clear",) and sink.events.count(("record", sink.events[0][1])) == 1


def test_recording_the_wait_is_charged_to_its_budget(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(autorecover, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    sink = _Sink()
    binding = sink.binding()

    def slow_record(first, deadline):  # a contended store spends the last of the budget
        clock[0] += 10.0
        binding.record(first, deadline)
    slow = WaitBinding(owns=binding.owns, record=slow_record, clear=binding.clear)
    monkeypatch.setattr(sink, "binding", lambda: slow)
    verdict, slept = _run(monkeypatch, _Agent(), sink, polls=[False, False],
                          retry=TurnRetryState(offline_waited_s=3600.0 - 5.0))
    assert verdict is None and slept == []
    assert sink.events == [("record", 5.0), ("clear",)]


def test_a_subagent_or_another_session_inheriting_the_context_records_nothing(monkeypatch):
    child = _Agent()
    child._delegate_depth = 1
    sink = _Sink()
    assert _run(monkeypatch, child, sink, polls=[False, True])[0] == {"action": "continue"}
    other = _Agent()
    other.session_id = "unrelated"
    assert _run(monkeypatch, other, sink, polls=[False, True])[0] == {"action": "continue"}
    assert sink.events == []


def test_stop_before_the_wait_starts_records_nothing(monkeypatch):
    sink = _Sink()
    agent = _Agent()
    _run(monkeypatch, agent, sink, polls=[None, True])
    assert sink.events == []


@pytest.mark.parametrize(("failure", "level"), [
    (RuntimeError("store down"), logging.WARNING),
    (AuthorityRefusal("storage_unavailable"), logging.WARNING),
    (FenceStale(StaleFenceKind.STALE_GENERATION, "admission", "adm1"), logging.DEBUG),
])
def test_a_failing_store_never_changes_the_wait_and_only_a_fence_refusal_is_quiet(monkeypatch, caplog, failure, level):
    caplog.set_level(logging.DEBUG, logger="agent.turn_wait_evidence")
    sink = _Sink(fail=failure)
    verdict, _ = _run(monkeypatch, _Agent(), sink, polls=[False, True])
    assert verdict == {"action": "continue"} and sink.events == []
    assert [rec.levelno for rec in caplog.records if rec.name == "agent.turn_wait_evidence"] == [level]


def test_no_binding_keeps_the_live_wait_unchanged(monkeypatch):
    monkeypatch.setattr(autorecover, "offline_wait_seconds", lambda: 3600.0)
    monkeypatch.setattr(autorecover, "first_hop", lambda a: ("192.0.2.1", 9))
    verdicts = [False, True]
    monkeypatch.setattr(autorecover, "hop_reachable", lambda a, hop, **kwargs: verdicts.pop(0))
    monkeypatch.setattr("agent.turn_interrupt_exit.interruptible_backoff_sleep", lambda *a, **k: None)
    classified = SimpleNamespace(reason=next(iter(autorecover.TRANSIENT_REASONS)), status_code=None)
    assert admission_wait.get() is None
    assert autorecover.wait_for_network(_Agent(), _connect_failure(), classified, TurnRetryState(), messages=[],
                                        conversation_history=[], api_call_count=1) == {"action": "continue"}
