"""The turn-end hook names why a turn failed when the provider kept failing.

``on_session_end`` carries ``failure_class`` (a closed ``FailoverReason`` value),
``failure_retryable``, ``failure_resets_at`` (epoch, when known) and ``failure_attempts`` for a
turn that ended on a provider failure, and none of them for a turn that recovered or was
interrupted. Provider response text never reaches the payload. Real ``AIAgent`` against a
loopback provider; the hook dispatcher is wrapped only to record what observers received.
"""

import json
import threading
from unittest.mock import patch

import pytest

from hermes_cli import lifecycle
from tests.fakes.fake_llm_provider import Error, Text

_FAILURE_KEYS = {"failure_class", "failure_retryable", "failure_resets_at", "failure_attempts"}
_PROVIDER_TEXT = "slow down: provider-body-marker-7f3a"


def _run(tmp_path, monkeypatch, script, *, max_retries, backoff=0.0, interrupt_after=None, recovery_cycles=0):
    from run_agent import AIAgent
    from tests.fakes.fake_llm_provider import FakeLLMServer, write_hermes_home

    events = []
    real_invoke = lifecycle.invoke_hook

    def recording_invoke(name, **kwargs):
        events.append((name, kwargs))
        return real_invoke(name, **kwargs)

    with FakeLLMServer(script) as srv:
        home = write_hermes_home(tmp_path / ".hermes", srv.base_url)
        config = home / "config.yaml"
        config.write_text(config.read_text().replace("api_max_retries: 1", (
            f"api_max_retries: {max_retries}\n  auto_recovery_cycles: {recovery_cycles}")))
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = AIAgent(model="fake-model", provider="custom", base_url=srv.base_url, api_key="fake-key",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"])
        if interrupt_after is not None:
            def _interrupt():
                srv.wait_for_requests(interrupt_after)
                agent.interrupt("stop")
            threading.Thread(target=_interrupt, daemon=True).start()
        with (
            patch("hermes_cli.lifecycle.invoke_hook", side_effect=recording_invoke),
            patch("agent.retry_utils.jittered_backoff", return_value=backoff),
            patch("agent.retry_utils.adaptive_rate_limit_backoff", return_value=(backoff, None)),
            patch("agent.retry_utils.RETRY_AFTER_CAP_S", backoff),  # Retry-After is read, not waited out
            patch("agent.turn_recovery_autorecover.ladder_wait_seconds", return_value=backoff),
        ):
            result = agent.run_conversation("hello")
    ends = [kwargs for name, kwargs in events if name == "on_session_end"]
    return result, ends


def test_recovered_rate_limit_reports_no_terminal_failure(tmp_path, monkeypatch):
    from tests.fakes.fake_llm_provider import Error, Text

    result, ends = _run(tmp_path, monkeypatch, [Error(429, _PROVIDER_TEXT), Error(429, _PROVIDER_TEXT), Text("ok")],
                        max_retries=3)
    assert result["final_response"] == "ok"
    assert len(ends) == 1 and ends[0]["completed"] and not ends[0]["failed"]
    assert not _FAILURE_KEYS & {k for k, v in ends[0].items() if v is not None}


def test_exhausted_rate_limit_is_one_classified_event_without_provider_text(tmp_path, monkeypatch):
    from tests.fakes.fake_llm_provider import Error

    result, ends = _run(tmp_path, monkeypatch, [Error(429, _PROVIDER_TEXT, retry_after=90)] * 4, max_retries=2)
    assert result["failed"]
    assert len(ends) == 1, ends
    end = ends[0]
    assert end["failed"] and not end["completed"] and not end["interrupted"]
    assert end["failure_class"] == "rate_limit"
    assert end["failure_retryable"] is True
    assert end["failure_attempts"] == 2
    assert isinstance(end["failure_resets_at"], (int, float)) and end["failure_resets_at"] > 0
    assert _PROVIDER_TEXT not in json.dumps(end, default=str)


@pytest.mark.parametrize("script, cycles, attempts, failure_class", [
    # Two retries, one auto-recovery cycle (which resets the retry budget), two more retries.
    ([Error(503, _PROVIDER_TEXT)] * 8, 1, 4, "overloaded"),
    # The reasoning repair retries once without the disable, then the route refuses again.
    ([Error(400, "Reasoning is mandatory for this endpoint and cannot be disabled.")] * 4, 0, 2,
     "reasoning_mandatory"),
    # A 429, then an HTTP 200 safety refusal on the same route: both requests count.
    ([Error(429, _PROVIDER_TEXT), Text("refused", finish_reason="content_filter")], 0, 2,
     "content_policy_blocked"),
])
def test_failure_attempts_counts_every_failed_request_on_the_route(
        tmp_path, monkeypatch, script, cycles, attempts, failure_class):
    result, ends = _run(tmp_path, monkeypatch, script, max_retries=2, recovery_cycles=cycles)
    assert result["failed"] and len(ends) == 1, ends
    assert (ends[0]["failure_class"], ends[0]["failure_attempts"]) == (failure_class, attempts)


def test_interrupt_during_retry_delay_reports_interruption_not_failure(tmp_path, monkeypatch):
    from tests.fakes.fake_llm_provider import Error

    result, ends = _run(tmp_path, monkeypatch, [Error(429, _PROVIDER_TEXT)] * 4, max_retries=3,
                        backoff=30.0, interrupt_after=1)
    assert result.get("interrupted")
    assert len(ends) == 1, ends
    assert ends[0]["interrupted"] and not ends[0]["completed"]
    assert ends[0].get("failure_class") is None
