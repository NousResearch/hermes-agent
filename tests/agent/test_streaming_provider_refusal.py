"""Explicit provider refusals of the streaming CHANNEL become a route verdict.

kanban t_e0499185: ``dp2_router`` answers a streaming request for its TTC aliases
with HTTP 400 ``{"detail":"TTC mode does not support streaming"}``. The ROUTE is
rejecting the channel, not the request: ``chat_completion_helpers._maybe_disable_streaming``
must latch ``_disable_streaming`` (a route verdict), ``turn_recovery`` must retry the
SAME route non-streamed, and nothing may activate the provider-fallback chain — whose
``Fallback activated`` log line trips the heartbeat's false-positive outage ONSET alert.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

# Module-level imports run at COLLECTION time, before the ``home_io_guard`` fixture
# arms (same idiom as test_connect_flavored_401_retry.py): a lazy import inside a
# test body would read the real ~/.hermes/manifest.json under the guard.
import run_agent  # pulls agent.conversation_loop pre-guard (home_io_guard idiom)

import pytest

from agent.chat_completion_helpers import _StreamingCall
from agent.error_classifier import FailoverReason, classify_api_error
from agent.route_verdicts import is_streaming_refusal_error
from agent.turn_api_error import settle_unrecovered_error
from agent.turn_recovery import recover_after_classification
from agent.turn_retry_state import TurnRetryState

REFUSAL_MESSAGES = [
    "TTC mode does not support streaming",
    "Streaming not supported by this endpoint",
    "Streaming is not supported for this provider",
    "this route: streaming unsupported",
    "the endpoint supports no streaming at all",
]


class _FakeApiError(Exception):
    """Stand-in for ``openai.BadRequestError``: status_code + body + message."""

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.body = {"detail": message}
        self.response = None


# ── Matcher ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("message", REFUSAL_MESSAGES)
@pytest.mark.parametrize("status", [400, 422])
def test_refusal_matcher_matches_narrow_wordings(message, status):
    assert is_streaming_refusal_error(_FakeApiError(status, message)) is True


def test_refusal_matcher_rejects_generic_400_wording():
    """A generic '... does not support X' must never swallow this guard."""
    assert is_streaming_refusal_error(_FakeApiError(400, "does not support tools")) is False
    assert is_streaming_refusal_error(_FakeApiError(400, "streaming not required")) is False


def test_refusal_matcher_requires_client_error_status():
    assert is_streaming_refusal_error(_FakeApiError(500, "streaming unsupported")) is False
    assert is_streaming_refusal_error(RuntimeError("streaming unsupported")) is False


# ── ``_maybe_disable_streaming`` guard ──────────────────────────────────────


def _streaming_call(agent):
    return SimpleNamespace(agent=agent, deltas_were_sent={"yes": False}, api_kwargs={},
                           _stream_stale_timeout=900.0, result={"error": None, "response": None})


def _guard_agent(**overrides):
    agent = SimpleNamespace(provider="custom", base_url="https://gw.example/v1",
                            api_mode="chat_completions", model="qwen4-35b-a3b",
                            _disable_streaming=False, _emit_warning=MagicMock())
    for name, value in overrides.items():
        setattr(agent, name, value)
    return agent


@pytest.mark.parametrize("message", REFUSAL_MESSAGES)
def test_explicit_streaming_refusal_latches_route_verdict(message, caplog):
    agent = _guard_agent()
    err = _FakeApiError(400, message)
    with caplog.at_level(logging.INFO, logger="agent.route_verdicts"):
        _StreamingCall._maybe_disable_streaming(_streaming_call(agent), err)
    assert agent._disable_streaming is True
    agent._emit_warning.assert_called_once()
    assert "without streaming" in agent._emit_warning.call_args.args[0]
    assert "Provider rejected streaming outright" in caplog.text


@pytest.mark.parametrize("err", [
    _FakeApiError(400, "does not support tools"),
    RuntimeError("streaming unsupported"),  # no status_code
])
def test_unrelated_stream_error_keeps_streaming(err):
    agent = _guard_agent()
    _StreamingCall._maybe_disable_streaming(_streaming_call(agent), err)
    assert agent._disable_streaming is False
    agent._emit_warning.assert_not_called()


def test_llamacpp_route_keeps_streaming_despite_refusal():
    agent = _guard_agent(provider="llamacpp", base_url="http://127.0.0.1:18434/v1")
    err = _FakeApiError(400, "TTC mode does not support streaming")
    _StreamingCall._maybe_disable_streaming(_streaming_call(agent), err)
    assert agent._disable_streaming is False
    agent._emit_warning.assert_not_called()


# ── Retry decision: same-route non-streamed retry, never a fallback swap ────


class _Agent:
    """Minimal seam: fallback activation is real, everything else no-ops."""

    log_prefix = ""
    verbose = False
    provider = "custom"
    base_url = "https://gw.example/v1"
    model = "qwen4-35b-a3b"
    api_mode = "chat_completions"
    _fallback_chain = [object()]
    _fallback_index = 0
    _credential_pool = None

    def __init__(self):
        self.activated = []
        # The pool seam ``recover_after_classification`` calls before my rung; no-op return
        # so the chain proceeds to the streaming-refusal branch (same override as
        # test_connect_flavored_401_retry.py).
        self._recover_with_credential_pool = lambda **kw: (False, kw["has_retried_429"])

    def _has_pending_fallback(self):
        return True

    def _try_activate_fallback(self, **kwargs):
        self.activated.append(kwargs.get("reason"))
        return True

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def _classified_for(err):
    agent = _Agent()
    return classify_api_error(err, provider=agent.provider, model=agent.model, base_url=agent.base_url)


def test_streaming_refusal_retries_same_route_without_fallback_activation(caplog):
    """The recovery rung re-issues the SAME route non-streamed (``_disable_streaming``
    was already latched by ``_maybe_disable_streaming``) instead of activating the
    provider chain — so no ``Fallback activated`` line ever appears."""
    agent = _Agent()
    err = _FakeApiError(400, "TTC mode does not support streaming")
    classified = _classified_for(err)
    assert classified.reason is FailoverReason.format_error
    with patch("agent.conversation_loop._credential_refresh_profile", lambda a: None):
        recovered, _with_pool = recover_after_classification(
            agent, err, classified, TurnRetryState(), status_code=400, error_context={},
            messages=[], api_messages=[],
        )
    assert recovered is True  # loop retries; settles never run → no fallback
    assert agent.activated == []
    assert "Fallback activated" not in caplog.text


def test_streaming_refusal_rung_is_spent_per_route_visit(caplog):
    """One re-issue per route visit; a second refusal falls through to the chain
    (still one ``Fallback activated`` decision, never a silent mid-turn swap loop)."""
    agent = _Agent()
    err = _FakeApiError(400, "TTC mode does not support streaming")
    classified = _classified_for(err)
    retry = TurnRetryState()
    with patch("agent.conversation_loop._credential_refresh_profile", lambda a: None):
        first, _ = recover_after_classification(
            agent, err, classified, retry, status_code=400, error_context={},
            messages=[], api_messages=[],
        )
        second, _ = recover_after_classification(
            agent, err, classified, retry, status_code=400, error_context={},
            messages=[], api_messages=[],
        )
    assert first is True
    assert second is False  # spent → settle decides (no infinite retry ping-pong)
    assert "Fallback activated" not in caplog.text


def test_streaming_refusal_settles_through_fallback_once_spent(caplog):
    agent = _Agent()
    err = _FakeApiError(400, "TTC mode does not support streaming")
    classified = _classified_for(err)
    terminal = {"final_response": None, "terminal": True}
    with patch("agent.conversation_loop._credential_refresh_profile", lambda a: None), patch(
        "agent.conversation_loop._arm_fallback_restart", lambda agent, msgs, prompt, retry: prompt
    ), patch("agent.turn_api_error.settle_delivered_partial", lambda *a, **k: False), patch(
        "agent.turn_api_error.nonretryable_client_error_result", lambda *a, **k: terminal
    ), patch("agent.fallback_cooldown._mark_entitlement_rejected_model", lambda *a, **k: None):
        verdict = settle_unrecovered_error(
            agent, api_error=err, classified=classified, _retry=TurnRetryState(), status_code=400,
            error_msg=str(err), is_context_length_error=False, is_rate_limited=False,
            _is_zai_coding_overload=False, _provider="custom", _base=agent.base_url, _model=agent.model,
            messages=[], api_messages=[], api_kwargs={}, active_system_prompt="",
            conversation_history=None, approx_tokens=10, retry_count=0, max_retries=3,
            compression_attempts=0, api_call_count=1,
        )
    assert agent.activated == [FailoverReason.format_error]
    assert verdict.action == "break"


# ── Streaming-call path: guard fires, nothing logs a fallback ───────────────


def test_streaming_call_refusal_sets_route_verdict_without_fallback_line(caplog):
    """Production entry ``_interruptible_streaming_api_call``: the refusal propagates
    to the retry loop as a route verdict — WARNING emitted, no ``Fallback activated``."""
    err = _FakeApiError(400, "TTC mode does not support streaming")
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = err

    with patch("run_agent.AIAgent._create_request_openai_client", return_value=mock_client), \
            patch("run_agent.AIAgent._close_request_openai_client"):
        agent = run_agent.AIAgent(
            api_key="test-key",
            base_url="https://gw.example/v1",
            provider="custom",
            model="qwen4-35b-a3b",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
        agent.api_mode = "chat_completions"
        agent._interrupt_requested = False
        with caplog.at_level(logging.INFO, logger="agent.chat_completion_helpers"), \
                pytest.raises(Exception, match="does not support streaming"):
            agent._interruptible_streaming_api_call({})

    assert getattr(agent, "_disable_streaming", False) is True
    assert "Fallback activated" not in caplog.text