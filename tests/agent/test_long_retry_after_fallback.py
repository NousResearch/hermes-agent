"""A long rate-limit ``Retry-After`` with a fallback chain configured runs the chain instead of
the wait. Eager fallback stands down while a credential pool "may recover" (other rows exist but
are benched or serve only other models), which left the turn sitting out a 600 s cooldown."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.error_classifier import classify_api_error
from agent.turn_api_error import settle_unrecovered_error
from agent.turn_retry_state import TurnRetryState


class _Err(Exception):
    def __init__(self, retry_after):
        super().__init__("Rate limit exceeded")
        self.status_code = 429
        self.message = "Rate limit exceeded"
        self.response = SimpleNamespace(headers={"retry-after": str(retry_after)})
        self.body = None


class _Agent:
    log_prefix = ""
    verbose = False
    provider = "custom"
    platform = "cli"
    _credential_pool = None
    _current_streamed_assistant_text = ""
    _interrupt_requested = False
    _auto_recovery_cycles = 5
    _fallback_activated = False
    _fallback_index = 0

    def __init__(self, *, chain=False, leg_eligible=False):
        self.activated, self.statuses = [], []
        self._chain, self._leg_eligible = chain, leg_eligible

    def _has_pending_fallback(self):
        return self._chain

    def _try_activate_fallback(self, **kwargs):
        self.activated.append(kwargs.get("reason"))
        return self._leg_eligible

    def _try_recover_primary_transport(self, *a, **k):
        return False

    def _has_content_after_think_block(self, text):
        return bool(text.strip())

    def _emit_diagnostic_status(self, text):
        self.statuses.append(str(text))

    def _summarize_api_error(self, error):
        return str(error)

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def _settle(agent, err, *, hook_declines=False):
    waits = []
    classified = classify_api_error(err, provider=agent.provider)
    if hook_declines:
        classified.error_context["hook_declines_fallback"] = True

    def _backoff(*a, **k):
        waits.append(True)
        return 0.0

    with patch("agent.conversation_loop._credential_refresh_profile", lambda a: None), \
            patch("agent.conversation_loop._arm_fallback_restart", lambda a, m, s, r: s), \
            patch("agent.turn_api_error.free_tier_cooldown_ends_turn", lambda *a: False), \
            patch("agent.turn_api_error.compute_error_backoff", _backoff), \
            patch("agent.turn_api_error.interruptible_backoff_sleep", lambda *a, **k: None):
        verdict = settle_unrecovered_error(
            agent, api_error=err, classified=classified, _retry=TurnRetryState(),
            status_code=429, error_msg=str(err).lower(), is_context_length_error=False,
            is_rate_limited=True, _is_zai_coding_overload=False, _provider=agent.provider,
            _base="http://x", _model="m", messages=[{"role": "user", "content": "hi"}],
            api_messages=[], api_kwargs=None, active_system_prompt=None, conversation_history=None,
            approx_tokens=0, retry_count=1, max_retries=3, compression_attempts=0, api_call_count=1,
        )
    return verdict, waits


def test_long_retry_after_with_eligible_leg_falls_back_without_waiting():
    agent = _Agent(chain=True, leg_eligible=True)
    verdict, waits = _settle(agent, _Err(600))
    assert (verdict.action, waits, len(agent.activated)) == ("break", [], 1)


def test_long_retry_after_with_no_eligible_leg_settles_retryable_rate_limit():
    agent = _Agent(chain=True, leg_eligible=False)
    verdict, waits = _settle(agent, _Err(600))
    assert verdict.action == "return" and waits == [] and len(agent.activated) == 1
    assert verdict.result["failure_reason"] == "rate_limit"
    assert verdict.result["failure_retryable"] is True
    assert any("Rate limited" in s and "resets in" in s for s in agent.statuses)


@pytest.mark.parametrize("chain,retry_after,hook_declines", [
    (False, 600, False),  # no chain: wait it out
    (True, 30, False),    # short wait: wait it out
    (True, 600, True),    # provider hook vetoed fallback
])
def test_waits_when_skipping_would_not_help(chain, retry_after, hook_declines):
    agent = _Agent(chain=chain, leg_eligible=True)
    verdict, waits = _settle(agent, _Err(retry_after), hook_declines=hook_declines)
    assert (verdict.action, waits, agent.activated) == ("fallthrough", [True], [])
