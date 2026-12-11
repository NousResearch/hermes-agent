"""The Nous free tier's lifetime allowance (api ``DOCS/anon-tier/trial.md``): the gateway's
``free_trial_used`` refusal ends the trial with sign-in copy and no Retry, the cooldown it leaves
keeps saying so on later turns, and the ``x-nous-free-messages-*`` countdown shows one sticky
notice that counts down in place."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from hermes_cli import anon_auth
from tests.hermes_cli.anon_portal import make_jwt

WELCOME = "https://welcome-api.nousresearch.com/v1"


# ── Refusal ───────────────────────────────────────────────────────────────────────────────────────

class TestTrialUsedRefusal:
    def test_the_gateway_body_parses(self):
        body = {"status": 429, "message": "m", "reason": "free_trial_used", "retry_after": 604800,
                "alternates": [], "upgrade_url": "https://portal.example/upgrade"}
        assert anon_auth.parse_welcome_refusal(body) == {
            "reason": "free_trial_used", "retry_after": 604800, "alternates": [],
            "upgrade_url": "https://portal.example/upgrade"}

    def test_copy_says_the_allowance_is_spent_and_names_both_ways_on(self):
        refusal = {"reason": "free_trial_used", "retry_after": 604800}
        chat = anon_auth.welcome_refusal_copy(refusal, in_chat=True)
        assert chat.startswith(anon_auth.FREE_TRIAL_USED_COPY)
        assert chat.endswith(anon_auth._SIGNIN_CHAT) and "hermes" in chat and "model`" in chat
        # No promise of a wait: nothing refills.
        assert "try again" not in chat.lower() and "days" not in chat
        assert anon_auth.welcome_refusal_copy(refusal, door=False) == anon_auth.FREE_TRIAL_USED_COPY

    def test_the_classifier_files_it_as_a_long_rate_limit_not_a_model_gate(self):
        from agent.error_classifier import FailoverReason, classify_api_error

        class _APIError(Exception):
            def __init__(self, body):
                super().__init__(f"Error code: 429 - {body}")
                self.status_code, self.body = 429, body
                self.response = SimpleNamespace(status_code=429, headers={"retry-after": "604800"})

        body = {"status": 429, "message": "m", "reason": "free_trial_used", "retry_after": 604800}
        result = classify_api_error(_APIError(body), provider="nous", api_key=make_jwt(), model="nous/welcome")
        assert result.reason == FailoverReason.rate_limit
        assert result.should_rotate_credential is False
        assert result.error_context["welcome_refusal"]["reason"] == "free_trial_used"
        assert result.error_context["reset_at"] > time.time() + 600000

    def test_the_surface_is_the_sign_in_card_without_retry(self):
        from agent.error_surface import _FREE_TIER_RETRYABLE_KINDS
        from agent.turn_recovery import _welcome_surface_kind
        classified = SimpleNamespace(error_context={"welcome_refusal": {"reason": "free_trial_used"}})
        kind = _welcome_surface_kind(classified)
        assert kind == "refused"
        assert kind not in _FREE_TIER_RETRYABLE_KINDS

    def test_a_spent_trial_is_a_long_wait_whatever_the_wait(self):
        from agent.nous_rate_guard import WELCOME_LONG_WAIT_SECONDS, is_long_welcome_rate_limit
        ctx = {"welcome_refusal": {"reason": "free_trial_used", "retry_after": WELCOME_LONG_WAIT_SECONDS}}
        assert is_long_welcome_rate_limit(ctx) is True
        assert is_long_welcome_rate_limit({"welcome_refusal": {"reason": "at_capacity", "retry_after": 600}}) is False


# ── The cooldown it leaves ────────────────────────────────────────────────────────────────────────

@pytest.fixture
def rate_guard_env(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


class TestTrialCooldown:
    def test_an_anonymous_cooldown_remembers_the_reason(self, rate_guard_env):
        from agent.nous_rate_guard import active_nous_cooldown, record_nous_rate_limit
        ctx = {"welcome_refusal": {"reason": "free_trial_used"}, "reset_at": time.time() + 604800}
        record_nous_rate_limit(error_context=ctx, anonymous=True)
        cooldown = active_nous_cooldown(anonymous=True)
        assert cooldown is not None and cooldown.welcome_reason == "free_trial_used"
        assert cooldown.reset_at > time.time() + 600000

    def test_a_named_cooldown_never_carries_a_welcome_reason(self, rate_guard_env):
        from agent.nous_rate_guard import active_nous_cooldown, record_nous_rate_limit
        ctx = {"welcome_refusal": {"reason": "free_trial_used"}, "reset_at": time.time() + 600}
        record_nous_rate_limit(error_context=ctx, anonymous=False)
        cooldown = active_nous_cooldown()
        assert cooldown is not None and cooldown.welcome_reason is None

    @staticmethod
    def _drive_guard(monkeypatch, welcome_reason):
        from agent import nous_rate_guard
        from agent.status_output import StatusOutputMixin
        from agent.turn_api_call import nous_rate_limit_guard

        monkeypatch.setattr(nous_rate_guard, "active_nous_cooldown", lambda **kw: nous_rate_guard.NousCooldown(
            time.time() + 604800, welcome_reason=welcome_reason))
        statuses = []
        agent = SimpleNamespace(
            provider="nous", api_key=make_jwt(account_tier="anonymous"), base_url=WELCOME, log_prefix="",
            _buffer_vprint=lambda *_: None, _buffer_status=statuses.append,
            _try_activate_fallback=lambda: False, _flush_status_buffer=lambda: None,
            _persist_session=lambda *_args: None,
        )
        agent._buffer_diagnostic_status = StatusOutputMixin._buffer_diagnostic_status.__get__(agent)
        return nous_rate_limit_guard(
            agent, _retry=None, api_messages=[], messages=[], conversation_history=[],
            active_system_prompt="system", retry_count=0, compression_attempts=0, api_call_count=0)

    def test_later_turns_keep_saying_the_trial_is_used(self, monkeypatch):
        verdict = self._drive_guard(monkeypatch, "free_trial_used")
        assert verdict.action == "return" and verdict.result is not None
        assert anon_auth.FREE_TRIAL_USED_COPY in verdict.result["final_response"]
        assert verdict.result["free_tier"] == {"kind": "refused", "message": anon_auth.FREE_TRIAL_USED_COPY}

    def test_an_ordinary_free_tier_cooldown_is_unchanged(self, monkeypatch):
        verdict = self._drive_guard(monkeypatch, None)
        assert verdict.result is not None
        assert verdict.result["free_tier"] == {"kind": "rate_limited",
                                               "message": anon_auth.FREE_TIER_RATE_LIMIT_CARD}


# ── Countdown ─────────────────────────────────────────────────────────────────────────────────────

def _headers(remaining, limit=60):
    return {"X-Nous-Free-Messages-Remaining": str(remaining), "x-nous-free-messages-limit": str(limit)}


class _NoticeAgent:
    def __init__(self):
        self.events = []

    def _emit_notice(self, notice):
        self.events.append(("show", notice.key, notice.text, notice.level))

    def _emit_notice_clear(self, key, *, scope=None):
        self.events.append(("clear", key))


class TestCountdownHeaders:
    def test_parse(self):
        assert anon_auth.free_messages_remaining(_headers(47)) == (47, 60)
        assert anon_auth.free_messages_remaining(_headers(99)) == (60, 60)   # clamped to the limit
        for bad in (None, {}, {"x-nous-free-messages-remaining": "3"}, _headers("x"), _headers(-1),
                    _headers(3, limit=0)):
            assert anon_auth.free_messages_remaining(bad) is None

    def test_notice_text_band(self):
        assert anon_auth.free_messages_notice_text(11) is None
        assert str(anon_auth.free_messages_notice_text(10)).startswith("10 free messages left")
        assert str(anon_auth.free_messages_notice_text(1)).startswith("1 free message left")
        assert str(anon_auth.free_messages_notice_text(0)).startswith("That was your last free message")
        for n in range(11):
            text = str(anon_auth.free_messages_notice_text(n)).lower()
            assert "/login" in text and not any(w in text for w in ("guest", "anonymous", "claim"))

    def test_silent_above_the_band_then_one_notice_counts_down_in_place(self):
        agent = _NoticeAgent()
        assert anon_auth.note_free_messages(agent, _headers(40)) == 40
        assert agent.events == []
        anon_auth.note_free_messages(agent, _headers(10))
        anon_auth.note_free_messages(agent, _headers(10))   # a tool follow-up: same count, no churn
        anon_auth.note_free_messages(agent, _headers(3))
        key = anon_auth.FREE_MESSAGES_NOTICE_KEY
        assert [e[0] for e in agent.events] == ["show", "clear", "show"]
        assert agent.events[0][1] == key and agent.events[0][3] == "info"
        assert agent.events[2][2].startswith("3 free messages left") and agent.events[2][3] == "warn"

    def test_signing_in_clears_it(self):
        agent = _NoticeAgent()
        anon_auth.note_free_messages(agent, _headers(2))
        anon_auth.note_free_messages(agent, {"x-other": "1"})   # a named account's reply
        assert agent.events[-1] == ("clear", anon_auth.FREE_MESSAGES_NOTICE_KEY)
        anon_auth.note_free_messages(agent, None)
        assert len(agent.events) == 2

    def test_mixin_reads_only_the_nous_route(self):
        from agent.rate_limit_credits import RateLimitCreditsMixin

        class _Agent(RateLimitCreditsMixin, _NoticeAgent):
            def __init__(self, provider, base_url):
                _NoticeAgent.__init__(self)
                self.provider, self.base_url = provider, base_url

        nous = _Agent("nous", WELCOME)
        nous._capture_free_messages(SimpleNamespace(headers=_headers(5)))
        assert nous.events and nous.events[0][0] == "show"
        other = _Agent("openrouter", "https://openrouter.ai/api/v1")
        other._capture_free_messages(SimpleNamespace(headers=_headers(5)))
        assert other.events == []
        nous._capture_free_messages(None)   # fail-open
