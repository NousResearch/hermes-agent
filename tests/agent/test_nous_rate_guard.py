"""Tests for agent/nous_rate_guard.py — cross-session Nous Portal rate limit guard."""

import json
import os
import time

import pytest

from tests.hermes_cli.anon_portal import make_jwt


@pytest.fixture
def rate_guard_env(tmp_path, monkeypatch):
    """Isolate rate guard state to a temp directory."""
    hermes_home = str(tmp_path / ".hermes")
    os.makedirs(hermes_home, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", hermes_home)
    # Clear any cached module-level imports
    return hermes_home


class TestRecordNousRateLimit:
    """Test recording rate limit state."""

    def test_only_an_anonymous_spent_trial_is_remembered(self, rate_guard_env):
        from agent.nous_rate_guard import active_nous_cooldown, record_nous_rate_limit
        ctx = {"welcome_refusal": {"reason": "free_trial_used"}, "reset_at": time.time() + 604800}
        record_nous_rate_limit(error_context=ctx, anonymous=True)
        record_nous_rate_limit(error_context=ctx, anonymous=False)
        assert active_nous_cooldown(anonymous=True).trial_used is True
        assert active_nous_cooldown().trial_used is False

    def test_records_with_header_reset(self, rate_guard_env):
        from agent.nous_rate_guard import record_nous_rate_limit, _state_path

        headers = {"x-ratelimit-reset-requests-1h": "1800"}
        record_nous_rate_limit(headers=headers)

        path = _state_path()
        assert os.path.exists(path)
        with open(path, encoding="utf-8-sig") as f:
            state = json.load(f)
        assert state["reset_seconds"] == pytest.approx(1800, abs=2)
        assert state["reset_at"] > time.time()




    def test_falls_back_to_error_context_reset_at(self, rate_guard_env):
        from agent.nous_rate_guard import record_nous_rate_limit, _state_path

        future_reset = time.time() + 900
        record_nous_rate_limit(
            headers=None,
            error_context={"reset_at": future_reset},
        )

        with open(_state_path(), encoding="utf-8-sig") as f:
            state = json.load(f)
        assert state["reset_at"] == pytest.approx(future_reset, abs=1)


    def test_the_429_bodys_wait_outranks_the_hourly_window_end(self, rate_guard_env):
        # A welcome-tier fair-share 429 said retry after 410 s; the hourly bucket's reset header (its
        # window end, ~1 h) turned that into an hour-long block on the next turns.
        from agent.nous_rate_guard import record_nous_rate_limit, _state_path

        record_nous_rate_limit(
            headers={"x-ratelimit-remaining-requests-1h": "37", "x-ratelimit-reset-requests-1h": "3594"},
            error_context={"reset_at": time.time() + 410},
            anonymous=True,
        )

        with open(_state_path(anonymous=True), encoding="utf-8-sig") as f:
            state = json.load(f)
        assert state["reset_seconds"] == pytest.approx(410, abs=2)

    def test_custom_default_cooldown(self, rate_guard_env):
        from agent.nous_rate_guard import record_nous_rate_limit, _state_path

        record_nous_rate_limit(headers=None, default_cooldown=120.0)

        with open(_state_path(), encoding="utf-8-sig") as f:
            state = json.load(f)
        assert state["reset_seconds"] == pytest.approx(120, abs=2)



class TestNousRateLimitRemaining:
    """Test checking remaining rate limit time."""


    def test_returns_remaining_seconds_when_active(self, rate_guard_env):
        from agent.nous_rate_guard import record_nous_rate_limit, nous_rate_limit_remaining

        record_nous_rate_limit(headers={"x-ratelimit-reset-requests-1h": "600"})
        remaining = nous_rate_limit_remaining()
        assert remaining is not None
        assert 595 < remaining <= 605  # ~600 seconds, allowing for test execution time

    def test_returns_none_when_expired(self, rate_guard_env):
        from agent.nous_rate_guard import nous_rate_limit_remaining, _state_path

        # Write an already-expired state
        path = _state_path()
        state_dir = os.path.dirname(path)
        os.makedirs(state_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"reset_at": time.time() - 10, "recorded_at": time.time() - 100}, f)

        assert nous_rate_limit_remaining() is None
        # File should be cleaned up
        assert not os.path.exists(_state_path())



class TestClearNousRateLimit:
    """Test clearing rate limit state."""

    def test_clears_existing_file(self, rate_guard_env):
        from agent.nous_rate_guard import (
            record_nous_rate_limit,
            clear_nous_rate_limit,
            nous_rate_limit_remaining,
            _state_path,
        )

        record_nous_rate_limit(headers={"retry-after": "600"})
        assert nous_rate_limit_remaining() is not None

        clear_nous_rate_limit()
        assert nous_rate_limit_remaining() is None
        assert not os.path.exists(_state_path())








class TestParseResetSeconds:
    """Test header parsing for reset times."""

    def test_case_insensitive_headers(self, rate_guard_env):
        from agent.nous_rate_guard import _parse_reset_seconds

        headers = {"X-Ratelimit-Reset-Requests-1h": "1200"}
        assert _parse_reset_seconds(headers) == 1200.0

    def test_ignores_zero_values(self):
        from agent.nous_rate_guard import _parse_reset_seconds

        headers = {"x-ratelimit-reset-requests-1h": "0"}
        assert _parse_reset_seconds(headers) is None



class TestAuxiliaryClientIntegration:
    """Test that the auxiliary client respects the rate guard."""

    def test_try_nous_skips_when_rate_limited(self, rate_guard_env, monkeypatch):
        from agent.nous_rate_guard import record_nous_rate_limit

        # Record a rate limit
        record_nous_rate_limit(headers={"retry-after": "600"})

        # Mock _read_nous_auth to return valid creds (would normally succeed)
        import agent.auxiliary_client as aux
        monkeypatch.setattr(aux, "_read_nous_auth", lambda: {
            "access_token": "test-token",
            "inference_base_url": "https://api.nous.test/v1",
        })

        monkeypatch.setattr(aux, "_resolve_nous_runtime_api", lambda **kw: None)
        result = aux._try_nous()
        assert result == (None, None)



class TestIsGenuineNousRateLimit:
    """Tell a real account-level 429 apart from an upstream-capacity 429.

    Nous Portal multiplexes upstreams (DeepSeek, Kimi, MiMo, Hermes).
    A 429 from an upstream out of capacity should NOT trip the
    cross-session breaker; a real user-quota 429 should.
    """

    def test_exhausted_hourly_bucket_in_429_headers_is_genuine(self):
        from agent.nous_rate_guard import is_genuine_nous_rate_limit

        headers = {
            "x-ratelimit-limit-requests-1h": "800",
            "x-ratelimit-remaining-requests-1h": "0",
            "x-ratelimit-reset-requests-1h": "3100",
            "x-ratelimit-limit-requests": "200",
            "x-ratelimit-remaining-requests": "198",
            "x-ratelimit-reset-requests": "40",
        }
        assert is_genuine_nous_rate_limit(headers=headers) is True

    def test_bare_429_with_no_headers_is_upstream(self):
        from agent.nous_rate_guard import is_genuine_nous_rate_limit

        assert is_genuine_nous_rate_limit(headers=None) is False
        assert is_genuine_nous_rate_limit(headers={}) is False
        assert is_genuine_nous_rate_limit(
            headers={"content-type": "application/json"}
        ) is False



    def test_last_known_state_all_healthy_stays_upstream(self):
        # Prior state was healthy; bare 429 arrives; should be treated
        # as upstream capacity.
        from agent.nous_rate_guard import is_genuine_nous_rate_limit
        from agent.rate_limit_tracker import parse_rate_limit_headers

        prior_headers = {
            "x-ratelimit-limit-requests-1h": "800",
            "x-ratelimit-remaining-requests-1h": "750",
            "x-ratelimit-reset-requests-1h": "2000",
            "x-ratelimit-limit-requests": "200",
            "x-ratelimit-remaining-requests": "180",
            "x-ratelimit-reset-requests": "30",
            "x-ratelimit-limit-tokens": "800000",
            "x-ratelimit-remaining-tokens": "790000",
            "x-ratelimit-reset-tokens": "30",
            "x-ratelimit-limit-tokens-1h": "8000000",
            "x-ratelimit-remaining-tokens-1h": "7900000",
            "x-ratelimit-reset-tokens-1h": "2000",
        }
        last_state = parse_rate_limit_headers(prior_headers, provider="nous")
        assert is_genuine_nous_rate_limit(
            headers=None, last_known_state=last_state
        ) is False



class TestWelcomeRouteCopy:
    @staticmethod
    def _drive_guard(base_url, monkeypatch, trial_used=False):
        from types import SimpleNamespace

        from agent import nous_rate_guard
        from agent.turn_api_call import nous_rate_limit_guard

        monkeypatch.setattr(nous_rate_guard, "active_nous_cooldown", lambda **kw: nous_rate_guard.NousCooldown(time.time() + 600, trial_used=trial_used))
        buffered = []
        statuses = []
        agent = SimpleNamespace(
            provider="nous",
            model="stepfun/step-3.7-flash:free",
            api_key=make_jwt(account_tier="anonymous" if "welcome-api" in base_url else "paid"),
            base_url=base_url,
            log_prefix="",
            _buffer_vprint=buffered.append,
            _buffer_status=statuses.append,
            _try_activate_fallback=lambda: False,
            _flush_status_buffer=lambda: None,
            _persist_session=lambda *_args: None,
        )
        from agent.status_output import StatusOutputMixin
        agent._buffer_diagnostic_status = StatusOutputMixin._buffer_diagnostic_status.__get__(agent)
        verdict = nous_rate_limit_guard(
            agent,
            _retry=None,
            messages=[],
            conversation_history=[],
            retry_count=0,
            compression_attempts=0,
            api_call_count=0,
        )
        return verdict, buffered, statuses

    def test_the_welcome_host_rate_limit_message_names_the_slash_command(self, monkeypatch):
        from hermes_cli import anon_auth

        verdict, buffered, statuses = self._drive_guard(
            "https://welcome-api.nousresearch.com/v1", monkeypatch
        )

        expected = anon_auth.free_tier_rate_limit_chat()
        assert verdict.action == "return"
        assert statuses == [f"⏳ {expected}"]
        assert expected in verdict.result["final_response"]
        # Both ways on are named; no refresh time is promised (the 600 s reset is not in it).
        assert "/login" in expected and "hermes model" in expected
        assert "refresh" not in expected and "10 minutes" not in expected
        assert buffered == [f"⏳ {expected} Trying fallback..."]
        assert verdict.result["free_tier"] == {"kind": "rate_limited", "message": anon_auth.FREE_TIER_RATE_LIMIT_CARD}

    def test_a_spent_trial_keeps_saying_so_with_the_sign_in_card(self, monkeypatch):
        from hermes_cli import anon_auth

        verdict, _, _ = self._drive_guard("https://welcome-api.nousresearch.com/v1", monkeypatch, trial_used=True)
        assert anon_auth.FREE_TRIAL_USED_COPY in verdict.result["final_response"]
        assert verdict.result["free_tier"] == {"kind": "refused", "message": anon_auth.FREE_TRIAL_USED_COPY}



class TestRateGuardStateEncoding:
    """Regression for #18637: the cross-session rate-limit state file was
    opened without ``encoding="utf-8"`` on both the atomic write (os.fdopen)
    and the read. On Windows Chinese locales the platform default decoder
    raises on UTF-8 bytes written by a peer process, silently losing the
    rate-limit guard and re-enabling the retry amplification the module was
    built to prevent.
    """

    def test_read_uses_utf8_under_non_utf8_locale(self, rate_guard_env, monkeypatch):
        import builtins

        from agent.nous_rate_guard import nous_rate_limit_remaining, _state_path

        path = _state_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # State JSON written with a UTF-8 provider label. Python's json
        # module itself escapes non-ASCII by default, but a peer writer
        # (or human) using ensure_ascii=False produces raw UTF-8 bytes,
        # which is what this guards against.
        with open(path, "w", encoding="utf-8") as f:
            f.write(
                f'{{"reset_at": {int(time.time()) + 3600:d}, "provider": "中文", "recorded_at": 0}}'
            )

        real_open = builtins.open

        def guarded_open(file, mode="r", *args, **kwargs):
            try:
                is_target = str(file) == str(path)
            except Exception:
                is_target = False
            # The repo encoding policy makes reads BOM-tolerant, so both
            # UTF-8 family codecs satisfy this regression guard.
            if (
                is_target
                and "b" not in mode
                and kwargs.get("encoding") not in ("utf-8", "utf-8-sig")
            ):
                raise UnicodeDecodeError(
                    "gbk", b"\x94", 0, 1, "illegal multibyte sequence"
                )
            return real_open(file, mode, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", guarded_open)

        remaining = nous_rate_limit_remaining()
        assert remaining is not None and remaining > 0


PLAN_JWT = make_jwt(account_tier="free", client_id="hermes-cli", openai_token_sharing=True)


def _run_turn(tmp_path, monkeypatch, script, *, model="openai/gpt-6", api_key=PLAN_JWT, state=None):
    """One real ``AIAgent`` turn on Nous; returns the result and how many requests were sent."""
    from run_agent import AIAgent
    from tests.fakes.fake_llm_provider import FakeLLMServer, write_hermes_home

    with FakeLLMServer(script) as srv:
        monkeypatch.setenv("HERMES_HOME", str(write_hermes_home(tmp_path / ".hermes", srv.base_url)))
        from agent.nous_rate_guard import record_nous_rate_limit
        if state is None:
            record_nous_rate_limit(headers={"retry-after": "600"})
        agent = AIAgent(model=model, provider="nous", base_url=srv.base_url, api_key=api_key,
                        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"])
        agent._rate_limit_state = state
        monkeypatch.setattr("agent.retry_utils.RETRY_AFTER_CAP_S", 0.0)
        return agent.run_conversation("hello"), len(srv.requests)


@pytest.mark.parametrize("model,api_key,sent", [
    ("openai/gpt-6", PLAN_JWT, 1),
    ("deepseek/deepseek-v4", PLAN_JWT, 0),
    ("openai/gpt-6", make_jwt(account_tier="free", client_id="hermes-cli"), 0),
], ids=["chatgpt-plan", "other-model", "no-plan"])
def test_pause_skips_only_the_chatgpt_plan_and_outlives_its_success(tmp_path, monkeypatch, model, api_key, sent):
    from agent.nous_rate_guard import active_nous_cooldown
    from tests.fakes.fake_llm_provider import Text

    result, requests = _run_turn(tmp_path, monkeypatch, [Text("ok")], model=model, api_key=api_key)
    assert (requests, result["completed"]) == (sent, bool(sent))
    assert active_nous_cooldown() is not None


def test_chatgpt_plan_429_ends_the_turn_and_pauses_nothing(tmp_path, monkeypatch):
    """The last-known bucket belongs to the model used before; trusting it would retry forever."""
    from agent.nous_rate_guard import active_nous_cooldown
    from agent.rate_limit_tracker import parse_rate_limit_headers
    from tests.fakes.fake_llm_provider import Error

    spent = parse_rate_limit_headers({"x-ratelimit-limit-tokens-1h": "6000000", "x-ratelimit-remaining-tokens-1h": "0",
                                      "x-ratelimit-reset-tokens-1h": "900"})
    result, requests = _run_turn(tmp_path, monkeypatch, [Error(429, "plan limit", retry_after=1)] * 12, state=spent)
    assert result["failed"] and requests < 12
    assert active_nous_cooldown() is None


def test_state_path_follows_context_local_home_override(tmp_path, monkeypatch):
    """The state file follows get_hermes_home()'s context-local override, not the process env."""
    from pathlib import Path
    from agent.nous_rate_guard import _state_path
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "env-home"))
    override = tmp_path / "override-home"
    token = set_hermes_home_override(override)
    try:
        assert Path(_state_path()) == override / "rate_limits" / "nous.json"
        assert Path(_state_path(anonymous=True)) == override / "rate_limits" / "nous-anonymous.json"
    finally:
        reset_hermes_home_override(token)


@pytest.mark.parametrize("anonymous", [False, True])
def test_state_path_propagates_import_error_instead_of_hardcoded_home(tmp_path, monkeypatch, anonymous):
    """An unavailable hermes_constants raises ImportError; no ~/.hermes fallback path is built."""
    import sys
    from agent.nous_rate_guard import _state_path

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setitem(sys.modules, "hermes_constants", None)
    with pytest.raises(ImportError):
        _state_path(anonymous=anonymous)


def test_auxiliary_pause_skips_only_the_chatgpt_plan(rate_guard_env, monkeypatch):
    import agent.auxiliary_client as aux
    from agent.nous_rate_guard import record_nous_rate_limit

    monkeypatch.setattr(aux, "_read_nous_auth", dict)
    monkeypatch.setattr(aux, "_resolve_nous_runtime_api", lambda **kw: (PLAN_JWT, "https://inference-api.nousresearch.com/v1"))
    monkeypatch.setattr(aux, "_aux_unhealthy_until", {})
    record_nous_rate_limit(headers={"retry-after": "600"})
    assert aux._try_nous(vision=True) == (None, None)  # no model named yet
    assert aux.resolve_provider_client("nous", "deepseek/deepseek-v4")[0] is None
    assert not aux._is_provider_unhealthy("nous")
    assert aux.resolve_provider_client("nous", "gpt-6")[1] == "openai/gpt-6"
