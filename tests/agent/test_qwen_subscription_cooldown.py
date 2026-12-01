"""A 401 during an active CLI-parity refresh cooldown is a wait-and-retry, not a terminal
sign-in failure, and the wait is actually performed. The recorded cooldown bars redemption
(zero refresh POSTs); the recovery path records the wait on the retry state and ``handle_api_error``
sleeps it out interruptibly before retrying — a recovered 401 short-circuits compute_error_backoff,
so the wait must happen on the recovered path itself or the turn hot-spins 401 re-fires.

Token material is authored as variables (never as credential-named dict literals) so the
hermetic test fixtures keep the values intact.
"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.client_lifecycle import ClientLifecycleMixin
from agent.turn_recovery import _refresh_credentials_after_401
from hermes_cli.auth_qwen_subscription import (
    QWEN_SUBSCRIPTION_AUTH_BASE_URL,
    QWEN_SUBSCRIPTION_CLIENT_ID,
)
from providers import get_provider_profile


@pytest.fixture
def sub_env(tmp_path, monkeypatch):
    path = tmp_path / ".qwen" / "subscription_credentials.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("hermes_cli.auth._qwen_subscription_auth_path", lambda: path)
    return path


def _write(path, *, access, refresh, cooldown_ms):
    now_ms = int(time.time() * 1000)
    path.write_text(
        json.dumps(
            {
                "revision": "11111111-2222-3333-4444-555555555555",
                "baseUrl": QWEN_SUBSCRIPTION_AUTH_BASE_URL,
                "clientId": QWEN_SUBSCRIPTION_CLIENT_ID,
                "tokens": {
                    "access_token": access,
                    "refresh_token": refresh,
                    "token_type": "Bearer",
                    "scope": "model:invoke profile:read",
                    "expires_in": 3600,
                    "expiresAt": now_ms + 3600 * 1000,
                },
                "models": ["qwen4-max"],
                "retryAfter": {"refresh": cooldown_ms},
            }
        ),
        encoding="utf-8",
    )


class _Agent:
    log_prefix = ""
    verbose = True
    api_mode = "chat_completions"
    provider = "qwen-subscription"
    base_url = "https://api.qwen.ai/compatible-mode/v1"
    _fallback_chain = []
    _fallback_index = 0
    _credential_pool = None
    _try_refresh_provider_runtime_credentials = (
        ClientLifecycleMixin._try_refresh_provider_runtime_credentials
    )

    def __init__(self, api_key):
        self.api_key = api_key
        self.lines = []

    def _buffer_vprint(self, msg, **kw):
        self.lines.append(str(msg))

    def _has_pending_fallback(self):
        return False

    def _try_activate_fallback(self, **kw):
        return False

    def _replace_primary_openai_client(self, *, reason):
        return False

    def __getattr__(self, name):
        return lambda *a, **k: None


class _Err(Exception):
    status_code = 401
    response = None
    body = None


def _retry_state():
    return SimpleNamespace(
        provider_auth_refresh_attempted=False,
        codex_auth_retry_attempted=False,
        vertex_auth_retry_attempted=False,
        nous_auth_retry_attempted=False,
        anthropic_auth_retry_attempted=False,
        refresh_cooldown_wait_s=0.0,
    )


def test_401_during_refresh_cooldown_records_wait_without_posting(sub_env, monkeypatch):
    profile = get_provider_profile("qwen-subscription")
    assert profile is not None
    access = "rejected-access-token"
    refresh = "synthetic-refresh-token"
    cooldown_s = 45.0
    _write(sub_env, access=access, refresh=refresh,
           cooldown_ms=int((time.time() + cooldown_s) * 1000))
    posts = []
    monkeypatch.setattr("httpx.post", lambda *a, **k: posts.append(1))
    agent = _Agent(access)
    err = _Err("invalid api key")
    retry = _retry_state()
    with patch("agent.conversation_loop._credential_refresh_profile", lambda a: profile):
        recovered = _refresh_credentials_after_401(agent, err, retry, 401)
    assert recovered is True  # wait-and-retry, not a terminal sign-in failure
    assert posts == []  # the cooldown bars redemption: zero refresh POSTs
    assert any("rate-limited" in line or "waiting" in line for line in agent.lines)
    # The cooldown is recorded on the retry state for the recovery path to sleep out.
    # Remaining-cooldown invariant (no wall-clock tolerance flake under load).
    assert 0 < retry.refresh_cooldown_wait_s <= cooldown_s
    assert retry.provider_auth_refresh_attempted is False  # re-armed for the post-wait retry


def test_companion_hook_reports_recorded_cooldown(sub_env):
    profile = get_provider_profile("qwen-subscription")
    assert profile is not None
    _write(sub_env, access="some-access-token", refresh="synthetic-refresh-token",
           cooldown_ms=int((time.time() + 30) * 1000))
    cooldown = profile.credential_refresh_retry_after(reason="unauthorized")
    assert cooldown is not None and cooldown > 0


def test_companion_hook_none_without_cooldown(sub_env):
    profile = get_provider_profile("qwen-subscription")
    assert profile is not None
    _write(sub_env, access="some-access-token", refresh="synthetic-refresh-token",
           cooldown_ms=0)
    assert profile.credential_refresh_retry_after(reason="unauthorized") is None


def _drive_handle_api_error(retry, *, sleeper):
    """Drive the REAL handle_api_error to the recovered-path cooldown wait with the recovery
    seams stubbed: classify -> a non-retryable 401, recover_after_classification -> recovered,
    interruptible_backoff_sleep -> the recording sleeper. Returns the verdict."""
    from agent.turn_api_error import handle_api_error

    agent = MagicMock()
    agent.thinking_callback = None
    agent._interrupt_requested = False
    agent.provider = "qwen-subscription"
    agent.model = "qwen4-max"
    agent.base_url = "https://api.qwen.ai/compatible-mode/v1"
    agent.api_key = "rejected-access-token"
    agent._extract_api_error_context.return_value = {}
    agent._summarize_api_error.return_value = "invalid api key"
    classified = SimpleNamespace(
        reason=SimpleNamespace(value="unauthorized"), status_code=401, retryable=False,
        should_compress=False, should_rotate_credential=False, should_fallback=False,
    )
    err = _Err("invalid api key")
    with (
        patch("agent.turn_api_error.recover_before_classification", return_value=(False, None)),
        patch("tools.interpreter_shutdown.interpreter_shutting_down", return_value=False),
        patch("agent.turn_api_error.classify_api_error", return_value=classified),
        patch("agent.fallback_notice.record_fallback_trigger"),
        patch("agent.turn_api_error.recover_after_classification", return_value=(True, False)),
        patch("agent.turn_api_error.interruptible_backoff_sleep", side_effect=sleeper),
    ):
        return handle_api_error(
            agent, api_error=err, _retry=retry, thinking_spinner=None, messages=[],
            api_messages=[], api_kwargs={}, system_message="", active_system_prompt=None,
            conversation_history=[], approx_tokens=0, retry_count=0, max_retries=5,
            compression_attempts=0, max_compression_attempts=3, api_call_count=1,
            api_request_id="req", api_start_time=time.time(), effective_task_id="task",
            turn_id="turn",
        )


def test_recovered_cooldown_path_performs_interruptible_wait():
    # The discriminating end-to-end pin: the recovered path must actually sleep the cooldown
    # (via interruptible_backoff_sleep) before continuing, not hot-spin an immediate retry.
    retry = _retry_state()
    retry.refresh_cooldown_wait_s = 45.0
    waits = []

    def sleeper(agent, wait_time, _retry, **kw):
        waits.append(wait_time)

    verdict = _drive_handle_api_error(retry, sleeper=sleeper)
    assert waits == [pytest.approx(45.0, abs=0.01)]  # the announced wait is performed
    assert verdict.action == "continue"  # retry after the wait
    assert retry.refresh_cooldown_wait_s == 0.0  # consumed


def test_recovered_path_without_cooldown_does_not_wait():
    # Other providers record no cooldown: the recovered path continues with no extra wait.
    retry = _retry_state()
    retry.refresh_cooldown_wait_s = 0.0
    waits = []

    def sleeper(agent, wait_time, _retry, **kw):
        waits.append(wait_time)

    verdict = _drive_handle_api_error(retry, sleeper=sleeper)
    assert waits == []
    assert verdict.action == "continue"


def test_recovered_cooldown_wait_honors_interrupt():
    # An interrupt during the cooldown wait surfaces the interrupt result, not a silent retry.
    retry = _retry_state()
    retry.refresh_cooldown_wait_s = 45.0
    interrupted = {"final_response": "aborted", "completed": False}

    def sleeper(agent, wait_time, _retry, **kw):
        return interrupted

    verdict = _drive_handle_api_error(retry, sleeper=sleeper)
    assert verdict.action == "return"
    assert verdict.result is interrupted


def test_huge_refresh_cooldown_reads_none_not_overflow(sub_env):
    # A finite-but-huge retryAfter.refresh (10**400) must read as None, not raise OverflowError
    # in the float subtraction — mirrors the device gate's float()+isfinite guard.
    sub_env.write_text(
        json.dumps({
            "revision": "11111111-2222-3333-4444-555555555555",
            "baseUrl": QWEN_SUBSCRIPTION_AUTH_BASE_URL,
            "clientId": QWEN_SUBSCRIPTION_CLIENT_ID,
            "retryAfter": {"refresh": 10**400},
        }),
        encoding="utf-8",
    )
    from hermes_cli.auth_qwen_subscription import qwen_subscription_refresh_cooldown_seconds
    assert qwen_subscription_refresh_cooldown_seconds() is None


def test_huge_recovery_cooldown_wait_is_capped():
    # A finite-but-huge cooldown (corrupt shared file) must not record an unbounded recovery
    # wait; it is capped like the normal retry path (RETRY_AFTER_CAP_S), bounded + interruptible.
    from agent.retry_utils import apply_refresh_cooldown_retry, RETRY_AFTER_CAP_S
    agent = MagicMock()
    retry = _retry_state()
    apply_refresh_cooldown_retry(agent, retry, 1e305, "Qwen Plus")
    assert retry.refresh_cooldown_wait_s == RETRY_AFTER_CAP_S


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_nonfinite_refresh_cooldown_reads_none(sub_env, bad):
    # The isfinite branch (not the OverflowError except clause) must read a non-finite
    # retryAfter.refresh as None. json writes/reads Infinity/NaN; +inf is the discriminating
    # case — without the guard the reader would return +inf instead of None.
    sub_env.write_text(
        json.dumps({
            "revision": "11111111-2222-3333-4444-555555555555",
            "baseUrl": QWEN_SUBSCRIPTION_AUTH_BASE_URL,
            "clientId": QWEN_SUBSCRIPTION_CLIENT_ID,
            "retryAfter": {"refresh": bad},
        }),
        encoding="utf-8",
    )
    from hermes_cli.auth_qwen_subscription import qwen_subscription_refresh_cooldown_seconds
    assert qwen_subscription_refresh_cooldown_seconds() is None


def test_recovered_cooldown_cycle_counts_toward_retries():
    # Each cooldown wait-and-retry cycle advances retry_count so max_retries bounds the cycles;
    # a persistent (corrupt huge) cooldown terminates instead of re-arming the one-shot refresh
    # forever and looping on unincremented retry_count.
    retry = _retry_state()
    retry.refresh_cooldown_wait_s = 45.0
    verdict = _drive_handle_api_error(retry, sleeper=lambda *a, **k: None)
    assert verdict.action == "continue"
    assert verdict.retry_count == 1  # driven from retry_count=0; the cooldown cycle counted
