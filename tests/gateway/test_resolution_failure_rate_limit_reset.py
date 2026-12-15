"""A rate-limited model resolution failure carries when it resets.

A 429 that benches the whole credential pool fails the next turn at model resolution. The
failure now carries the pool's earliest reset (read once), so the bot loop guard can hold the
chat until then. Other resolution failures, including CLI login refusals, are unchanged.
"""

import time

import pytest

from gateway.run_turn_runner import _resolution_failure_fields, _resolution_failure_reply
from gateway.session import Platform
from hermes_cli.auth_constants import CLI_LOGIN_REFUSAL_CODES, MODEL_RATE_LIMITED_CODE, AuthError


def _cooling_auth_error(**fields) -> AuthError:
    return AuthError("Provider 'anthropic' is set in config.yaml but all 2 credentials are cooling down after "
                     "a rate limit / quota error (429).", provider="anthropic", code=MODEL_RATE_LIMITED_CODE,
                     retryable=True, **fields)


# --- resolution failures before the turn ----------------------------------------


def test_rate_limited_resolution_carries_its_reset():
    resets_at = time.time() + 600
    text, reason, retryable, reset = _resolution_failure_fields(_cooling_auth_error(resets_at=resets_at),
                                                                Platform.LOCAL)
    assert text
    assert (reason, retryable) == ("rate_limit", True)
    assert reset == pytest.approx(resets_at)
    # The three-field interface other callers use is unchanged.
    assert _resolution_failure_reply(_cooling_auth_error(), Platform.LOCAL)[1:] == ("rate_limit", True)


def test_retry_after_counts_from_now_and_an_aged_reset_is_dropped():
    _, _, _, reset = _resolution_failure_fields(_cooling_auth_error(retry_after=900), Platform.LOCAL)
    assert reset == pytest.approx(time.time() + 900, abs=5)
    _, _, _, reset = _resolution_failure_fields(_cooling_auth_error(resets_at=time.time() - 30), Platform.LOCAL)
    assert reset is None


@pytest.mark.parametrize("code", sorted(CLI_LOGIN_REFUSAL_CODES))
@pytest.mark.parametrize("platform", [Platform.LOCAL, Platform.TELEGRAM])
def test_cli_login_refusal_keeps_its_own_sentence(code, platform):
    refusal = AuthError("The provider CLI is not installed where the gateway runs.", provider="codex", code=code)
    wrapped = RuntimeError("the channel resolver failed")
    wrapped.__cause__ = refusal
    text, reason, retryable, reset = _resolution_failure_fields(wrapped, platform)
    assert text == f"⚠️ {refusal}"
    assert (reason, retryable, reset) == ("auth_permanent", False, None)


def test_real_auth_failure_stays_permanent_without_a_reset():
    real = AuthError("Invalid API key", provider="anthropic", code="invalid_api_key", relogin_required=True)
    assert _resolution_failure_fields(real, Platform.LOCAL)[1:] == ("auth_permanent", False, None)


# --- the pool names its earliest reset from one read ---------------------------------


def _row(label, reset, *, error_code=429, status="exhausted"):
    return {"id": label, "label": label, "auth_type": "oauth", "priority": 0, "source": "manual",
            "access_token": "fixture", "last_status": status, "last_error_code": error_code,
            "last_error_reset_at": reset}


def test_benched_pool_reports_its_earliest_reset(monkeypatch):
    from agent.auxiliary_unavailable import pool_cooldown
    from hermes_cli import auth

    now = int(time.time())
    reads = []

    def read_pool(provider):
        reads.append(provider)
        return [_row("later", now + 3700), _row("first", now + 1800), _row("dead", now + 20, status="dead")]

    monkeypatch.setattr(auth, "read_credential_pool", read_pool)
    cooldown = pool_cooldown("anthropic", rate_limited_only=True)
    assert reads == ["anthropic"]
    assert cooldown is not None
    assert cooldown.resets_at == now + 1800


def test_benched_pool_without_a_known_reset_keeps_existing_diagnostic(monkeypatch):
    from agent.auxiliary_unavailable import pool_cooldown_message
    from hermes_cli import auth

    monkeypatch.setattr(auth, "read_credential_pool", lambda _: [_row("unknown", None)])
    assert pool_cooldown_message("anthropic") is None
    assert pool_cooldown_message("anthropic", rate_limited_only=True) is None


@pytest.mark.parametrize(("status", "error_code", "reset_offset"),
                         [("exhausted", 429, -60), ("ok", 429, 600), ("exhausted", 402, 600)])
def test_pool_with_a_usable_or_other_bench_is_not_a_cooldown(monkeypatch, status, error_code, reset_offset):
    from agent.auxiliary_unavailable import pool_cooldown
    from hermes_cli import auth

    now = time.time()
    monkeypatch.setattr(auth, "read_credential_pool", lambda _: [
        _row("cooling", now + 1800), _row("other", now + reset_offset, error_code=error_code, status=status)])
    assert pool_cooldown("anthropic", rate_limited_only=True) is None


def test_turn_on_a_benched_pool_reports_the_earliest_reset(tmp_path, monkeypatch):
    """End to end through the turn runner: the failed turn carries ``failure_resets_at`` from one pool read."""
    from types import SimpleNamespace

    from agent import anthropic_credentials
    from gateway import run
    from gateway.run_turn_runner import TurnRunner
    from gateway.session import SessionSource
    from gateway.turn_context import TurnContext
    from hermes_cli import auth
    from hermes_cli.runtime_provider import _anthropic_token_or_raise

    now = int(time.time())
    reads = []

    def read_pool(provider):
        reads.append(provider)
        return [_row("later", now + 3700), _row("first", now + 1800)]

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(auth, "read_credential_pool", read_pool)
    monkeypatch.setattr(anthropic_credentials, "resolve_anthropic_token", lambda **_: None)
    monkeypatch.setattr(run, "_current_max_iterations", lambda: 2)

    def resolve(**_):
        try:
            _anthropic_token_or_raise()
        except AuthError as exc:
            raise RuntimeError(str(exc)) from exc
        pytest.fail("the benched pool must fail resolution before any API call")

    runner = SimpleNamespace(_resolve_session_agent_runtime=resolve, _adapter_for_source=lambda _: None,
                             _get_system_prompt_for_channel=lambda *_, **__: "")
    ctx = TurnContext(source=SessionSource(platform=Platform.LOCAL, chat_id="local-test"))
    result = TurnRunner(runner, ctx)._run_sync_scoped()
    assert reads == ["anthropic"]
    assert (result["failed"], result["api_calls"]) == (True, 0)
    assert (result["failure_reason"], result["failure_retryable"]) == ("rate_limit", True)
    assert result["failure_resets_at"] == now + 1800
