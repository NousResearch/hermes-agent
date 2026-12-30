"""A signed-in Nous 429 for one model at its fair-share limit: no long silent wait, and a way forward."""
import json

import httpx
import pytest

from agent import turn_api_error
from agent.nous_rate_guard import active_nous_cooldown
from hermes_cli.auth import _save_active_provider_state
from run_agent import AIAgent
from tests.agent.test_welcome_error_identity import NAMED
from tests.hermes_cli.anon_portal import make_jwt

LIMITED = "stepfun/step-3.7-flash:free"


@pytest.fixture
def turn(tmp_path, monkeypatch):
    """Run one turn against a gateway refusing LIMITED: ``(result, models asked, waits)``."""
    for name in ("HERMES_SESSION_SOURCE", "HERMES_SINGLE_QUERY_SESSION", "HERMES_SESSION_SOURCE_EXPLICIT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    key = make_jwt(account_tier="free", client_id="hermes-cli")
    _save_active_provider_state("nous", {"auth_method": "oauth", "access_token": key})
    asked, waits = [], []

    def serve(_transport, request):
        if not request.url.path.endswith("/chat/completions"):  # the model-metadata probe
            return httpx.Response(404)
        asked.append(json.loads(request.content)["model"])
        if asked[-1] != LIMITED:
            chunk = {"id": "1", "object": "chat.completion.chunk", "created": 1, "model": asked[-1], "choices": [
                {"index": 0, "finish_reason": "stop", "delta": {"role": "assistant", "content": "answered"}}]}
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")
        return httpx.Response(429, headers={"Retry-After": str(run.retry_after)}, json={
            **run.reset, "status": 429, "message": "This model is at its fair-share limit.", "reason": run.reason,
            "retry_after": run.retry_after, "alternates": ["a/one:free", "b/two:free"],
            "upgrade_url": "https://portal.example/upgrade"})

    backoff = turn_api_error.compute_error_backoff

    def no_sleep(*args, **kwargs):
        waits.append(backoff(*args, **kwargs))
        return 0

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", serve)
    monkeypatch.setattr(turn_api_error, "compute_error_backoff", no_sleep)

    def run(platform="desktop", retry_after=835, provider="nous", resets_in_seconds=None,
            reason="rate_limited", **kwargs):
        run.reason = reason
        run.retry_after = retry_after
        run.reset = {} if resets_in_seconds is None else {"resets_in_seconds": resets_in_seconds}
        agent = AIAgent(provider=provider, model=LIMITED, base_url=NAMED, api_key=key, session_id="s", quiet_mode=True,
                        platform=platform, skip_context_files=True, skip_memory=True, enabled_toolsets=[],
                        save_trajectories=False, **kwargs)
        return agent.run_conversation("hi"), asked, waits

    return run


@pytest.mark.parametrize("provider", ["nous", "nous-portal"])
def test_a_person_is_told_what_to_use_instead_of_waiting(turn, provider):
    result, asked, waits = turn(provider=provider)
    assert (asked, waits) == ([LIMITED], [])
    assert "a/one:free, b/two:free" in result["final_response"]
    assert "https://portal.example/upgrade" in result["final_response"]
    assert result["failure_resets_at"] and result["failure_retryable"]
    assert active_nous_cooldown() is None  # other models and sessions carry on


@pytest.mark.parametrize("platform,retry_after", [("cron", 835), ("desktop", 20)])
def test_an_unattended_run_or_a_short_limit_waits(turn, platform, retry_after):
    _result, asked, waits = turn(platform, retry_after)
    assert len(asked) == 3 and waits == [min(retry_after, 600)] * 2


def test_other_signed_in_refusals_do_not_get_fair_share_handling(turn):
    result, asked, waits = turn(reason="model_not_free", retry_after=158)
    assert asked == [LIMITED] * 3
    assert waits == [158, 158]
    assert "Available now with /model" not in result["final_response"]


def test_an_opted_in_wait_is_kept(turn, tmp_path):
    (tmp_path / "config.yaml").write_text("fallback:\n  min_switch_reset_seconds: 900\n", encoding="utf-8")
    assert len(turn()[2]) == 2


def test_explicit_reset_keeps_the_configured_wait_despite_a_long_retry_after(turn, tmp_path):
    (tmp_path / "config.yaml").write_text("fallback:\n  min_switch_reset_seconds: 600\n", encoding="utf-8")
    fallback = {"provider": "nous", "model": "c/three", "base_url": NAMED, "api_key": "k"}
    _, asked, waits = turn(retry_after=835, resets_in_seconds=120, fallback_model=[fallback])
    assert asked == [LIMITED] * 3
    assert len(waits) == 2


def test_a_configured_fallback_still_answers(turn):
    result, asked, waits = turn(fallback_model=[{"provider": "nous", "model": "c/three", "base_url": NAMED, "api_key": "k"}])
    assert (result["final_response"], asked, waits) == ("answered", [LIMITED, "c/three"], [])
