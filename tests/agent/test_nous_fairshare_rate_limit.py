"""A signed-in Nous 429 for one model at its fair-share limit: no long silent wait, and a way forward."""
import io
import json

import httpx
import pytest

import run_agent
from agent import turn_api_error
from agent.error_surface import build_error_surface_from_result
from agent.managed_worker import accept_result, encode_frame, read_frame, result_frame
from agent.nous_rate_guard import active_nous_cooldown
from gateway.config import Platform
from hermes_cli.auth import _save_active_provider_state
from hermes_state import SessionDB
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tests.agent.test_welcome_error_identity import NAMED
from tests.fixtures.storage_read import transcript_rows
from tests.gateway.test_authority_turn_error_surface import _authority_turn, _complete
from tests.hermes_cli.anon_portal import make_jwt

LIMITED = "stepfun/step-3.7-flash:free"
CORRECTION = "answer from memory instead"
FALLBACK = {"provider": "nous", "model": "c/three", "base_url": NAMED, "api_key": "k"}
GUIDANCE = "Available now with /model: a/one:free, b/two:free.\n\nFor a higher limit: https://portal.example/upgrade"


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
        tool_round = run.tool_first and len(asked) == 1
        if asked[-1] != LIMITED or tool_round or CORRECTION.encode() in request.content:
            delta = {"role": "assistant", "content": "answered"}
            if tool_round:
                delta = {"role": "assistant", "content": None, "tool_calls": [{
                    "index": 0, "id": "call_1", "type": "function",
                    "function": {"name": "todo_list", "arguments": "{}"}}]}
            chunk = {"id": "1", "object": "chat.completion.chunk", "created": 1, "model": asked[-1], "choices": [
                {"index": 0, "finish_reason": "tool_calls" if tool_round else "stop", "delta": delta}]}
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")
        return httpx.Response(429, headers={"Retry-After": str(run.retry_after)}, content=json.dumps({
            **run.reset, "status": 429, "message": "This model is at its fair-share limit.", "reason": run.reason,
            "retry_after": run.body_hint, "alternates": ["a/one:free", "b/two:free"],
            "upgrade_url": "https://portal.example/upgrade"}))

    backoff = turn_api_error.compute_error_backoff

    def no_sleep(*args, **kwargs):
        waits.append(backoff(*args, **kwargs))
        return 0

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", serve)
    monkeypatch.setattr(turn_api_error, "compute_error_backoff", no_sleep)

    def run(platform="desktop", retry_after=835, provider="nous", resets_in_seconds=None,
            reason="rate_limited", tool_first=False, body_hint=None, **kwargs):
        run.reason = reason
        run.tool_first = tool_first
        run.retry_after = retry_after
        run.body_hint = retry_after if body_hint is None else body_hint
        run.reset = {} if resets_in_seconds is None else {"resets_in_seconds": resets_in_seconds}
        agent = AIAgent(provider=provider, model=LIMITED, base_url=NAMED, api_key=key, session_id="s", quiet_mode=True,
                        platform=platform, skip_context_files=True, skip_memory=True,
                        enabled_toolsets=["todo"] if tool_first else [],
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


@pytest.mark.parametrize("tool_first", [False, True])
def test_every_card_of_the_failed_turn_carries_the_guidance(turn, tmp_path, tool_first):
    """Desktop draws the card from ``error_surface``, never from ``final_response``: live from the gateway's own
    turn, live from a managed worker's frame, and after a reload from the stored failed-turn row. A turn that ran
    a tool loses its reset time and its retry, not the way forward."""
    db = SessionDB(tmp_path / "state.db")
    try:
        result, _asked, _waits = turn(tool_first=tool_first, session_db=db)
    finally:
        db.close()
    with open_persistence(profile_scope(home=tmp_path)) as store:
        reloaded = transcript_rows(store, "s")[-1]["display_metadata"]["error_surface"]
    wire = read_frame(io.BytesIO(encode_frame({"type": "result", "result": result_frame(result)})))
    accepted, usage = accept_result(wire["result"])
    cards = {
        "gateway": _complete(*_authority_turn(Platform.LOCAL, result))["error_surface"],
        "worker": _complete("", {"result": {**accepted, "local_viewer": True}, "usage": usage})["error_surface"],
        "reloaded": reloaded,
    }
    for path, card in cards.items():
        assert (card["code"], card.get("message")) == ("rate_limit", GUIDANCE), path
        assert ("resets_at" in card, card["retryable"]) == (not tool_first, not tool_first), path


@pytest.mark.parametrize("platform,retry_after", [("cron", 835), ("desktop", 20)])
def test_an_unattended_run_or_a_short_limit_waits(turn, platform, retry_after):
    _result, asked, waits = turn(platform, retry_after)
    assert len(asked) == 3 and waits == [min(retry_after, 600)] * 2


def test_other_signed_in_refusals_do_not_get_fair_share_handling(turn):
    result, asked, waits = turn(reason="model_not_free", retry_after=158)
    assert asked == [LIMITED] * 3
    assert waits == [158, 158]
    assert "Available now with /model" not in result["final_response"]
    assert "message" not in build_error_surface_from_result(result, provider="nous", model=LIMITED)


def test_an_opted_in_wait_is_kept(turn, tmp_path):
    (tmp_path / "config.yaml").write_text("fallback:\n  min_switch_reset_seconds: 900\n", encoding="utf-8")
    assert len(turn()[2]) == 2


def test_explicit_reset_keeps_the_configured_wait_despite_a_long_retry_after(turn, tmp_path):
    (tmp_path / "config.yaml").write_text("fallback:\n  min_switch_reset_seconds: 600\n", encoding="utf-8")
    _, asked, waits = turn(retry_after=835, resets_in_seconds=120, fallback_model=[FALLBACK])
    assert asked == [LIMITED] * 3
    assert len(waits) == 2


def test_a_configured_fallback_still_answers(turn):
    result, asked, waits = turn(fallback_model=[FALLBACK])
    assert (result["final_response"], asked, waits) == ("answered", [LIMITED, "c/three"], [])


@pytest.mark.parametrize("fallbacks", [[], [FALLBACK]], ids=["alone", "fallback"])
@pytest.mark.parametrize("correction", [None, CORRECTION], ids=["stop", "redirect"])
def test_an_interrupt_landing_on_the_cutoff_wins_over_it(turn, monkeypatch, correction, fallbacks):
    """The cutoff skips the wait that would have noticed the person's Stop or correction. A fallback is still
    pending there when credential rotation held back the earlier switch."""
    decide, decided, agents = turn_api_error.long_cooldown_ends_turn, [], []
    monkeypatch.setattr(run_agent, "_pool_may_recover_from_rate_limit", lambda *_args, **_kwargs: bool(fallbacks))

    def interrupted_after_deciding(agent, *args, **kwargs):
        agents.append(agent)
        decided.append((decide(agent, *args, **kwargs), agent._has_pending_fallback()))
        if correction is None:
            agent.interrupt()
        else:
            agent._model_request_active.set()  # a correction is only accepted against a live request
            assert agent.redirect(correction)
            agent._model_request_active.clear()
        return decided[-1][0]

    monkeypatch.setattr(turn_api_error, "long_cooldown_ends_turn", interrupted_after_deciding)
    result, asked, waits = turn(fallback_model=fallbacks)
    assert (decided, waits) == ([(True, bool(fallbacks))], [])
    assert not result.get("failed")
    assert not agents[0]._fallback_activated  # the route stays where the person left it
    if correction is None:
        assert (result["interrupted"], asked) == (True, [LIMITED])
    else:
        assert (result["final_response"], asked) == ("answered", [LIMITED, LIMITED])


@pytest.mark.parametrize("body_hint", [float("inf"), 10**400], ids=["infinite", "huge"])
@pytest.mark.parametrize("retry_after,attempts", [(835, 1), (20, 3)], ids=["cutoff", "exhausted"])
def test_a_malformed_body_hint_does_not_replace_the_rate_limit_result(turn, retry_after, attempts, body_hint):
    result, asked, waits = turn(retry_after=retry_after, body_hint=body_hint)
    assert (asked, waits) == ([LIMITED] * attempts, [retry_after] * (attempts - 1))
    assert (result["failure_reason"], result["failure_guidance"]) == ("rate_limit", GUIDANCE)
