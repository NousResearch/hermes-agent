"""A welcome refusal stops work on already-resolved routes across sessions."""

import time
from collections import Counter
from types import SimpleNamespace

import httpx
import pytest

from agent import auxiliary_client as aux, nous_rate_guard
from agent.auxiliary_unavailable import AuxiliaryClientUnavailable
from agent.background_review import _ReviewForkState, _run_review_fork
from agent.nous_rate_guard import active_nous_cooldown
from agent.title_generator import generate_title
from approval.smart import _smart_approve
from hermes_cli import anon_auth
from hermes_cli.goals.manager import judge_goal
from run_agent import AIAgent
from tests.agent.test_welcome_error_identity import NAMED, WELCOME
from tests.hermes_cli.anon_portal import make_jwt


@pytest.fixture
def host(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    monkeypatch.setattr(aux, "_read_nous_auth", dict)
    monkeypatch.setattr(aux, "_resolve_nous_runtime_api", lambda **kw: (key, WELCOME))
    monkeypatch.setattr(aux, "_get_auxiliary_task_config", lambda task: {"provider": "nous", "model": "nous/welcome"})
    key = make_jwt()
    hits = Counter()
    refusal = {"status": 429, "message": "refused", "reason": "free_trial_used", "retry_after": 600}

    def serve(self, request):
        assert request.url.path == "/v1/chat/completions"
        hits[request.url.host] += 1
        if refusal and request.url.host == "welcome-api.nousresearch.com":
            headers = {} if "retry_after" in refusal else {"Retry-After": "83", "x-ratelimit-reset-requests-1h": "3400"}
            return httpx.Response(429, json=refusal, headers=headers)
        return httpx.Response(200, json={"model": "test", "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "APPROVE"}, "finish_reason": "stop"}]})

    async def serve_async(self, request):
        return serve(self, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", serve)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", serve_async)
    return key, hits, refusal


def _agent(key, index):
    return AIAgent(provider="nous", model="nous/welcome", base_url=WELCOME, api_key=key,
                   session_id=f"welcome-{index}", quiet_mode=True, skip_context_files=True,
                   skip_memory=True, enabled_toolsets=[], save_trajectories=False)


def test_29_sessions_stop_at_the_first_refusal(host):
    key, hits, refusal = host
    # Warm the real client cache before any session knows about the cap.
    capped = refusal.copy()
    refusal.clear()
    assert _smart_approve("echo hello", "test") == "approve"
    assert hits["welcome-api.nousresearch.com"] == 1
    hits.clear()
    refusal.update(capped)
    for index in range(29):
        agent = _agent(key, index)
        result = agent.run_conversation("Check this project")
        assert result["final_response"].count(anon_auth.FREE_TRIAL_USED_COPY) == 1
        assert result["free_tier"]["kind"] == "refused"
        with aux.scoped_runtime_main(vars(agent)):
            failures = []
            assert generate_title("Check this project", failure_callback=lambda *a: failures.append(a)) is None
            assert not failures
            assert _smart_approve("echo hello", "test") == "escalate"
            assert judge_goal("Check this project", "Done")[0] == "continue"
            turns = [{"role": "user", "content": "Check this project"}]
            assert agent.context_compressor._generate_summary(turns) is None
            assert agent.context_compressor._last_summary_auth_failure
            if index == 0:
                _run_review_fork(agent, turns, "Review memory and skills", {}, None, _ReviewForkState(), review_memory=True)
        agent.release_clients()
        assert hits == {"welcome-api.nousresearch.com": 1}, agent.session_id


@pytest.mark.parametrize("reason,wait", [("free_trial_used", 0), ("rate_limited", 120)])
def test_auxiliary_can_be_first_to_exhaust_the_allowance(host, reason, wait, monkeypatch):
    _, hits, refusal = host
    refusal.update(reason=reason, retry_after=wait)
    now = time.time()
    assert _smart_approve("echo hello", "test") == "escalate"
    cooldown = active_nous_cooldown(anonymous=True)
    assert cooldown is not None
    assert now + (wait or 300) <= cooldown.reset_at <= time.time() + (wait or 300)
    assert cooldown.trial_used == (reason == "free_trial_used")
    assert _smart_approve("echo hello", "test") == "escalate"
    assert hits.total() == 1
    monkeypatch.setattr(nous_rate_guard, "time", SimpleNamespace(time=lambda: cooldown.reset_at + 1))
    refusal.clear()
    assert _smart_approve("echo hello", "test") == "approve"
    assert hits.total() == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["free_trial_used", "rate_limited"])
async def test_header_only_wait_stops_cached_stream_and_async_clients(host, reason):
    _, hits, refusal = host
    refusal["reason"] = reason
    del refusal["retry_after"]
    messages = [{"role": "user", "content": "Review this project"}]
    aux._get_cached_client("nous", "nous/welcome", async_mode=True)
    now = time.time()
    with pytest.raises(AuxiliaryClientUnavailable):
        aux.call_llm("moa_aggregator", messages=messages, stream=True)
    cooldown = active_nous_cooldown(anonymous=True)
    assert cooldown is not None and now + 83 <= cooldown.reset_at <= time.time() + 83
    with pytest.raises(AuxiliaryClientUnavailable):
        await aux.async_call_llm("compression", messages=messages)
    with pytest.raises(AuxiliaryClientUnavailable):
        aux.call_llm("moa_aggregator", messages=messages, stream=True)
    assert hits.total() == 1


@pytest.mark.parametrize("pinned_first", [False, True])
def test_cold_auto_and_pinned_routes_skip_only_welcome(host, monkeypatch, pinned_first):
    key, hits, _ = host
    monkeypatch.setattr(aux, "_get_auxiliary_task_config", lambda task: {})
    runtime = {"provider": "nous", "model": "nous/welcome", "base_url": WELCOME, "api_key": key}
    messages = [{"role": "user", "content": "Review this project"}]
    pinned = {"base_url": WELCOME, "api_key": key, "model": "nous/welcome"}
    with pytest.raises(AuxiliaryClientUnavailable):
        aux.call_llm("approval", messages=messages, **(pinned if pinned_first else {"main_runtime": runtime}))
    assert active_nous_cooldown(anonymous=True)
    with pytest.raises(AuxiliaryClientUnavailable):
        aux.call_llm("goal_judge", main_runtime=runtime, messages=messages)
    with pytest.raises(AuxiliaryClientUnavailable):
        aux.call_llm("compression", messages=messages, **pinned)
    aux.call_llm("compression", base_url="https://local.test/v1", api_key="test", model="test", messages=messages)
    assert hits == {"welcome-api.nousresearch.com": 1, "local.test": 1}


def test_auto_vision_skips_exhausted_welcome(host, monkeypatch):
    _, hits, _ = host
    nous_rate_guard.record_nous_rate_limit(anonymous=True)
    monkeypatch.setattr(aux, "_get_auxiliary_task_config", lambda task: {})
    monkeypatch.setattr(aux, "_main_model_supports_vision", lambda *args: False)
    monkeypatch.setitem(aux._STRICT_VISION_BACKENDS, "openrouter", lambda model: (None, None))
    client = aux.OpenAI(base_url="https://vision.test/v1", api_key="test")
    monkeypatch.setitem(aux._STRICT_VISION_BACKENDS, "deepinfra", lambda model: (client, "vision"))
    aux.call_llm("vision", messages=[{"role": "user", "content": "Describe"}],
                 main_runtime={"provider": "custom", "model": "text"})
    assert hits == {"vision.test": 1}


@pytest.mark.parametrize("tier,capped", [("free", True), ("paid", True), ("free", False)])
def test_sign_in_replaces_the_cached_guest_route_immediately(host, monkeypatch, tier, capped):
    _, hits, refusal = host
    if not capped:
        refusal.clear()
    assert _smart_approve("echo hello", "test") == ("escalate" if capped else "approve")
    assert bool(active_nous_cooldown(anonymous=True)) == capped
    account = make_jwt(account_tier=tier, client_id="hermes-cli")
    monkeypatch.setattr(aux, "_resolve_nous_runtime_api", lambda **kw: (account, NAMED))
    monkeypatch.setattr("hermes_cli.models.get_nous_recommended_aux_model", lambda **kw: "test")
    anon_auth.settle_after_upgrade({"access_token": account, "inference_base_url": NAMED})
    assert active_nous_cooldown(anonymous=True) is None
    assert _smart_approve("echo hello", "test") == "approve"
    assert hits == {"welcome-api.nousresearch.com": 1, "inference-api.nousresearch.com": 1}


@pytest.mark.parametrize("model,provider,url", [
    ("different-model", "nous", WELCOME), ("nous/welcome", "openrouter", "https://openrouter.ai/api/v1"),
])
def test_switch_clears_only_the_guest_cooldown(host, model, provider, url):
    key, _, _ = host
    agent = _agent(key, 1)
    assert _smart_approve("echo hello", "test") == "escalate"
    nous_rate_guard.record_nous_rate_limit(anonymous=False)
    agent.switch_model("nous/welcome", "nous", api_key=key, base_url=WELCOME)
    assert active_nous_cooldown(anonymous=True)
    agent.switch_model(model, provider, api_key=key if provider == "nous" else "sk-test", base_url=url)
    assert active_nous_cooldown(anonymous=True) is None
    assert active_nous_cooldown() is not None
