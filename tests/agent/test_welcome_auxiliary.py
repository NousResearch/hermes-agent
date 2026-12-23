"""Once the free tier refuses for its allowance, side calls stop asking and a running task still finishes."""
import json

import httpx
import pytest

from agent import auxiliary_client as aux
from agent.auxiliary_unavailable import welcome_exhausted_message
from agent.nous_rate_guard import active_nous_cooldown
from agent.title_generator import generate_title
from approval.smart import _smart_approve
from hermes_cli import anon_auth
from hermes_cli.auth import _save_active_provider_state
from hermes_cli.goals.manager import judge_goal
from run_agent import AIAgent
from tests.agent.test_welcome_error_identity import NAMED, WELCOME
from tests.hermes_cli.anon_portal import make_jwt

MESSAGES = [{"role": "user", "content": "Check this project"}]
USED = {"status": 429, "message": "refused", "reason": "free_trial_used", "retry_after": 604800}


def _completion(content="APPROVE", **message):
    return {"model": "test", "choices": [{"index": 0, "finish_reason": "tool_calls" if message else "stop",
                                          "message": {"role": "assistant", "content": content, **message}}]}


@pytest.fixture
def host(tmp_path, monkeypatch):
    """The welcome and account hosts: ``host.answer(body) -> (status, json)`` decides, ``host.hits`` counts."""
    class Host:
        key = make_jwt()
        route = (key, WELCOME)
        hits: list[str] = []
        task_config: dict = {}
        answer = staticmethod(lambda body: (200, _completion()))

    host = Host()
    host.hits = []

    def serve(_transport, request):
        if request.url.path != "/v1/chat/completions":  # the model-metadata probe
            return httpx.Response(404)
        host.hits.append(request.url.host)
        status, body = host.answer(json.loads(request.content))
        return httpx.Response(status, json=body)

    async def serve_async(transport, request):
        return serve(transport, request)

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _save_active_provider_state("nous", {"auth_method": anon_auth.ANON_AUTH_METHOD})
    monkeypatch.setattr(aux, "_read_nous_auth", dict)
    monkeypatch.setattr(aux, "_resolve_nous_runtime_api", lambda **kw: host.route)
    monkeypatch.setattr(aux, "_get_auxiliary_task_config", lambda task: host.task_config)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", serve)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", serve_async)
    return host


def _agent(host, session_id, **kwargs):
    return AIAgent(provider="nous", model="nous/welcome", base_url=WELCOME, api_key=host.key, session_id=session_id,
                   quiet_mode=True, skip_context_files=True, skip_memory=True, save_trajectories=False,
                   **{"enabled_toolsets": [], **kwargs})


@pytest.mark.parametrize("task_config", [{}, {"provider": "nous", "model": "nous/welcome"}])
@pytest.mark.parametrize("main_first", [True, False])
def test_one_refusal_stops_every_later_request(host, task_config, main_first):
    host.task_config = task_config
    with aux.scoped_runtime_main(vars(_agent(host, "warm"))):
        assert _smart_approve("echo hello", "test") == "approve"  # the client is cached before the refusal
    host.hits.clear()
    host.answer = lambda body: (429, USED)

    for index in range(3):
        agent = _agent(host, f"s{index}")
        if main_first:
            assert agent.run_conversation("Check this project")["free_tier"]["kind"] == "refused"
        with aux.scoped_runtime_main(vars(agent)):
            failures = []
            assert generate_title("Check this project", failure_callback=lambda *a: failures.append(a)) is None
            assert _smart_approve("echo hello", "test") == "escalate"
            assert judge_goal("Check this project", "Done")[0] == "continue"
            assert agent.context_compressor._generate_summary(MESSAGES) is None
            assert agent.context_compressor._last_summary_auth_failure  # compaction keeps the history
        if index:
            assert anon_auth.FREE_TRIAL_USED_COPY in str(failures[0][1])  # not "run hermes setup"
    assert len(host.hits) == 1


def test_a_refused_side_call_does_not_end_the_task_the_server_still_serves(host, monkeypatch):
    """The last free message's tool follow-ups are served after the trial is spent; side calls are not."""
    call = {"id": "c1", "type": "function", "function": {"name": "todo_list", "arguments": "{}"}}

    def answer(body):
        if not body.get("tools"):
            return 429, USED
        if body["messages"][-1]["role"] == "tool":
            return 200, _completion("all done")
        return 200, _completion("", tool_calls=[call])

    host.answer = answer
    agent = _agent(host, "last-message", enabled_toolsets=["todo"])
    agent._disable_streaming = True
    run_tools = agent._execute_tool_calls

    def approve_then_run(*args, **kwargs):
        with aux.scoped_runtime_main(vars(agent)):
            assert _smart_approve("rm x", "test") == _smart_approve("rm y", "test") == "escalate"
        return run_tools(*args, **kwargs)

    monkeypatch.setattr(agent, "_execute_tool_calls", approve_then_run)
    assert agent.run_conversation("Check this project")["final_response"] == "all done"
    assert len(host.hits) == 3  # the message, one refused approval, the follow-up
    assert active_nous_cooldown(anonymous=True)  # the served follow-up did not reopen the side calls


@pytest.mark.asyncio
async def test_streamed_and_async_side_calls_record_and_respect_the_refusal(host):
    host.task_config = {"provider": "nous", "model": "nous/welcome"}
    await aux.async_call_llm("compression", messages=MESSAGES)  # caches the async client
    host.hits.clear()
    host.answer = lambda body: (429, USED)
    for _ in range(2):
        with pytest.raises(Exception, match="refused|free messages"):
            aux.call_llm("moa_aggregator", messages=MESSAGES, stream=True)
        with pytest.raises(aux.AuxiliaryClientUnavailable):
            await aux.async_call_llm("compression", messages=MESSAGES)
    assert len(host.hits) == 1


def test_signing_in_during_the_cooldown_restores_side_calls(host, monkeypatch):
    host.task_config = {"provider": "nous", "model": "nous/welcome"}
    assert _smart_approve("echo hello", "test") == "approve"
    host.answer = lambda body: (429, USED)
    assert _smart_approve("echo hello", "test") == "escalate"

    _save_active_provider_state("nous", {"auth_method": "oauth"})
    host.route = (make_jwt(account_tier="free", client_id="hermes-cli"), NAMED)
    host.answer = lambda body: (200, _completion())
    monkeypatch.setattr("hermes_cli.models.get_nous_recommended_aux_model", lambda **kw: "test")
    assert _smart_approve("echo hello", "test") == "approve"
    assert host.hits[-1] == httpx.URL(NAMED).host


def test_a_leftover_cooldown_says_nothing_about_another_provider(host, monkeypatch):
    """The guest cooldown lasts a week and a sign-in keeps it: only a guest on the free route is out of messages."""
    host.answer = lambda body: (429, USED)
    guest = _agent(host, "guest")
    with aux.scoped_runtime_main(vars(guest)):
        assert _smart_approve("echo hello", "test") == "escalate"
    assert active_nous_cooldown(anonymous=True)

    monkeypatch.setattr("agent.context_compressor.call_llm", lambda **kw: (_ for _ in ()).throw(TimeoutError("slow")))
    for base_url, kept in ((WELCOME, True), (NAMED, False)):
        compressor = guest.context_compressor
        compressor.base_url, compressor._last_summary_auth_failure = base_url, False
        compressor._summary_failure_cooldown_until = 0
        compressor._generate_summary(MESSAGES)
        assert bool(compressor._last_summary_auth_failure) is kept

    assert welcome_exhausted_message() == anon_auth.FREE_TRIAL_USED_COPY
    _save_active_provider_state("nous", {"auth_method": "oauth"})
    assert welcome_exhausted_message() is None
