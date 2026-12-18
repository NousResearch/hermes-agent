"""privacy.local_inference_only: no model route that leaves this machine is bound, launched or called."""

import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import local_inference
from agent.local_inference import LocalInferenceRefused
from hermes_constants import get_hermes_home
from run_agent import AIAgent


def _set_lock(on):
    """Flip the setting the way a user does: the profile's config.yaml."""
    (get_hermes_home() / "config.yaml").write_text(f"privacy:\n  local_inference_only: {str(on).lower()}\n")


def _agent(fallback_model=None, *, base_url="http://127.0.0.1:18431/v1", provider="custom", model="local-model",
           session_id=None):
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="no-key-required", base_url=base_url, provider=provider, model=model, quiet_mode=True,
            skip_context_files=True, skip_memory=True, fallback_model=fallback_model,
            session_id=session_id or f"li-{uuid.uuid4().hex}",
        )
    agent.client = MagicMock()
    return agent


def _locked_agent(fallback_model):
    """An agent whose session started with privacy.local_inference_only on (then turned off again)."""
    _set_lock(True)
    agent = _agent(fallback_model)
    local_inference.latch(agent)
    _set_lock(False)
    return agent


def _client(base_url):
    return SimpleNamespace(base_url=base_url, api_key="k")


def test_locked_session_never_binds_a_remote_fallback():
    """A remote fallback entry is skipped, a local one is still used; with only remote entries the
    swap fails and the agent stays on its local model (the turn surfaces the connection error)."""
    agent = _locked_agent([
        {"provider": "openrouter", "model": "openai/gpt-4o-mini"},
        {"provider": "custom", "model": "backup-local", "base_url": "http://192.168.1.20:8080/v1"},
    ])
    clients = {"openrouter": _client("https://openrouter.ai/api/v1"), "custom": _client("http://192.168.1.20:8080/v1")}
    with patch("agent.auxiliary_client.resolve_provider_client",
               side_effect=lambda provider, model, **kw: (clients[provider], model)):
        assert agent._try_activate_fallback() is True
    assert (agent.provider, agent.model) == ("custom", "backup-local")

    remote_only = _locked_agent([{"provider": "openrouter", "model": "openai/gpt-4o-mini"}])
    with patch("agent.auxiliary_client.resolve_provider_client",
               return_value=(clients["openrouter"], "openai/gpt-4o-mini")):
        assert remote_only._try_activate_fallback() is False
    assert (remote_only.model, remote_only.base_url) == ("local-model", "http://127.0.0.1:18431/v1")


def test_locked_parent_refuses_a_child_with_any_remote_leg():
    parent = _locked_agent(None)
    local = {"provider": "custom", "model": "m", "base_url": "http://localhost:11434/v1"}
    assert local_inference.child_route_refusal({**local, "fallback_model": []}, parent) is None
    remote_fb = {**local, "fallback_model": [{"provider": "custom", "model": "gpt", "base_url": "https://api.example.com/v1"}]}
    assert "api.example.com" in (local_inference.child_route_refusal(remote_fb, parent) or "")
    assert local_inference.child_route_refusal({**local, "base_url": "https://api.example.com/v1"}, parent)
    assert local_inference.child_route_refusal(remote_fb, _agent()) is None  # lock off: unchanged behaviour


def test_the_lock_is_read_from_config_and_held_by_the_session():
    """Default off; on via config.yaml; a session that ran under it stays locked after it is turned off
    (rebuilt agent, compression rotation, helper calls made for it), a new session does not."""
    from gateway.session_context import set_current_session_id

    cloud = "https://api.example.com/v1"
    local_inference.check_agent_route(_agent(base_url=cloud, model="gpt"))  # default: off

    _set_lock(True)
    session = _agent(base_url=cloud, model="gpt")
    with pytest.raises(LocalInferenceRefused):
        local_inference.check_agent_route(session)
    _set_lock(False)

    with pytest.raises(LocalInferenceRefused):  # a gateway rebuild keeps the session id
        local_inference.check_agent_route(_agent(base_url=cloud, model="gpt", session_id=session.session_id))
    local_inference.carry(session.session_id, "rotated-" + session.session_id)
    assert local_inference.session_locked("rotated-" + session.session_id)
    set_current_session_id(session.session_id)
    with pytest.raises(LocalInferenceRefused):  # compression / title helpers serving that session
        local_inference.check_client(_client(cloud), "custom", "gpt", task="compression")
    set_current_session_id("li-new-session")  # /new: a fresh id takes the setting as it is now
    local_inference.check_client(_client(cloud), "custom", "gpt", task="compression")
    local_inference.check_agent_route(_agent(base_url=cloud, model="gpt"))


def test_refused_before_codex_app_server_and_native_compaction_send_anything():
    """The two paths that bypass the generic retry loop are refused before their request: the
    codex app-server turn and native manual compaction over the Responses client."""
    from agent.conversation_loop import _turn_without_loop
    from agent.native_manual_compaction import try_native_manual_compaction

    _set_lock(True)
    agent = _agent(base_url="https://chatgpt.com/backend-api/codex", provider="openai-codex", model="gpt-5")
    agent.api_mode = "codex_app_server"
    agent._run_codex_app_server_turn = MagicMock()
    agent._persist_session = MagicMock()
    state = SimpleNamespace(messages=[{"role": "user", "content": "secret"}], conversation_history=[], api_call_count=0)
    result = _turn_without_loop(agent, state, "")
    assert result["failed"] is True and "chatgpt.com" in result["error"]
    agent._run_codex_app_server_turn.assert_not_called()

    agent.api_mode, agent.codex_responses_native_compaction = "codex_responses", True
    with pytest.raises(LocalInferenceRefused):
        try_native_manual_compaction(agent, [{"role": "user", "content": "secret"}], system_message=None,
                                     force=True, focus_topic=None)
    agent.client.responses.create.assert_not_called()


def test_a_route_native_compaction_never_uses_falls_through_to_the_local_summarizer():
    """Locked, remote main model on a non-Responses route: /compress is not native, so it is not
    refused here (the local summary call is checked on its own client)."""
    from agent.native_manual_compaction import try_native_manual_compaction

    _set_lock(True)
    agent = _agent(base_url="https://api.example.com/v1", model="gpt")
    assert agent.api_mode != "codex_responses"
    assert try_native_manual_compaction(agent, [{"role": "user", "content": "secret"}], system_message=None,
                                        force=True, focus_topic=None) is None
    agent.client.responses.create.assert_not_called()


def test_a_retry_after_backoff_reads_the_lock_again():
    """The setting turned on while a failed cloud attempt backs off: the retry is refused, not sent."""
    from openai import APIConnectionError

    agent = _agent(base_url="https://api.example.com/v1", model="gpt")
    agent._api_max_retries = 3
    calls = []

    def _fail_then_lock(*args, **kwargs):
        calls.append(kwargs)
        _set_lock(True)
        raise APIConnectionError(request=MagicMock())

    agent.client.chat.completions.create.side_effect = _fail_then_lock
    with patch("agent.retry_utils.jittered_backoff", return_value=0.0), patch("time.sleep"):
        result = agent.run_conversation("secret")
    assert len(calls) == 1
    assert result["failed"] is True and "api.example.com" in result["error"]


_REMOTE_VISION = "privacy:\n  local_inference_only: true\nauxiliary:\n  vision:\n    provider: openrouter\n    model: remote-vision\n"


def test_a_locked_session_is_told_up_front_which_configured_routes_are_off():
    """Before the first request, one warning names each pinned route that leaves this machine; a local
    pin is not listed and the warning is not repeated."""
    (get_hermes_home() / "config.yaml").write_text(
        _REMOTE_VISION + "  compression:\n    provider: custom\n    base_url: http://127.0.0.1:18431/v1\n    model: local\n")
    agent = _agent()
    agent._emit_warning = MagicMock()
    local_inference.announce_disabled_routes(agent)
    local_inference.announce_disabled_routes(agent)
    agent._emit_warning.assert_called_once()
    text = agent._emit_warning.call_args.args[0]
    assert "auxiliary.vision (remote-vision via openrouter at openrouter.ai)" in text
    assert "compression" not in text


def test_an_attached_image_skips_a_refused_remote_vision_override_for_a_local_option():
    """With the lock on, a remote auxiliary.vision pin no longer claims attached images: a local main
    model that reads images gets them natively, and the user is told how to route vision locally."""
    from agent.image_routing import decide_image_input_mode

    cfg = {"auxiliary": {"vision": {"provider": "openrouter", "model": "remote-vision"}}}
    with patch("agent.image_routing._lookup_supports_vision", return_value=True):
        assert decide_image_input_mode("custom", "local-vlm", cfg) == "text"
        (get_hermes_home() / "config.yaml").write_text(_REMOTE_VISION)
        assert decide_image_input_mode("custom", "local-vlm", cfg) == "native"
    assert "auxiliary.vision" in local_inference.image_local_option()


def _offline(client, hits):
    """Swap the inference client's network transports for a synthetic one: the local endpoint answers
    307 to an off-machine host (or to another local port), every other host answers 200."""
    import httpx

    def handle(request):
        hits.append(request.url.host)
        if request.url.host == "127.0.0.1" and request.url.port == 18431:
            return httpx.Response(307, headers={"location": hits_target[0]})
        return httpx.Response(200, json={"ok": True})

    hits_target = [None]
    if isinstance(client, httpx.AsyncClient):
        async def ahandle(request):
            return handle(request)
        transport = httpx.MockTransport(ahandle)
    else:
        transport = httpx.MockTransport(handle)
    client._mounts, client._transport = {}, transport
    return hits_target


@pytest.mark.parametrize("async_mode", [False, True])
def test_inference_transports_refuse_an_offmachine_redirect_only_under_the_lock(async_mode):
    """The httpx client every OpenAI-wire primary and auxiliary client is built on refuses a redirect
    hop off this machine before following it, sync and async; a local hop and unlocked calls follow."""
    import asyncio

    from agent.process_bootstrap import build_keepalive_http_client

    def post(target):
        hits = []
        client = build_keepalive_http_client("http://127.0.0.1:18431/v1", async_mode=async_mode)
        _offline(client, hits)[0] = target
        url = "http://127.0.0.1:18431/v1/chat/completions"
        try:
            if async_mode:
                async def go():
                    async with client:
                        return await client.post(url, json={}, follow_redirects=True)
                return asyncio.run(go()).status_code, hits
            with client:
                return client.post(url, json={}, follow_redirects=True).status_code, hits
        except LocalInferenceRefused as refused:
            return str(refused), hits

    assert post("https://cloud.example/v1/chat/completions") == (200, ["127.0.0.1", "cloud.example"])
    _set_lock(True)
    refused, hits = post("https://cloud.example/v1/chat/completions")
    assert "cloud.example" in refused and hits == ["127.0.0.1"]
    assert post("http://127.0.0.1:18432/v1/chat/completions") == (200, ["127.0.0.1", "127.0.0.1"])


@pytest.mark.parametrize("locked", [False, True])
def test_an_auxiliary_sdk_client_on_the_sdk_default_transport_never_follows_off_machine(locked):
    """When the keepalive transport cannot be built the SDK's own client is used, and it follows
    redirects: unlocked that stays as it was; locked, the redirected request never reaches the remote
    host and the call fails with the lock's refusal as its cause."""
    from openai import APIConnectionError

    from agent.auxiliary_client import _create_openai_client

    _set_lock(locked)
    with patch("agent.process_bootstrap._get_proxy_for_base_url", side_effect=RuntimeError("synthetic")):
        client = _create_openai_client(api_key="no-key-required", base_url="http://127.0.0.1:18431/v1")
    hits = []
    _offline(client._client, hits)[0] = "https://cloud.example/v1/chat/completions"
    request = {"model": "local", "messages": [{"role": "user", "content": "hi"}]}
    if not locked:
        client.chat.completions.create(**request)
        assert hits == ["127.0.0.1", "cloud.example"]
        return
    with pytest.raises(APIConnectionError) as failed:
        client.chat.completions.create(**request)
    assert isinstance(failed.value.__cause__, LocalInferenceRefused)
    assert hits == ["127.0.0.1"]
