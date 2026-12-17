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


def _ask_mode():
    (get_hermes_home() / "config.yaml").write_text("privacy:\n  local_inference_only: true\n  cloud_escalation: ask\n")


def _cloud_agent(answer):
    """A locked session on a cloud model whose user answers the escalation question with ``answer``
    (a choice string, or a non-submitted outcome such as ``timed_out``)."""
    agent = _agent(base_url="https://api.example.com/v1", model="gpt")
    agent.compression_enabled, agent._fallback_chain = False, []
    agent.client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="cloud reply", tool_calls=None), finish_reason="stop")],
        model="gpt", usage=None)
    asked = []

    def _clarify(questions):
        asked.append(questions)
        if answer in ("timed_out", "undelivered", "cancelled"):
            return {"answers": {}, "outcome": answer}
        return {"answers": {questions[0]["qid"]: questions[0]["choices"][0 if answer == "allow" else 1]},
                "outcome": "submitted"}

    agent.clarify_callback = _clarify
    return agent, asked


def test_allow_once_sends_that_turn_only_and_asks_again_next_turn():
    """Local with exceptions: one question per turn; Allow once lets exactly that destination answer
    this turn, the next turn asks afresh, and another model in a granted turn is asked about again."""
    _ask_mode()
    agent, asked = _cloud_agent("allow")
    first = agent.run_conversation("look up the weather")
    assert first["final_response"] == "cloud reply" and len(asked) == 1
    assert "api.example.com" in asked[0][0]["question"] and len(asked[0][0]["choices"]) == 2
    assert agent.client.chat.completions.create.call_count == 1

    agent.run_conversation("now look up the news")  # a new query: fresh consent, never carried over
    assert len(asked) == 2 and agent.client.chat.completions.create.call_count == 2

    local_inference.open_escalation_turn(agent)
    local_inference.check_route("custom", "gpt", "https://api.example.com/v1", agent=agent)  # asks: granted
    local_inference.check_route("custom", "gpt", "https://api.example.com/v1", agent=agent)  # held: no ask
    assert len(asked) == 3
    local_inference.check_route("openrouter", "other", "https://openrouter.ai/api/v1", agent=agent)
    assert len(asked) == 4  # a different provider/model is a different grant
    local_inference.close_escalation_turn(agent)
    with pytest.raises(LocalInferenceRefused):  # outside a turn nothing is asked or allowed
        local_inference.check_route("custom", "gpt", "https://api.example.com/v1", agent=agent)
    assert len(asked) == 4


@pytest.mark.parametrize("answer", ["keep", "timed_out", "undelivered"])
def test_keep_local_or_no_answer_sends_nothing_and_keeps_the_message(answer):
    _ask_mode()
    agent, asked = _cloud_agent(answer)
    result = agent.run_conversation("private notes")
    agent.client.chat.completions.create.assert_not_called()
    assert len(asked) == 1 and result["failed"] is True and result["error"].startswith("Kept local")
    assert any(m.get("role") == "user" and m.get("content") == "private notes" for m in result["messages"])

    _set_lock(True)  # locked Local (no cloud_escalation): never asks
    agent.run_conversation("again")
    assert len(asked) == 1
