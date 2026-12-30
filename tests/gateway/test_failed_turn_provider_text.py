"""A failed turn's chat reply keeps Hermes' sentence and its next step, not the provider's own error text.

Everybody in a chat reads the reply, and the provider's wording names hosts, accounts and request ids.
Each case runs a real turn whose model call is refused, then shapes the result the way the gateway
does for a chat. The CLI, Desktop, the API server and webhooks read the same result and keep the full
reply. See #156287 and #81222.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai.types.chat import ChatCompletion

from agent import retry_utils
from gateway.response_filters import strip_trailing_silence_marker
from gateway.run_turn import GatewayTurnMixin
from run_agent import AIAgent

# What only the provider knows; none of it may reach a chat.
PROVIDER_ONLY = ("acct-TEST-4411", "llm.internal.test", "req-TEST-9f2c")
PROVIDER_TEXT = "refused for account acct-TEST-4411 at llm.internal.test (request req-TEST-9f2c)"
RAW_SURFACES = ("local", "api_server", "webhook", "msgraph_webhook")


class _Refused(RuntimeError):
    def __init__(self, status_code, text):
        super().__init__(text)
        self.status_code = status_code


def _refusal_in_the_answer(text):
    """An HTTP 200 whose answer is a safety refusal (``finish_reason: content_filter``)."""
    return ChatCompletion(id="test", created=1, model="test-model", object="chat.completion", choices=[
        {"index": 0, "finish_reason": "content_filter", "message": {"role": "assistant", "content": text}}])


REFUSALS = {
    "auth": _Refused(401, f"Incorrect API key, {PROVIDER_TEXT}"),
    "model_missing": _Refused(404, f"The model does not exist, {PROVIDER_TEXT}"),
    "billing": _Refused(402, f"Insufficient credits, {PROVIDER_TEXT}"),
    "exhausted": _Refused(503, f"Service unavailable, {PROVIDER_TEXT}"),
    "content_policy": _Refused(400, f"Content Exists Risk, {PROVIDER_TEXT}"),
    "refusal_in_the_answer": lambda *_a, **_k: _refusal_in_the_answer(f"I can't help: {PROVIDER_TEXT}"),
    # The refusal closes with a line the gateway strips from every reply before it is sent.
    "refusal_ending_in_a_silence_marker": lambda *_a, **_k: _refusal_in_the_answer(f"I can't help: {PROVIDER_TEXT}\nNO_REPLY"),
}


class _Runner(GatewayTurnMixin):
    def __init__(self):
        self.async_session_store = SimpleNamespace(clear_resume_pending=self._noop)

    async def _noop(self, *_a, **_k):
        return None

    async def _clear_restart_failure_count(self, *_a, **_k):
        return None

    def _session_state(self, _key):
        return SimpleNamespace(turn=SimpleNamespace(agent=SimpleNamespace(provider="custom")))


def _failed_turn(kind, streamed_first=""):
    """The result of a real turn whose every model call got the refusal ``kind``, after the model had
    already streamed ``streamed_first`` to the user."""
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("agent.compaction.context_compressor.get_model_context_length", return_value=200_000),
    ):
        agent = AIAgent(api_key="test-" + "key-12345678", base_url="http://127.0.0.1:9/v1", provider="custom",
                        model="test-model", quiet_mode=True, skip_context_files=True, skip_memory=True)
    agent.client = MagicMock()

    def call(*_a, **_k):
        agent._current_streamed_assistant_text = streamed_first
        if isinstance(REFUSALS[kind], Exception):
            raise REFUSALS[kind]
        return REFUSALS[kind]()

    with (
        patch.object(agent, "_interruptible_api_call", side_effect=call),
        patch.object(agent, "_try_activate_fallback", return_value=False),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
        patch.object(agent, "_dump_api_request_debug"),
        patch.object(retry_utils, "jittered_backoff", lambda *a, **k: 0.0),
    ):
        result = agent.run_conversation("hello")
    assert result["failed"] and all(part in result["final_response"] for part in PROVIDER_ONLY), result
    return result


async def _chat_reply(result, platform):
    source = SimpleNamespace(chat_id="c1", platform=SimpleNamespace(value=platform))
    response, silent, _ = await _Runner()._hmwa_shape_agent_response(
        result, source, history=[], session_entry=SimpleNamespace(session_id="s"), session_key=None,
        _quick_key=None, run_generation=0, _run_start_session_id="s", _platform_name=platform, _msg_start_time=0.0,
    )
    assert silent is False
    return response


@pytest.fixture(scope="module", params=sorted(REFUSALS))
def failed(request):
    return _failed_turn(request.param)


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ["telegram", "discord", "slack"])
async def test_chat_reply_keeps_the_sentence_and_drops_the_provider_text(failed, platform):
    full = failed["final_response"]
    reply = await _chat_reply(dict(failed), platform)
    assert "Provider said" not in reply and not any(part in reply for part in PROVIDER_ONLY), reply
    # What is left is Hermes' own sentence, word for word.
    sentence = reply.split("\n\n")[0].rstrip(".")
    assert len(sentence) > 20 and sentence in full, (reply, full)


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", RAW_SURFACES)
async def test_local_and_programmatic_surfaces_keep_the_full_reply(failed, platform):
    # Every surface drops a closing silence-marker line; nothing else changes.
    assert await _chat_reply(dict(failed), platform) == strip_trailing_silence_marker(failed["final_response"])


@pytest.mark.asyncio
async def test_billing_reply_ends_the_label_instead_of_quoting_the_error():
    reply = await _chat_reply(_failed_turn("billing"), "telegram")
    assert reply.split("\n\n")[0] == "Billing or credits exhausted."


@pytest.mark.asyncio
async def test_an_answer_streamed_before_the_failure_stays_whole():
    """Even when the model had written the very words the provider then answered with."""
    error = _failed_turn("auth")["error"]
    answer = f"The log shows this line:\n\nProvider said: {error}\n\nI will look into it."
    result = _failed_turn("auth", streamed_first=answer)
    assert result.get("partial") and result["final_response"].startswith(answer), result
    reply = await _chat_reply(result, "telegram")
    assert reply.startswith(answer + "\n\n") and reply.count("Provider said") == 1, reply
    assert "rejected your API key" in reply


@pytest.mark.asyncio
@pytest.mark.parametrize("platform, quoted", [("telegram", False), ("api_server", True)])
async def test_the_reply_sent_before_a_queued_follow_up_follows_the_same_rule(platform, quoted):
    result = _failed_turn("model_missing")
    runner = _Runner()
    runner._record_room_silence_decision = AsyncMock()
    runner._deliver_queued_first_response = AsyncMock(return_value=True)
    turn = MagicMock(mute_notification_reply=False, stream_consumer_holder=[None], session_key="k",
                     source=SimpleNamespace(chat_id="c1", platform=SimpleNamespace(value=platform)))
    await runner._run_agent_deliver_first_response(turn, MagicMock(), result, result, None)
    sent = runner._deliver_queued_first_response.call_args.args[0]
    assert "isn't available on custom" in sent
    assert ("Provider said" in sent) is quoted and all((part in sent) is quoted for part in PROVIDER_ONLY), sent


@pytest.mark.asyncio
@pytest.mark.parametrize("failed, answer", [
    # A finished answer that quotes the words.
    (False, f"The log shows this line.\n\nProvider said: {PROVIDER_TEXT}"),
    # A failure whose own sentence has no quote (the provider worded it for display), after an
    # answer that runs on past the same words.
    (True, f"The log shows this line.\n\nProvider said: {PROVIDER_TEXT}, twice.\n\nSign in again with `example login`."),
])
async def test_the_same_words_in_the_models_answer_are_not_cut(failed, answer):
    result = {"final_response": answer, "messages": [], "api_calls": 1, "completed": not failed, "failed": failed,
              "error": PROVIDER_TEXT}
    assert await _chat_reply(result, "telegram") == answer


@pytest.mark.asyncio
@pytest.mark.parametrize("platform, quoted", [("telegram", False), ("local", True), ("api_server", True)])
async def test_a_refusal_that_escapes_the_turn_follows_the_same_rule(platform, quoted):
    source = SimpleNamespace(chat_id="c1", platform=SimpleNamespace(value=platform))
    reply = await _Runner()._hmwa_content_policy_error_reply(
        REFUSALS["content_policy"], event=None, source=source, session_entry=None, session_key="k",
        prepared=SimpleNamespace(message_text=None),
    )
    assert "safety filter refused this request" in reply
    assert ("Provider said" in reply) is quoted and all((part in reply) is quoted for part in PROVIDER_ONLY), reply
