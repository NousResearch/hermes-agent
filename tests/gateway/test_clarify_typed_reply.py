"""A typed reply to a multiple-choice question always gets somewhere: a pick answers it, a wrong pick is
told what is valid and may try again, anything else goes to the agent as the person's own message."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from approval import clarify_gateway
from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource

SESSION_KEY = "typed-reply"
CHOICES = ["Deploy to staging (Recommended)", "Deploy to prod"]


@pytest.fixture
def reply(tmp_path, monkeypatch):
    """``await reply(text, multi)`` -> the handler's result, the question and what the chat was told."""
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    runner = GatewayRunner(config=GatewayConfig())
    chat = SimpleNamespace(send=AsyncMock())
    monkeypatch.setattr(runner, "_delivery_adapter_for", lambda source: chat)

    async def _reply(text, multi):
        entry = clarify_gateway.register("typed", SESSION_KEY, "Where?", CHOICES, multi_select=multi, authority={})
        source = SessionSource(platform=Platform.TELEGRAM, chat_id="chat", user_id="user")
        said = await runner._hm_clarify_reply(MessageEvent(text=text, source=source), source, SESSION_KEY)
        assert all(call.kwargs["metadata"]["_interim_send"] for call in chat.send.await_args_list)
        return said, entry, " ".join(call.args[1] for call in chat.send.await_args_list)

    yield _reply
    clarify_gateway.clear_session(SESSION_KEY)


@pytest.mark.asyncio
@pytest.mark.parametrize("text, multi", [
    ("deploy to prod, why?", True), ("neither, tell me more", True), ("1, why?", True), ("neither, tell me more", False)])
async def test_free_text_releases_the_question_and_reaches_the_agent(reply, text, multi):
    said, entry, _ = await reply(text, multi)
    assert said is None, "not consumed: the message goes on to the agent"
    assert entry.response == clarify_gateway.CANCELLED


@pytest.mark.asyncio
@pytest.mark.parametrize("text, multi", [("7", False), ("7", True), ("1, 7", True), ("0", False)])
async def test_an_out_of_range_number_is_told_the_range_and_can_retry(reply, text, multi):
    said, entry, told = await reply(text, multi)
    assert said == "" and "1" in told and str(len(CHOICES)) in told
    assert not entry.event.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("text, picked", [
    ("1, 2", ["Deploy to staging (Recommended)", "Deploy to prod"]), ("deploy to prod, 1", ["Deploy to prod", CHOICES[0]])])
async def test_a_comma_list_of_choices_still_answers(reply, text, picked):
    said, entry, told = await reply(text, True)
    assert said == told == "" and json.loads(entry.response) == picked


@pytest.mark.parametrize("text, choices, outcome", [
    ("do not deploy, run tests first", CHOICES, clarify_gateway.TEXT_REJECTED_PROSE),  # as many words as a choice
    ("やめて, なぜ？", ["staging", "prod"], clarify_gateway.TEXT_REJECTED_PROSE),
    ("1, 2.", CHOICES, clarify_gateway.TEXT_REJECTED_SELECTION),
    ("staging, prod", CHOICES, clarify_gateway.TEXT_REJECTED_SELECTION),
    ("deploy to stagng, 2", CHOICES, clarify_gateway.TEXT_REJECTED_SELECTION),
    ("New York, SanFrancisco", ["New York", "San Francisco"], clarify_gateway.TEXT_REJECTED_SELECTION),
    ("Yes, deploy it now", ["Yes, deploy it now", "No, keep it"], clarify_gateway.TEXT_RESOLVED),
    ("Yes, deploy it now, 2", ["Yes, deploy it now", "No, keep it"], clarify_gateway.TEXT_REJECTED_SELECTION),
])
def test_what_counts_as_a_pick(text, choices, outcome):
    clarify_gateway.register("typed", SESSION_KEY, "Where?", choices, multi_select=True, authority={})
    try:
        assert clarify_gateway.attempt_text_response("typed", text) == outcome
    finally:
        clarify_gateway.clear_session(SESSION_KEY)
