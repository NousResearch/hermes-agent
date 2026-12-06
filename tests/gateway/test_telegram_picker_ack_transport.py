"""A model picker tap whose answer is lost on the network still updates the card (#163613).

Telegram can fail ``answerCallbackQuery`` in transit: a timeout, a 502 Bad Gateway, a dropped
connection. The picker answered first and let that error escape, so the card never changed and
the button kept spinning. After a switch, the error escaped before the picker state was cleared.

These cases drive the adapter's real callback entry point with a query whose answer raises the
errors python-telegram-bot raises for those failures (the real library, or the gateway conftest
stand-in with the same class hierarchy).
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from telegram.error import BadRequest, NetworkError, TimedOut

from gateway.config import PlatformConfig
from plugins.platforms.telegram.adapter import TelegramAdapter

CHAT = "111"


class _Query:
    """``CallbackQuery`` stand-in whose ``answer()`` raises *answer_error*."""

    def __init__(self, data: str, answer_error: Exception | None = None):
        self.data = data
        self.message = SimpleNamespace(chat_id=111, chat=SimpleNamespace(type="private"), message_thread_id=None,
                                       message_id=5, text="picker")
        self.from_user = SimpleNamespace(id=111, first_name="tester")
        self.edits: list[str] = []
        self._answer_error = answer_error

    async def answer(self, text=None, **kwargs):
        if self._answer_error is not None:
            raise self._answer_error

    async def edit_message_text(self, **kwargs):
        self.edits.append(kwargs.get("text") or "")


def _adapter() -> TelegramAdapter:
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={}))
    adapter._bot = AsyncMock()
    adapter._is_callback_user_authorized = lambda *a, **k: True
    return adapter


def _picker_state() -> dict:
    return {
        "providers": [{"slug": "acme", "name": "Acme", "models": ["acme/big"], "total_models": 1}],
        "model_list": ["acme/big"],
        "current_model": "acme/small",
        "current_provider": "acme",
        "selected_provider": "acme",
        "selected_provider_name": "Acme",
        "session_key": "s",
        "on_model_selected": AsyncMock(return_value="Switched to acme/big"),
        "msg_id": 5,
    }


async def _tap(adapter: TelegramAdapter, query: _Query) -> None:
    await adapter._handle_callback_query(SimpleNamespace(callback_query=query), SimpleNamespace())


TRANSPORT_ERRORS = [
    pytest.param(lambda: TimedOut(), id="timed-out"),
    pytest.param(lambda: NetworkError("Bad Gateway"), id="bad-gateway"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("make_error", TRANSPORT_ERRORS)
async def test_provider_tap_still_shows_the_models_when_the_answer_fails_in_transit(make_error):
    adapter = _adapter()
    adapter._model_picker_state[CHAT] = _picker_state()
    query = _Query("mp:acme", make_error())

    await _tap(adapter, query)

    assert len(query.edits) == 1
    assert "Acme" in query.edits[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("make_error", TRANSPORT_ERRORS)
async def test_switch_runs_once_and_clears_the_picker_when_the_answer_fails_in_transit(make_error):
    adapter = _adapter()
    state = _picker_state()
    adapter._model_picker_state[CHAT] = state
    query = _Query("mc:0", make_error())

    await _tap(adapter, query)

    state["on_model_selected"].assert_awaited_once()
    assert CHAT not in adapter._model_picker_state
    assert query.edits and "acme/big" in query.edits[-1]

    # Once the network is back, a second tap on the same card finds no picker and cannot switch again.
    await _tap(adapter, _Query("mc:0"))
    state["on_model_selected"].assert_awaited_once()


@pytest.mark.asyncio
async def test_cancel_still_closes_the_card_when_the_answer_fails_in_transit():
    adapter = _adapter()
    adapter._model_picker_state[CHAT] = _picker_state()
    query = _Query("mx", TimedOut())

    await _tap(adapter, query)

    assert CHAT not in adapter._model_picker_state
    assert len(query.edits) == 1


@pytest.mark.asyncio
async def test_a_refused_answer_still_raises():
    adapter = _adapter()
    adapter._model_picker_state[CHAT] = _picker_state()
    query = _Query("mp:acme", BadRequest("Bad Request: message to edit not found"))

    with pytest.raises(BadRequest):
        await _tap(adapter, query)
