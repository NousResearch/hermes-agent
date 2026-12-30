"""A chat turn that exhausted its empty-response retries says the model gave no FINAL reply.

Earlier commentary or tool progress from the same turn may already be on screen, so the notice must
not claim there was no reply at all. Presentation only: the agent result (what cron, memory and API
status match on) is untouched, partial answers pass through, and a bot peer gets no runtime text: the
bare exhausted explainer is withheld from it like the sentinel, while its real or partial answers pass.
"""

from types import SimpleNamespace

import pytest

from agent.i18n import t
from agent.turn_explainers import TurnExplainersMixin
from tests.gateway.test_empty_sentinel_rewrite_copy import _Runner

MODEL = "test/model"


def _explainer(reason="empty_response_exhausted", model=MODEL):
    return TurnExplainersMixin._format_turn_completion_explanation(reason, model=model)


async def _shape(final, reason="empty_response_exhausted", *, bot=False):
    result = {"final_response": final, "model": MODEL, "messages": [], "api_calls": 4,
              "failure_reason": "empty_response", "completed": True, "failed": False}
    if reason:
        result["turn_exit_reason"] = reason
    before = dict(result)
    source = SimpleNamespace(chat_id="c1", platform=SimpleNamespace(value="telegram"), is_bot=bot)
    response, silent, _ = await _Runner()._hmwa_shape_agent_response(
        result, source, history=[], session_entry=SimpleNamespace(session_id="s"), session_key=None,
        _quick_key=None, run_generation=0, _run_start_session_id="s", _platform_name="telegram",
        _msg_start_time=0.0,
    )
    assert silent is False and result == before
    return response


@pytest.mark.asyncio
@pytest.mark.parametrize("lang", ["en", "es", "uk"])
@pytest.mark.parametrize("final, reason, key", [
    ("explainer", "empty_response_exhausted", "gateway.errors.empty_response_final"),
    ("(empty)", "empty_response_exhausted", "gateway.errors.empty_response_final"),
    ("(empty)", None, "explainer.empty_response"),
])
async def test_empty_turn_notice_is_localized_and_says_no_final_reply(monkeypatch, lang, final, reason, key):
    monkeypatch.setenv("HERMES_LANGUAGE", lang)
    final = _explainer() if final == "explainer" else final
    assert await _shape(final, reason) == t("gateway.shared.warn_passthrough", error=t(key, model=MODEL))


@pytest.mark.asyncio
@pytest.mark.parametrize("lang", ["en", "es"])
@pytest.mark.parametrize("final, reason, bot, expected", [
    ("Your meeting is at 3pm.", "empty_response_exhausted", False, None),
    ("partial", "empty_response_exhausted", False, None),
    ("other_model", "empty_response_exhausted", False, None),
    ("explainer", None, False, None),
    ("partial_stream", "partial_stream_recovery", False, None),
    ("explainer", "empty_response_exhausted", True, ""),
    ("(empty)", "empty_response_exhausted", True, ""),
    ("Your meeting is at 3pm.", "empty_response_exhausted", True, None),
    ("partial", "empty_response_exhausted", True, None),
])
async def test_other_text_and_bot_peers_keep_their_presentation(monkeypatch, lang, final, reason, bot, expected):
    monkeypatch.setenv("HERMES_LANGUAGE", lang)
    text = {
        "partial": "The appointment starts at\n\n" + _explainer(),
        "explainer": _explainer(),
        "other_model": _explainer(model="other/model"),
        "partial_stream": _explainer("partial_stream_recovery"),
    }.get(final, final)
    assert await _shape(text, reason, bot=bot) == (text if expected is None else expected)
