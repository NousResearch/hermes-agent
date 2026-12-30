"""The optional token footer reports usage booked during the current turn."""

from types import SimpleNamespace

import pytest

from agent.prompt_cache_lifecycle.warmer import get_prompt_cache_warmer, session_totals_lock
from agent.usage_pricing import CanonicalUsage
from gateway.config import Platform
from gateway.run_turn_runner import TurnRunner
from gateway.session import SessionSource
from gateway.turn_context import TurnContext
from tests.gateway.test_local_viewer_events_submit import _RecordingAgent, _gateway_runner
from tests.gateway.test_run_progress_topics import _make_runner
from tests.gateway.test_runtime_footer_photo_caption import _Adapter, _streamed_turn


class _CountingAgent(_RecordingAgent):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.session_prompt_tokens, self.session_completion_tokens = 8_000, 900
        self.session_cache_read_tokens, self.session_reasoning_tokens = 512, 60
        self.session_total_tokens, self.session_cache_write_tokens = 8_900, 0
        self.session_input_tokens, self.session_output_tokens = 7_488, 900

    def run_conversation(self, message, **kwargs):
        if message == "work with keep-alive":
            refresh = CanonicalUsage(input_tokens=4, cache_read_tokens=96, output_tokens=1)
            with session_totals_lock(self):
                get_prompt_cache_warmer(self)._add_to_session_totals(refresh, amount=None)
        if message in ("work", "work with keep-alive"):
            self.session_prompt_tokens += 1_200
            self.session_completion_tokens += 25
            self.session_cache_read_tokens += 300
            self.session_reasoning_tokens += 5
        elif message == "reset":
            self.session_prompt_tokens = 100
            self.session_completion_tokens += 5
        return super().run_conversation(message, **kwargs)


def _turn_footer(monkeypatch, fields, message="work"):
    config = {"display": {"platforms": {"telegram": {"runtime_footer": {"enabled": True, "fields": fields}}}}}
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda: config)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="sid", user_id="u")
    ctx = TurnContext(
        source=source, message=message, history=[], session_id="sid", session_key="key", user_config=config,
        AIAgent=_CountingAgent, resolve_display_setting=lambda *_: False,
        _run_still_current=lambda: True, _hooks_ref=SimpleNamespace(loaded_hooks=False))
    result = TurnRunner(_gateway_runner(), ctx).run_sync()
    return _make_runner(_Adapter())._hmwa_runtime_footer_line(result, source, 2.0)


_USAGE = "usage:t=1,225 i=1,200 (300 cached) o=25 (5 reasoning)"


@pytest.mark.parametrize(("fields", "message", "expected"), [
    (["tokens"], "work", _USAGE),
    (["tokens"], "work with keep-alive", "usage:t=1,326 i=1,300 (396 cached) o=26 (5 reasoning)"),
    (["model", "tokens", "latency"], "work", f"session-model · {_USAGE} · 2s"),
    (["model", "tokens"], "idle", "session-model"),
    (["tokens"], "idle", ""),
    (["tokens", "latency"], "reset", "2s"),
    (["model"], "work", "session-model"),
])
def test_gateway_reports_only_this_turn_in_field_order(monkeypatch, fields, message, expected):
    assert _turn_footer(monkeypatch, fields, message) == expected


@pytest.mark.asyncio
async def test_streamed_reply_sends_only_the_trailing_usage(monkeypatch):
    adapter = _Adapter()
    await _streamed_turn(adapter, "text already sent", _turn_footer(monkeypatch, ["tokens"]))
    assert adapter.sent == [_USAGE]
