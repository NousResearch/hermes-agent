"""Compact gateway progress keeps the complete localized tool count."""

from queue import SimpleQueue

import pytest

from agent.display import build_tool_preview
from agent.i18n import SUPPORTED_LANGUAGES, t
from gateway.run_turn_runner import TurnRunner
from gateway.session import SessionSource
from gateway.turn_context import TurnContext
from tests.gateway.test_run_progress_topics import ProgressCaptureAdapter, _make_runner


@pytest.mark.parametrize(
    ("language", "expected_language"),
    [(lang, lang) for lang in SUPPORTED_LANGUAGES] + [pytest.param("unsupported", "en", id="fallback-en")],
)
@pytest.mark.parametrize("count", [0, 1, 2, 10])
def test_bridge_progress_keeps_full_localized_count(monkeypatch, language, expected_language, count):
    monkeypatch.setenv("HERMES_LANGUAGE", language)
    adapter = ProgressCaptureAdapter()
    ctx = TurnContext(
        source=SessionSource(platform=adapter.platform, chat_id="123"),
        progress_mode="all",
        tool_progress_enabled=True,
        progress_queue=SimpleQueue(),
    )
    turn = TurnRunner(_make_runner(adapter), ctx)
    args = {"names": [f"tool_{index}" for index in range(count)]}
    turn.progress_callback("tool.started", "tool_describe", build_tool_preview("tool_describe", args), args)

    title = t("display.bridge_label.describe", lang=expected_language)
    count_key = "display.bridge_label.count_one" if count == 1 else "display.bridge_label.count_many"
    count_text = t(count_key, lang=expected_language, count=count)
    assert str(count) in count_text
    assert f"{title} · {count_text}" in ctx.progress_queue.get_nowait()
