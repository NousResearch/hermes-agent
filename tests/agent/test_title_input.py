"""Title-only input must not change history, eligibility, or fallback behavior."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.turn_context import _maybe_title_session_at_turn_start
from session_rules.machinery_kind import PLUGIN_NOTICE_METADATA_KEY


@pytest.mark.parametrize("override, content, expected", [
    (None, "Ordinary request", "Ordinary request"),
    ("Actual question", "Injected model context", "Actual question"),
    ("  Actual question  ", "Injected model context", "Actual question"),
    ("", "Injected model context", None),
    ("   ", "Injected model context", None),
    (None, [{"type": "text", "text": "Image caption"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}], "Image caption"),
    (None, [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}], None),
])
def test_title_input_override_is_optional_and_history_is_unchanged(monkeypatch, override, content, expected):
    agent = SimpleNamespace(_session_db=Mock(), session_id="test", _session_db_created=True)
    messages = [{"role": "user", "content": content}]
    original = deepcopy(messages)
    title = Mock()
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", title)

    _maybe_title_session_at_turn_start(agent, messages, override)

    assert messages == original
    if expected is None:
        title.assert_not_called()
    else:
        assert title.call_args.args[2] == expected
        assert title.call_args.kwargs["conversation_history"] is messages


@pytest.mark.parametrize("override, expected", [(None, "attachment"), ("Original question", "Original question")])
def test_title_override_preserves_upstream_paste_preview(monkeypatch, override, expected):
    agent = SimpleNamespace(_session_db=Mock(), session_id="test", _session_db_created=True)
    messages = [{"role": "user", "content": "attachment",
                 "display_metadata": {"title_preview": "pasted topic"}}]
    original = deepcopy(messages)
    title = Mock()
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", title)
    _maybe_title_session_at_turn_start(agent, messages, override)
    assert title.call_args.args[2] == expected
    assert title.call_args.kwargs["title_preview"] == "pasted topic"
    assert title.call_args.kwargs["conversation_history"] is messages
    assert messages == original


@pytest.mark.parametrize("text, titleable", [("/help", True), ("[CONTEXT COMPACTION] synthetic handoff", False)])
def test_title_override_preserves_existing_control_message_eligibility(monkeypatch, text, titleable):
    agent = SimpleNamespace(_session_db=Mock(), session_id="test", _session_db_created=True)
    start = Mock()
    monkeypatch.setattr("agent.memory_provider.spawn_context_thread", start)

    _maybe_title_session_at_turn_start(agent, [{"role": "user", "content": "injected context"}], text)

    assert start.called is titleable


NOTICE_TEXT = "[opencode] your run stopped: PRIVATE_NOTICE_TEXT"


def _notice(**row):
    return {"role": "user", "content": NOTICE_TEXT, "display_kind": "hidden",
            "display_metadata": {PLUGIN_NOTICE_METADATA_KEY: True}, **row}


@pytest.mark.parametrize("row, override, titled", [
    (_notice(), None, False),
    (_notice(), NOTICE_TEXT, False),  # the gateway's title-only override cannot name a session after it either
    # Everything else keeps today's behaviour: a composer's hidden send, a title preview, an unhidden injection.
    ({"role": "user", "content": NOTICE_TEXT, "display_kind": "hidden"}, None, True),
    ({"role": "user", "content": NOTICE_TEXT, "display_kind": "hidden", "display_metadata": {"title_preview": "topic"}},
     None, True),
    ({"role": "user", "content": NOTICE_TEXT, "display_kind": "internal_notification"}, None, True),
    ({"role": "user", "content": NOTICE_TEXT, "display_metadata": {PLUGIN_NOTICE_METADATA_KEY: True}}, None, True),
])
def test_a_plugin_notice_never_names_a_session(monkeypatch, row, override, titled):
    agent = SimpleNamespace(_session_db=Mock(), session_id="test", _session_db_created=True)
    title = Mock()
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", title)

    _maybe_title_session_at_turn_start(agent, [row], override)

    assert title.called is titled


def test_plugin_notices_do_not_count_as_a_sessions_earlier_questions(monkeypatch):
    """Counted as questions, two notices before the first real message would end its titling attempt."""
    from agent import title_generator

    history = [_notice(), _notice(), {"role": "user", "content": "Fix the login"}]
    instant = Mock()
    monkeypatch.setattr(title_generator, "_has_upgraded_title", lambda *a, **k: True)
    monkeypatch.setattr(title_generator, "_auto_title_enabled", lambda: True)
    monkeypatch.setattr(title_generator, "_model_title_upgrade_enabled", lambda: False)
    monkeypatch.setattr(title_generator, "apply_instant_title", instant)

    title_generator.maybe_auto_title(Mock(), "test", "Fix the login", conversation_history=history)

    instant.assert_called_once()


@pytest.mark.parametrize("platform", ["cron", "subagent", "CRON"])
def test_title_override_cannot_enable_titling_for_machine_runs(monkeypatch, platform):
    agent = SimpleNamespace(_session_db=Mock(), session_id="test", platform=platform)
    title = Mock()
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", title)

    _maybe_title_session_at_turn_start(agent, [], "Actual question")

    title.assert_not_called()
