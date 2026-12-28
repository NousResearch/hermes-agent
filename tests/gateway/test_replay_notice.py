"""Producer display fields survive rewriting a gateway transcript (#162701)."""

from types import SimpleNamespace

import pytest

from agent.prompt_builder import steer_user_row
from gateway.config import GatewayConfig
from gateway.response_filters import display_kind_for_event, display_metadata_for_event
from gateway.run import _build_gateway_agent_history, _build_replay_entry
from gateway.session import SessionStore
from persistence.conversation.messages import NewMessage
from session_rules.display_kinds import (
    INTERNAL_NOTIFICATION_DISPLAY_KIND, MACHINERY_DISPLAY_KINDS, PRESENTATION_KEY, USER_PRESENTATION,
)
from session_rules.turns import (
    INFLIGHT_TASK_RESTATEMENT, extract_human_user_text, repair_message_sequence, user_originated_turn_view,
)
from tests.fixtures.storage_seed import seed_session


def _display(row):
    return row.get("display_kind"), row.get("display_metadata")


def _user_row(content, event=None):
    row = {"role": "user", "content": content}
    if event is not None:
        row.update(display_kind=display_kind_for_event(event), display_metadata=display_metadata_for_event(event))
    return row


def _notice(content, kind):
    return _user_row(content, SimpleNamespace(
        internal=True, message_id='["completion", "fixture"]',
        metadata={"display_kind": kind, "display_text": "Background result"},
    ))


def _rewrite(store, rows):
    seed_session(store.persistence, "room", "matrix")
    store.persistence.messages.compact("room", [NewMessage.from_live(row) for row in rows])
    before = store.load_transcript("room")
    replay, _ = _build_gateway_agent_history(before)
    # Store load already repaired alternation. The turn loop repairs the replay view again.
    repair_message_sequence(SimpleNamespace(), replay)
    store.persistence.messages.compact("room", [NewMessage.from_live(row) for row in replay])
    return before


def test_notice_replay_preserves_display_fields_alongside_replay_stamp():
    kind = INTERNAL_NOTIFICATION_DISPLAY_KIND
    row = {"role": "user", "content": "Retained update", "timestamp": 1_700_000_000.0,
           "display_kind": kind, "display_metadata": {"detail": {"count": 2}, INFLIGHT_TASK_RESTATEMENT: 1}}
    expected = (kind, {"detail": {"count": 2}, INFLIGHT_TASK_RESTATEMENT: True})
    entry = _build_replay_entry("user", row["content"], row, preserve_timestamp=True)
    history, _ = _build_gateway_agent_history([row], inject_timestamps=True)
    assert _display(entry) == _display(history[0]) == expected
    assert entry["display_metadata"][INFLIGHT_TASK_RESTATEMENT] is True
    assert type(row["display_metadata"][INFLIGHT_TASK_RESTATEMENT]) is int
    assert history[0]["content"] == row["content"]
    assert history[0]["timestamp"] == row["timestamp"]
    entry["display_metadata"]["detail"]["count"] = 3
    assert row["display_metadata"]["detail"]["count"] == history[0]["display_metadata"]["detail"]["count"] == 2


@pytest.mark.parametrize("kind", sorted(MACHINERY_DISPLAY_KINDS))
def test_notice_human_notice_survives_second_repair_and_compaction(tmp_path, kind):
    path = tmp_path / "sessions"
    rows = [_notice("First update", kind), _user_row("My next question"), _notice("Second update", kind)]
    store = SessionStore(path, GatewayConfig())
    try:
        before = _rewrite(store, rows)
    finally:
        store.close_all_db_handles()
    reopened = SessionStore(path, GatewayConfig())
    try:
        after = reopened.load_transcript("room", repair_alternation=False)
        replay, _ = _build_gateway_agent_history(after)
        expected = [(row["content"], _display(row)) for row in rows]
        assert [(row["content"], _display(row)) for row in after] == expected
        assert [(row["content"], _display(row)) for row in replay] == expected
        assert [row["message_uid"] for row in after] == [row["message_uid"] for row in before]
        rewind = reopened.rewind_session("room")
        assert rewind is not None and rewind["target_text"] == "My next question"
    finally:
        reopened.close_all_db_handles()


def test_hidden_before_steer_does_not_hide_the_merged_human_correction(tmp_path):
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    steer = steer_user_row("Please change direction")
    hidden = {"role": "user", "content": "Widget context", "display_kind": "hidden"}
    try:
        _rewrite(store, [hidden, steer])
        after = store.load_transcript("room", repair_alternation=False)
        expected = f"{hidden['content']}\n\n{steer['content']}"
        assert [(row["content"], _display(row)) for row in after] == [(expected, (None, None))]
        rewind = store.rewind_session("room")
        assert rewind is not None and rewind["target_text"] == expected
    finally:
        store.close_all_db_handles()


def test_gateway_replay_keeps_explicit_human_presentation_on_api_prompt(tmp_path):
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    api = _user_row("API caller's request", SimpleNamespace(
        internal=True, metadata={PRESENTATION_KEY: USER_PRESENTATION},
    ))
    try:
        before = _rewrite(store, [_user_row("Previous prompt"), {"role": "assistant", "content": "OK"}, api])
        after = store.load_transcript("room", repair_alternation=False)[-1]
        assert _display(after) == _display(before[-1]) == (INTERNAL_NOTIFICATION_DISPLAY_KIND, {PRESENTATION_KEY: USER_PRESENTATION})
        assert extract_human_user_text(after) == api["content"]
        # Keep the original addressing policy; the kind still excludes this row from retry/undo.
        assert user_originated_turn_view(before[-1]) is user_originated_turn_view(after) is None
        rewind = store.rewind_session("room")
        assert rewind is not None and rewind["target_text"] == "Previous prompt"
    finally:
        store.close_all_db_handles()
