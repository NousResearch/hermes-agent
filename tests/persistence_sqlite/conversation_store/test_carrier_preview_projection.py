"""Session-list previews of compaction carriers SQL cannot split show what ``session_rules`` shows (#171031).

A summary folded onto an older carrier, or an ask quoting a handoff marker, used to put the
handoff scaffold (and the summary's text) in the sidebar preview of every listing surface.
"""

import pytest

from agent.context_compressor import ContextCompressor
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state.common import _shape_preview
from persistence.sqlite.conversation._store import sql_common
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.sessions import (
    create_session, list_recent_sessions_bounded, list_sessions_rich, session_previews_batch,
)
from session_rules import turns
from session_rules.turns import _MERGED_SUMMARY_DELIMITER, _SUMMARY_END_MARKER, flatten_message_text, user_originated_turn_view

ASK = "fix the login bug in auth.py"
IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}


def _fold(content, body, user_leading):
    """The compressor's own fold of a summary onto a tail user row."""
    compressor = ContextCompressor.__new__(ContextCompressor)
    compressor._summary_has_user_turn = True
    row = {"role": "user", "content": content}
    summary = ContextCompressor._with_summary_prefix(f"{turns.HISTORICAL_TASK_HEADING}\n{body}")
    compressor._merge_summary_into_tail_row(row, summary, "user", user_leading)
    return row["content"]


CARRIERS = {
    "nested_user_leading": [_fold(_fold(ASK, "secret-one", True), "secret-two", True)],
    "merged_ask_quotes_delimiter": [_fold(f"why does {_MERGED_SUMMARY_DELIMITER} show?", "secret-one", False)],
    "nested_ask_quotes_end": [_fold(_fold(f"why does {_SUMMARY_END_MARKER} show?", "secret-one", True), "secret-two", True)],
    "multimodal_nested": [_fold(_fold([{"type": "text", "text": ASK}, IMAGE], "secret-one", True), "secret-two", True)],
    "pure_nested_then_real_ask": [_fold(_fold("", "secret-one", True), "secret-two", True), ASK],
}


def _expected(user_rows):
    for content in user_rows:
        live = user_originated_turn_view({"role": "user", "content": content})
        if live is not None:
            return _shape_preview(flatten_message_text(live["content"]))
    return ""


@pytest.mark.parametrize("case", sorted(CARRIERS))
def test_every_listing_previews_the_live_ask_session_rules_shows(tmp_path, case):
    db = StoreHolder(tmp_path / "state.db")
    try:
        create_session(db, "s", "cli")
        for content in CARRIERS[case]:
            append_message(db, "s", "user", content)
            append_message(db, "s", "assistant", "ok")
        expected = _expected(CARRIERS[case])
        assert expected and "secret" not in expected and not expected.startswith(("[CONTEXT COMPACTION", "[PRIOR CONTEXT"))
        assert [row["preview"] for row in list_sessions_rich(db, limit=5)] == [expected]
        assert session_previews_batch(db, ["s"]) == {"s": expected}
        assert [row["preview"] for row in list_recent_sessions_bounded(db, limit=5)] == [expected]
    finally:
        db.close()


def test_ordinary_rows_and_single_folds_never_reach_the_python_projection(tmp_path, monkeypatch):
    calls = []
    real = sql_common._carrier_preview
    monkeypatch.setattr(sql_common, "_carrier_preview", lambda content: calls.append(content) or real(content))
    db = StoreHolder(tmp_path / "state.db")
    try:
        rows = {"plain": "x" * 50_000, "user_leading": _fold(ASK, "secret-one", True), "merged": _fold(ASK, "secret-one", False)}
        for sid, content in rows.items():
            create_session(db, sid, "cli")
            append_message(db, sid, "user", content)
        previews = {row["id"]: row["preview"] for row in list_sessions_rich(db, limit=5)}
        assert previews == {sid: _expected([content]) for sid, content in rows.items()}
        assert calls == []
    finally:
        db.close()
