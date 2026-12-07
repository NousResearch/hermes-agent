"""Regression tests: a failed ``model_config`` decode must never be written back.

``_merge_model_config_json`` is the one place that keeps ``_branched_from`` /
``_delegate_from`` / ``_reset_from`` alive. ``_parse_model_config`` collapses
malformed JSON and JSON scalars to ``{}`` (indistinguishable from a legal empty
config), so the merge then wrote the patched empty dict back as the WHOLE
``model_config`` — one bad row plus one routine ``/yolo`` toggle permanently
destroyed every lineage marker in it.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from typing import Any, Optional

import pytest

from persistence.sqlite.conversation._store.messages import (
    append_message, archive_and_compact, get_active_message_watermark, get_messages,
)
from persistence.sqlite.conversation._store.prune_rewrite import rewrite_pruned_rows
from persistence.sqlite.conversation._store.sessions import create_session, get_session, set_session_yolo
from tests.persistence_sqlite.conftest import store_for


def _raw_config(scope_a, session_id: str) -> Optional[str]:
    connection = sqlite3.connect(store_for(scope_a))
    try:
        row = connection.execute("SELECT model_config FROM sessions WHERE id = ?", (session_id,)).fetchone()
    finally:
        connection.close()
    return row[0] if row else None


def _session_with_raw_config(holder, scope_a, session_id: str, raw: Optional[str]) -> None:
    create_session(holder, session_id, source="webui")
    connection = sqlite3.connect(store_for(scope_a))
    try:
        connection.execute("UPDATE sessions SET model_config = ? WHERE id = ?", (raw, session_id))
        connection.commit()
    finally:
        connection.close()


def test_merge_refuses_unparseable_config_and_preserves_row(backend, scope_a, caplog) -> None:
    """Truncated JSON + one /yolo toggle must not rewrite the row's config."""
    holder = backend.open(scope_a).holder()
    raw = '{"yolo_mode": false, "_delegate_from": "abc"'  # truncated write
    _session_with_raw_config(holder, scope_a, "s1", raw)

    with caplog.at_level(logging.ERROR, logger="hermes_state"):
        set_session_yolo(holder, "s1", True)

    assert _raw_config(scope_a, "s1") == raw  # byte-identical: the failed decode never writes
    assert "failed to decode" in caplog.text
    assert "refusing" in caplog.text


def test_merge_refuses_non_dict_json_and_preserves_row(backend, scope_a) -> None:
    """A JSON scalar/array payload is also a failed decode — never written back."""
    holder = backend.open(scope_a).holder()
    _session_with_raw_config(holder, scope_a, "s2", '"5"')

    set_session_yolo(holder, "s2", True)

    assert _raw_config(scope_a, "s2") == '"5"'


@pytest.mark.parametrize("raw", ['{"_delegate_from": "abc"', '"5"', "[1, 2]"])
@pytest.mark.parametrize("coverage", ["covered_ids", "watermark"])
def test_compaction_commits_without_rewriting_invalid_config(backend, scope_a, raw, coverage):
    holder = backend.open(scope_a).holder()
    _session_with_raw_config(holder, scope_a, "compact", raw)
    append_message(holder, "compact", "user", "old")
    watermark = get_active_message_watermark(holder, "compact")
    kwargs: dict[str, Any] = {coverage: [watermark] if coverage == "covered_ids" else watermark}

    assert archive_and_compact(
        holder, "compact", [{"role": "assistant", "content": "summary"}],
        model_config_patch={"_proactive_pruned": True}, **kwargs,
    ) == 1
    assert _raw_config(scope_a, "compact") == raw
    assert [m["content"] for m in get_messages(holder, "compact")] == ["summary"]
    assert get_session(holder, "compact")["message_count"] == 1
    connection = sqlite3.connect(store_for(scope_a))
    try:
        rows = connection.execute(
            "SELECT active, compacted FROM messages WHERE session_id = ? AND role = 'user'", ("compact",),
        ).fetchall()
    finally:
        connection.close()
    assert [tuple(row) for row in rows] == [(0, 1)]


def test_prune_rewrite_applies_rows_but_not_the_config_patch(backend, scope_a) -> None:
    """The in-place prune commit keeps rewriting rows; only the metadata write over a failed decode is skipped."""
    holder = backend.open(scope_a).holder()
    raw = '{"_delegate_from": "abc"'
    _session_with_raw_config(holder, scope_a, "prune", raw)
    append_message(holder, "prune", "assistant", "run it")  # only assistant/tool rows are rewritten in place
    original: dict[str, Any] = get_messages(holder, "prune")[0]
    replacement = {**original, "content": "[pruned]"}

    assert rewrite_pruned_rows(holder, "prune", [(original, replacement)], model_config_patch={"_prune_anchor": 3}) == 1
    assert _raw_config(scope_a, "prune") == raw
    assert [m["content"] for m in get_messages(holder, "prune")] == ["[pruned]"]


@pytest.mark.parametrize("raw", ["", None, "{}"])
def test_empty_config_still_merges_normally(backend, scope_a, raw: Optional[str]) -> None:
    """'' / NULL / '{}' remain the legal empty-config shapes: patch applies."""
    holder = backend.open(scope_a).holder()
    sid = f"s_empty_{raw!r}"
    _session_with_raw_config(holder, scope_a, sid, raw)

    set_session_yolo(holder, sid, True)

    stored = _raw_config(scope_a, sid)
    assert stored is not None
    assert json.loads(stored) == {"yolo_mode": True}
