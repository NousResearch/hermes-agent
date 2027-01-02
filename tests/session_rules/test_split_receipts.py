"""Store replay of results interrupted by a delivery mirror."""

from session_rules.recovery import project_store_read_batches
from session_rules.turns import repair_message_sequence


def _row(role, content, **extra):
    return {"role": role, "content": content, "_db_persisted": True, **extra}


def _batch():
    calls = [
        {"id": key, "type": "function", "function": {"name": name, "arguments": "{}"}}
        for key, name in (("a", "terminal"), ("b", "terminal"), ("c", "read_file"))
    ]
    return _row("assistant", "", tool_calls=calls)


def _result(key):
    return _row("tool", f"result {key}", tool_call_id=key)


def test_mirror_between_saved_results_preserves_all_receipts():
    rows = [
        _row("user", "check"), _batch(), _result("a"), _row("assistant", "sent"),
        _result("b"), _row("assistant", "another"), _result("c"), _row("assistant", "done"),
    ]
    repair_message_sequence(None, rows, store_read=True)
    assert [row["content"] for row in rows if row["role"] == "tool"] == ["result a", "result b", "result c"]
    assert rows[-1]["content"] == "sent\nanother\ndone"
    assert repair_message_sequence(None, rows, store_read=True) == 0


def test_missing_effect_still_gets_a_notice():
    rows = [_batch(), _result("a"), _row("assistant", "sent"), _result("c")]
    projected, _ = project_store_read_batches(rows)
    assert projected[2]["tool_call_id"] == "b"
    assert projected[2]["_projected_orphan"]
    assert projected[3] is rows[3]
    assert projected[4] is rows[2]


def test_do_not_borrow_receipts_from_another_turn():
    for boundary in (_row("user", "next"), _batch(), {"role": "assistant", "content": "live"}):
        rows = [_batch(), _result("a"), _row("assistant", "sent"), boundary, _result("b")]
        projected, _ = project_store_read_batches(rows)
        assert projected[2]["_projected_orphan"]
        assert projected[2]["tool_call_id"] == "b"
        assert projected[-1] is rows[-1]


def test_model_reply_ends_the_batch_even_when_late_results_exist():
    reply = _row("assistant", "moving on", finish_reason="stop")
    rows = [_batch(), _result("a"), reply, _result("b"), _result("c")]
    repair_message_sequence(None, rows, store_read=True)
    results = [row for row in rows if row["role"] == "tool"]
    assert [row["tool_call_id"] for row in results] == ["a", "b"]
    assert results[1]["_projected_orphan"]
    assert rows[-1]["content"] == "moving on"


def test_store_fold_with_a_live_reply_still_needs_saving():
    rows = [_row("assistant", "sent"), {"role": "assistant", "content": "live"}]
    repair_message_sequence(None, rows, store_read=True)
    assert rows[0]["content"] == "sent\nlive"
    assert not rows[0].get("_db_persisted")
