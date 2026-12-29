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
