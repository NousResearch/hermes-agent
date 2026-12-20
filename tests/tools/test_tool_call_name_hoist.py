"""tool_call batch shape tolerance: an entry may inherit the batch's outer name."""

from tools.deferral import normalize_tool_call_entries


def test_batch_entry_inherits_outer_name():
    entries, err = normalize_tool_call_entries(
        {
            "name": "process_manage",
            "calls": [{"arguments": {"action": "wait", "session_id": "abc"}}],
        }
    )
    assert err is None
    assert entries == [
        {"name": "process_manage", "arguments": {"action": "wait", "session_id": "abc"}}
    ]


def test_entry_name_wins_over_outer_name():
    entries, err = normalize_tool_call_entries(
        {
            "name": "process_manage",
            "calls": [{"name": "session_search", "arguments": {"query": "x"}}],
        }
    )
    assert err is None
    assert entries[0]["name"] == "session_search"


def test_missing_name_still_reported_without_outer_name():
    entries, err = normalize_tool_call_entries({"calls": [{"arguments": {}}]})
    assert entries == []
    assert err is not None and "requires a 'name'" in err
