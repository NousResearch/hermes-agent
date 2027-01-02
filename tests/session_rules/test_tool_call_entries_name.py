"""Nameless tool_call batch entries must fail with a recovery hint."""

import json

from session_rules.tool_call_entries import normalize_tool_call_entries


def test_nameless_entry_error_includes_recovery_hint():
    entries, err = normalize_tool_call_entries({"calls": [{"arguments": {"method": "GET"}}]})
    assert entries == []
    assert err is not None
    assert "requires a 'name'" in err
    assert "Resend each entry" in err
    assert "smaller body" in err


def test_intact_large_named_body_still_normalizes():
    body = json.dumps({"notes": "N" * 3500})
    entries, err = normalize_tool_call_entries({
        "calls": [{
            "arguments": {"method": "POST", "path": "/v1/batch", "body": body},
            "name": "identyclaw_request",
        }]
    })
    assert err is None
    assert entries[0]["name"] == "identyclaw_request"
    assert entries[0]["arguments"]["body"] == body
