"""Public in-app preview tab actions use an acknowledged Desktop request."""

import json
from types import SimpleNamespace

from agent.inline_tool_executors import _desktop_preview, _drive_preview


def test_open_tab_returns_desktop_assigned_id():
    seen = []
    url = "https://one.example/"

    def open_tab(payload):
        seen.append(payload)
        return json.dumps({"success": True, "tab_id": "url:browser-fixture", "url": url})

    result = json.loads(_desktop_preview(
        SimpleNamespace(open_preview_tab_callback=open_tab),
        {"action": "open_tab", "url": url},
        None,
    ))

    assert result.get("tab_id") == "url:browser-fixture"
    assert len(seen) == 1
    assert seen[0]["url"] == url


def test_exact_read_never_uses_legacy_callback():
    tab_id = "url:browser-fixture"

    def exact(payload):
        assert payload["action"] == "read"
        assert payload["tab_id"] == tab_id
        return json.dumps({"text": "exact page"})

    agent = SimpleNamespace(
        preview_tab_operation_callback=exact,
        read_preview_callback=lambda **_: json.dumps({"text": "wrong page"}),
    )
    result = json.loads(_desktop_preview(agent, {"action": "read", "tab_id": tab_id}, None))
    assert result == {"text": "exact page"}


def test_invalid_open_tab_url_never_calls_bridge():
    seen = []

    def open_tab(payload):
        seen.append(payload)
        return json.dumps({"success": True, "tab_id": "url:browser-fixture", "url": payload.get("url")})

    for bad_url in ("", "not-a-url", "javascript:alert(1)", "file:///etc/passwd"):
        result = json.loads(_desktop_preview(
            SimpleNamespace(open_preview_tab_callback=open_tab),
            {"action": "open_tab", "url": bad_url},
            None,
        ))
        assert "error" in result
    assert seen == []


def test_exact_read_without_exact_callback_refuses_rather_than_redirecting():
    legacy_seen = []
    agent = SimpleNamespace(
        read_preview_callback=lambda **kw: legacy_seen.append(kw) or json.dumps({"text": "wrong page"}),
    )
    result = json.loads(_desktop_preview(agent, {"action": "read", "tab_id": "url:browser-fixture"}, None))
    assert "error" in result
    assert legacy_seen == []


def test_exact_drive_never_uses_legacy_callback():
    tab_id = "url:browser-fixture"
    legacy_seen = []
    exact_seen = []

    def exact(payload):
        exact_seen.append(payload)
        return json.dumps({"elements": ["btn-ok"]})

    agent = SimpleNamespace(
        preview_tab_operation_callback=exact,
        drive_preview_callback=lambda payload: legacy_seen.append(payload) or json.dumps({"elements": ["wrong"]}),
    )
    result = json.loads(_drive_preview(agent, {"action": "elements", "tab_id": tab_id}, None))
    assert result == {"elements": ["btn-ok"]}
    assert len(exact_seen) == 1
    assert exact_seen[0]["action"] == "elements"
    assert exact_seen[0]["tab_id"] == tab_id
    assert legacy_seen == []


def test_exact_drive_invalid_tab_id_never_uses_legacy_callback():
    legacy_seen = []
    exact_seen = []
    agent = SimpleNamespace(
        preview_tab_operation_callback=lambda payload: exact_seen.append(payload) or json.dumps({"elements": []}),
        drive_preview_callback=lambda payload: legacy_seen.append(payload) or json.dumps({"elements": ["wrong"]}),
    )
    for bad_tab_id in (None, "", "   "):
        result = json.loads(_drive_preview(agent, {"action": "elements", "tab_id": bad_tab_id}, None))
        assert "error" in result
    assert legacy_seen == []
    assert exact_seen == []


def test_exact_drive_without_exact_callback_refuses_rather_than_redirecting():
    legacy_seen = []
    agent = SimpleNamespace(
        drive_preview_callback=lambda payload: legacy_seen.append(payload) or json.dumps({"elements": ["wrong"]}),
    )
    result = json.loads(_drive_preview(agent, {"action": "elements", "tab_id": "url:browser-fixture"}, None))
    assert "error" in result
    assert legacy_seen == []
