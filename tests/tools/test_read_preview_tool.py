"""Tests for the GUI-surface ``read_preview`` tool."""

import json

from tools import read_preview_tool as rp




def test_requires_callback():
    """Outside the desktop GUI there is no bridge — a clear error, no crash."""
    result = json.loads(rp.read_preview_tool(callback=None))
    assert "desktop" in result["error"]


def test_passes_json_through():
    payload = {"kind": "url", "url": "https://news.ycombinator.com", "title": "HN", "text": "hello"}
    result = json.loads(rp.read_preview_tool(callback=lambda **_: json.dumps(payload)))
    assert result == payload


def test_wraps_non_json_text():
    result = json.loads(rp.read_preview_tool(callback=lambda **_: "plain words"))
    assert result == {"text": "plain words"}


def test_window_forwarded_and_validated():
    seen = {}

    def cb(**kwargs):
        seen.update(kwargs)
        return json.dumps({"kind": "url"})

    rp.read_preview_tool(start=100, count=500, callback=cb)
    assert seen == {"start": 100, "count": 500}

    # Floors mirror read_terminal: start >= 0, count >= 1.
    seen.clear()
    rp.read_preview_tool(start=-5, count=0, callback=cb)
    assert seen == {"start": 0, "count": 1}

    result = json.loads(rp.read_preview_tool(start="lots", callback=cb))
    assert "integers" in result["error"]


def test_callback_failure_is_reported():
    def _boom(**_kwargs):
        raise RuntimeError("renderer went away")

    result = json.loads(rp.read_preview_tool(callback=_boom))
    assert "renderer went away" in result["error"]


def test_empty_answer_names_both_cases_and_the_remedy():
    """Nothing-open and bridge-timeout arrive as the same empty answer; the
    error must tell them apart (open a page vs update an older app, #94272)."""
    result = json.loads(rp.read_preview_tool(callback=lambda **_: ""))

    assert "open one with desktop_preview" in result["error"]
    assert "timed out" in result["error"]
    assert "older than this backend" in result["error"]


def test_a_selected_part_of_a_vault_password_is_dropped(monkeypatch):
    """Redaction masks the whole value only; half of it, selected or cut at the screen edge, got through."""
    monkeypatch.setattr("agent.redact.redact_registered_vault_values", lambda text: text.replace("hunter2-made-up", "[masked]"))

    def read(**fields):
        page = {"text": "Your password: hunter2-made-up. Keep it.", **fields}
        return json.loads(rp.read_preview_tool(callback=lambda **_: json.dumps(page)))

    assert "hunter" not in json.dumps(read(selected_text="hunter2", visible_text="password: hunter2-m"))
    assert read(selected_text="Keep it.")["selected_text"] == "Keep it."
