"""Regression tests for Vertex Gemini-4 native vision metadata and cua-driver input/cursor fixes."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

from agent.image_routing import decide_image_input_mode
from agent.models_dev import get_model_capabilities
from providers import get_provider_profile
from tools.computer_use.cua_backend import CuaDriverBackend
from tools.computer_use.cua_backend_parse import _parse_key_combo
from tools.vision_tools import _supports_media_in_tool_results


def test_vertex_profile_and_gemini4_declare_vision_support():
    profile = get_provider_profile("vertex")
    assert profile is not None
    assert profile.supports_vision is True
    assert profile.models_dev_id == "google-vertex"

    for prov in ("vertex", "google-vertex", "google"):
        for slug in (
            "gemini-4-hydrogen",
            "gemini-4-neon",
            "gemini-4-carbon",
            "gemini-4-argon",
            "gemini-helium",
            "gemini-4-helium",
            "google/gemini-4-carbon",
            "google/gemini-helium",
        ):
            caps = get_model_capabilities(prov, slug)
            assert caps is not None
            assert caps.supports_vision is True

    assert decide_image_input_mode("vertex", "google/gemini-helium", {}) == "native"
    assert decide_image_input_mode("vertex", "google/gemini-4-carbon", {}) == "native"
    fake_registry = {
        "google": {"models": {"gemini-helium": {"modalities": {"input": ["text", "image"], "output": ["text"]}}}},
        "google-vertex": {"models": {"gemini-2.5-flash": {"modalities": {"input": ["text", "image"], "output": ["text"]}}}},
    }
    with patch("agent.models_dev.fetch_models_dev", return_value=fake_registry):
        assert decide_image_input_mode("vertex", "google/gemini-helium", {}) == "native"
    assert _supports_media_in_tool_results("vertex", "google/gemini-4-carbon") is True
    assert _supports_media_in_tool_results("vertex", "google/gemini-helium") is True
    assert _supports_media_in_tool_results("google", "gemini-4-hydrogen") is True
    assert _supports_media_in_tool_results("google", "gemini-helium") is True


def test_parse_key_combo_handles_plus_minus_and_zoom_chords():
    assert _parse_key_combo("+") == ("+", [])
    assert _parse_key_combo("-") == ("-", [])
    assert _parse_key_combo("cmd++") == ("+", ["cmd"])
    assert _parse_key_combo("cmd+-") == ("-", ["cmd"])
    assert _parse_key_combo("ctrl--") == ("-", ["ctrl"])
    assert _parse_key_combo("cmd+shift++") == ("+", ["cmd", "shift"])


def test_bare_symbol_keys_route_to_type_text_while_chords_use_hotkey():
    calls: list[tuple[str, dict[str, Any]]] = []
    backend = CuaDriverBackend()
    backend._active_pid = 101
    backend._active_window_id = 202
    backend._session._started = True
    backend._session._tool_schemas = {
        "type_text": {"properties": {"text": {"type": "string"}, "window_id": {"type": "integer"}, "session": {"type": "string"}}},
        "press_key": {"properties": {"key": {"type": "string"}, "window_id": {"type": "integer"}, "session": {"type": "string"}}},
        "hotkey": {"properties": {"keys": {"type": "array"}, "window_id": {"type": "integer"}, "session": {"type": "string"}}},
    }

    def fake_call_tool(name: str, args: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        calls.append((name, dict(args)))
        return {"data": "ok", "images": [], "structuredContent": {"ok": True}, "isError": False}

    backend._session.call_tool = fake_call_tool

    assert backend.key("+").ok is True
    assert calls[-1][0] == "type_text" and calls[-1][1]["text"] == "+"

    assert backend.key("*").ok is True
    assert calls[-1][0] == "type_text" and calls[-1][1]["text"] == "*"

    assert backend.key("cmd++").ok is True
    assert calls[-1][0] == "hotkey" and calls[-1][1]["keys"] == ["cmd", "+"]

    # Unrecognized modifier prefixes (win/meta/super) must NOT fall into type_text and insert stray symbols
    for unlisted_combo, expected_key in (("win+.", "."), ("meta+/", "/"), ("win++", "+")):
        backend.key(unlisted_combo)
        assert calls[-1][0] == "press_key" and calls[-1][1]["key"] == expected_key


def test_set_agent_cursor_enabled_omits_cursor_id_when_strict_schema_lacks_it():
    calls: list[tuple[str, dict[str, Any]]] = []
    backend = CuaDriverBackend()
    backend._session._started = True
    backend._session._capabilities = {"set_agent_cursor_enabled": set()}
    backend._session._tool_schemas = {
        "set_agent_cursor_enabled": {
            "type": "object",
            "properties": {"enabled": {"type": "boolean"}, "session": {"type": "string"}},
            "additionalProperties": False,
        }
    }

    def fake_call_tool(name: str, args: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        calls.append((name, dict(args)))
        return {"data": "ok", "images": [], "structuredContent": {"ok": True}, "isError": False}

    backend._session.call_tool = fake_call_tool

    res = backend.set_agent_cursor_enabled(False, cursor_id="hermes-123")
    assert res.ok is True
    assert calls == [("set_agent_cursor_enabled", {"enabled": False, "session": backend._session_id})]

    # Older driver advertising cursor_id still receives it
    backend._session._tool_schemas["set_agent_cursor_enabled"]["properties"]["cursor_id"] = {"type": "string"}
    calls.clear()
    backend.set_agent_cursor_enabled(False, cursor_id="hermes-123")
    assert calls[0][1]["cursor_id"] == "hermes-123"
