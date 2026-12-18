"""CommandCode-Session-Id rides on every CommandCode request across all transports (#172231)."""

from __future__ import annotations

import pytest

from agent.opencode_affinity import (
    COMMANDCODE_SESSION_HEADER,
    commandcode_session_headers,
    is_commandcode_target,
    merge_session_affinity_headers,
)


@pytest.mark.parametrize(
    "provider, base_url",
    [
        ("commandcode", "https://api.commandcode.ai/provider/v1"),
        ("commandcode-chat", "https://api.commandcode.ai/provider/v1"),
        ("commandcode-anthropic", "https://api.commandcode.ai/provider/v1"),
        ("commandcode-claude", "https://api.commandcode.ai/provider/v1"),
        ("commandcode", None),
        ("custom", "https://api.commandcode.ai/provider/v1"),
        ("custom", "https://api.commandcode.ai/inference/v1"),
    ],
)
def test_commandcode_target_detection_and_stable_header(provider, base_url):
    assert is_commandcode_target(provider, base_url)
    first = commandcode_session_headers(provider, base_url, session_id="sess-cc-1")
    second = commandcode_session_headers(provider, base_url, session_id="sess-cc-1")
    assert first == second == {COMMANDCODE_SESSION_HEADER: "sess-cc-1"}


@pytest.mark.parametrize(
    "provider, base_url",
    [
        ("openrouter", "https://openrouter.ai/api/v1"),
        ("anthropic", "https://api.anthropic.com"),
        ("openai-api", "https://api.openai.com/v1"),
        ("custom", "https://evil.example.com/api.commandcode.ai/provider/v1"),
        ("custom", "https://notcommandcode.ai/provider/v1"),
    ],
)
def test_unrelated_and_spoofed_targets_do_not_receive_commandcode_header(provider, base_url):
    assert not is_commandcode_target(provider, base_url)
    assert commandcode_session_headers(provider, base_url, session_id="sess-cc-1") == {}


def test_stateless_oneshot_falls_back_to_ephemeral_session_id(monkeypatch):
    monkeypatch.setattr("agent.opencode_affinity.resolve_affinity_key", lambda _sid=None: "")
    headers = commandcode_session_headers(
        "commandcode", "https://api.commandcode.ai/provider/v1", session_id=None
    )
    val = headers[COMMANDCODE_SESSION_HEADER]
    assert val.startswith("oneshot-")
    assert len(val) <= 256
    assert all(0x20 <= ord(ch) <= 0x7E for ch in val)


def test_session_id_is_sanitized_to_printable_ascii_and_capped_at_256(monkeypatch):
    raw = "sess-\n\t-αβγ-" + ("a" * 300)
    monkeypatch.setattr("agent.opencode_affinity.resolve_affinity_key", lambda _sid=None: raw)
    headers = commandcode_session_headers(
        "commandcode-anthropic", "https://api.commandcode.ai/provider/v1", session_id=raw
    )
    val = headers[COMMANDCODE_SESSION_HEADER]
    assert len(val) == 256
    assert all(0x20 <= ord(ch) <= 0x7E for ch in val)


def test_merge_session_affinity_headers_injects_and_respects_caller_override():
    kwargs = merge_session_affinity_headers(
        {"model": "deepseek/deepseek-v4-flash"},
        "commandcode",
        "https://api.commandcode.ai/provider/v1",
        "sess-cc-42",
    )
    assert kwargs["extra_headers"][COMMANDCODE_SESSION_HEADER] == "sess-cc-42"

    # Caller-provided header (even with different casing) must win without duplicating.
    preserved = merge_session_affinity_headers(
        {"extra_headers": {"commandcode-session-id": "caller-pinned-id"}},
        "commandcode-anthropic",
        "https://api.commandcode.ai/provider/v1",
        "sess-cc-42",
    )
    assert preserved["extra_headers"] == {"commandcode-session-id": "caller-pinned-id"}
