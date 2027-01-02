"""Regression tests for the five remaining silent-truncation surfaces from #175108."""

from __future__ import annotations

import json
from unittest.mock import patch

from agent.side_question import _PER_MESSAGE_CHAR_CAP, render_history_for_side_question
from agent.subagent_lifecycle import _MAX_RESULT_CHARS, _clip
from gateway.hosted_room_router import router_prompt
from gateway.session_shell import _clip_tail_marked
from tools.discord_tool import _list_pins


def test_hosted_room_router_marks_truncated_notes_roles_and_message():
    prompt = router_prompt(
        room_name="ops",
        purpose="triage",
        notes="N" * 3000,
        roster=[{"handle": "a", "name": "Alice", "description": "R" * 500}],
        recent=[],
        message="M" * 25000,
    )
    assert prompt.count("[truncated:") == 3
    for line in prompt.splitlines():
        if line.startswith("Notes: "):
            assert len(line.removeprefix("Notes: ")) <= 2000
        elif line.startswith("- @a"):
            role = line.split(": ", 1)[1]
            assert len(role) <= 300
        elif line.startswith("  M"):
            assert len(line.removeprefix("  ")) <= 20000


def test_side_question_fallback_transcript_marks_per_message_truncation():
    long_msg = "BEGIN " + ("x" * (_PER_MESSAGE_CHAR_CAP + 500))
    out = render_history_for_side_question([{"role": "user", "content": long_msg}], char_budget=10_000)
    assert out.startswith("USER: BEGIN ")
    assert "[truncated:" in out
    assert len(out.removeprefix("USER: ")) <= _PER_MESSAGE_CHAR_CAP


def test_session_shell_clip_tail_marked_preserves_newest_and_bounds_length():
    big = "OLD_HEADER\n" + ("mid\n" * 2000) + "FINAL_RESULT"
    clipped = _clip_tail_marked(big, 4000)
    assert len(clipped) <= 4000
    assert clipped.startswith("[truncated:")
    assert "leading chars omitted]" in clipped
    assert clipped.endswith("FINAL_RESULT")
    assert _clip_tail_marked("short", 4000) == "short"


def test_discord_list_pins_returns_full_message_content():
    long_pin = "PIN_START " + ("y" * 600) + " PIN_END"
    fake_pins = [
        {"id": "123456789012345678", "content": long_pin, "author": {"username": "andy"}, "timestamp": "2026-12-23T00:00:00Z"}
    ]
    with patch("tools.discord_tool._discord_request", return_value=fake_pins):
        raw = _list_pins("tok", "987654321098765432")
    parsed = json.loads(raw)
    assert parsed["pinned_messages"][0]["content"] == long_pin


def test_subagent_lifecycle_clip_emits_truncation_notice_within_cap():
    assert _clip(None) is None
    assert _clip("small") == "small"
    big = "HEAD " + ("z" * (_MAX_RESULT_CHARS + 1000))
    clipped = _clip(big)
    assert clipped is not None
    assert len(clipped) <= _MAX_RESULT_CHARS
    assert clipped.startswith("HEAD ")
    assert f"/{len(big)} chars]" in clipped
    assert "[truncated:" in clipped
