"""Regression and contract tests for synthetic user-row provenance (AGT-10, #164202).

Verifies that runtime nudges (bare, gateway-timestamped incl. Windows spaced/dotted zones,
or explicit producer-declared notices) are excluded consistently across session_rules.turns,
ContextCompressor, verbatim user quotes, task snapshots, fallback anchors, and user-role
scaffolding, while genuine user requests (including Desktop hidden goal controls,
presentation="user" internal_notification requests, unwrapped legacy hidden summary carriers,
and user follow-ups merged after a runtime notice) are preserved.
"""

from __future__ import annotations

import pytest
from hypothesis import given, strategies as st

from agent.context_compressor import (
    ContextCompressor,
    MAX_ITERATIONS_SUMMARY_REQUEST,
    _build_verbatim_user_section,
    _synthetic_user_row,
)
from agent.conversation_compression import _is_real_user_message
from agent.conversation_compression_scaffolding import is_user_role_scaffolding
from gateway.message_timestamps import render_user_content_with_timestamp
from session_rules.display_kinds import (
    INTERNAL_NOTIFICATION_DISPLAY_KIND,
    NOTICE_PRESENTATION,
    PRESENTATION_KEY,
    USER_PRESENTATION,
)
from session_rules.turns import (
    LEGACY_SUMMARY_PREFIX,
    MERGED_TURN_PREFIX,
    MERGED_TURN_SPANS,
    TODO_INJECTION_HEADER,
    _MERGED_PRIOR_CONTEXT_HEADER,
    _MERGED_SUMMARY_DELIMITER,
    _is_synthetic_compression_user_turn,
    _merge_consecutive_users,
    _strip_context_summary_handoff_message,
    is_runtime_user_text,
)

_HUMAN_TS = "[Sat 2026-12-05 01:26:54 CST] "
_ISO_TS = "[2026-12-05T01:26:54+0100] "
_WIN_SPACED_TS = "[Sat 2026-12-05 01:26:54 Pacific Standard Time] "
_WIN_DOTTED_TS = "[Sat 2026-12-05 01:26:54 W. Europe Standard Time] "


@pytest.mark.parametrize(
    "row",
    [
        {"role": "user", "content": MAX_ITERATIONS_SUMMARY_REQUEST},
        {"role": "user", "content": _HUMAN_TS + MAX_ITERATIONS_SUMMARY_REQUEST},
        {"role": "user", "content": _ISO_TS + MAX_ITERATIONS_SUMMARY_REQUEST},
        {"role": "user", "content": _WIN_SPACED_TS + MAX_ITERATIONS_SUMMARY_REQUEST},
        {"role": "user", "content": _WIN_DOTTED_TS + MAX_ITERATIONS_SUMMARY_REQUEST},
        {"role": "user", "content": _HUMAN_TS + "[IMPORTANT: Background process proc_1 exited with code 0]"},
        {"role": "user", "content": _WIN_SPACED_TS + "[IMPORTANT: Background process proc_1 exited with code 0]"},
        {"role": "user", "content": _ISO_TS + TODO_INJECTION_HEADER + "\n- task a"},
        {
            "role": "user",
            "content": "heartbeat liveness wake",
            "display_kind": "hidden",
            "display_metadata": {PRESENTATION_KEY: NOTICE_PRESENTATION},
        },
        {
            "role": "user",
            "content": "internal notice",
            "display_kind": INTERNAL_NOTIFICATION_DISPLAY_KIND,
            "display_metadata": {PRESENTATION_KEY: NOTICE_PRESENTATION},
        },
        {
            "role": "user",
            "content": "undeclared internal notice",
            "display_kind": INTERNAL_NOTIFICATION_DISPLAY_KIND,
        },
    ],
)
def test_synthetic_user_rows_excluded_consistently(row):
    assert _is_synthetic_compression_user_turn(row) is True
    assert ContextCompressor._is_synthetic_compression_user_turn(row) is True
    assert _build_verbatim_user_section([row]) == ""


@pytest.mark.parametrize(
    "text",
    [
        MAX_ITERATIONS_SUMMARY_REQUEST,
        _HUMAN_TS + MAX_ITERATIONS_SUMMARY_REQUEST,
        _ISO_TS + MAX_ITERATIONS_SUMMARY_REQUEST,
        _WIN_SPACED_TS + MAX_ITERATIONS_SUMMARY_REQUEST,
        _WIN_DOTTED_TS + MAX_ITERATIONS_SUMMARY_REQUEST,
        _HUMAN_TS + "[IMPORTANT: Background process proc_1 exited with code 0]",
        _WIN_DOTTED_TS + "[IMPORTANT: Background process proc_1 exited with code 0]",
        _ISO_TS + TODO_INJECTION_HEADER + "\n- task a",
    ],
)
def test_synthetic_user_row_and_scaffolding_match_owner_for_timestamped_nudges(text):
    assert _synthetic_user_row(text) is True
    assert is_user_role_scaffolding({"role": "user", "content": text}) is True


def test_windows_timezone_prefix_is_not_double_stamped_on_rerender():
    """Case windows-notice-zone: re-rendering a Windows-zone timestamped row adds no second stamp."""
    rendered = render_user_content_with_timestamp(_WIN_SPACED_TS + "deploy status")
    assert rendered.count("[") == 1
    rendered_dot = render_user_content_with_timestamp(_WIN_DOTTED_TS + "deploy status")
    assert rendered_dot.count("[") == 1


def test_hidden_desktop_goal_control_is_preserved_as_real_user():
    """Case hidden-desktop-goal: display_kind='hidden' without notice provenance stays a real user turn."""
    row = {
        "role": "user",
        "content": "Continue goal: finish the migration and run targeted tests",
        "display_kind": "hidden",
    }
    assert _is_synthetic_compression_user_turn(row) is False
    assert ContextCompressor._is_synthetic_compression_user_turn(row) is False
    assert _is_real_user_message(row) is True
    assert ContextCompressor._transcript_has_real_user_turn([row]) is True
    section = _build_verbatim_user_section([row])
    assert "Continue goal: finish the migration" in section
    snapshot = ContextCompressor._latest_user_task_snapshot([row])
    assert snapshot is not None and "Continue goal: finish the migration" in snapshot
    anchors = ContextCompressor(model="m")._fallback_anchors([row])
    assert any("Continue goal: finish the migration" in ask for ask in anchors["user_asks"])


def test_internal_notification_with_user_presentation_is_preserved():
    """Case notification-real-request: API/peer/plugin requests declaring presentation='user' survive."""
    older = {"role": "user", "content": "Ship the release"}
    api_prompt = {
        "role": "user",
        "content": "Cancel the release immediately",
        "display_kind": INTERNAL_NOTIFICATION_DISPLAY_KIND,
        "display_metadata": {PRESENTATION_KEY: USER_PRESENTATION},
    }
    assert _is_synthetic_compression_user_turn(api_prompt) is False
    assert _is_real_user_message(api_prompt) is True
    section = _build_verbatim_user_section([older, api_prompt])
    assert "Cancel the release immediately" in section
    snapshot = ContextCompressor._latest_user_task_snapshot([older, api_prompt])
    assert snapshot is not None and "Cancel the release immediately" in snapshot
    anchors = ContextCompressor(model="m")._fallback_anchors([older, api_prompt])
    assert any("Cancel the release immediately" in ask for ask in anchors["user_asks"])


def test_legacy_hidden_summary_carrier_retains_unwrapped_user_quote():
    """Case legacy-hidden-quotes: unwrapping a legacy hidden summary carrier keeps the user quote only."""
    carrier = {
        "role": "user",
        "display_kind": "hidden",
        "content": (
            f"{_MERGED_PRIOR_CONTEXT_HEADER}\n"
            "Fix the billing webhook retry bug\n\n"
            f"{_MERGED_SUMMARY_DELIMITER}\n\n"
            f"{LEGACY_SUMMARY_PREFIX}\nOlder summary body"
        ),
    }
    unwrapped = _strip_context_summary_handoff_message(carrier)
    assert unwrapped is not None
    assert unwrapped.get("display_kind") != "hidden"
    assert _is_synthetic_compression_user_turn(unwrapped) is False
    # Both unwrapped and raw carrier produce the genuine user quote without summary machinery.
    for candidate in (unwrapped, carrier):
        section = _build_verbatim_user_section([candidate])
        assert "Fix the billing webhook retry bug" in section
        assert LEGACY_SUMMARY_PREFIX not in section


def test_joined_timestamped_notice_and_followup_retains_only_genuine_followup():
    """Case joined-notice-followup: consecutive-user repair merging a notice + user follow-up keeps only the follow-up."""
    notice = _HUMAN_TS + "[IMPORTANT: Background process proc_9 exited with code 0]"
    followup = "Please apply the schema patch now"
    joined_spans = {
        "role": "user",
        "content": f"{notice}\n\n{followup}",
        MERGED_TURN_SPANS: [["uid-notice", len(notice)], ["uid-user", len(followup)]],
    }
    joined_prefix = {
        "role": "user",
        "content": f"{notice}\n\n{followup}",
        MERGED_TURN_PREFIX: notice,
    }
    for row in (joined_spans, joined_prefix):
        original_content = row["content"]
        assert _is_synthetic_compression_user_turn(row) is False
        assert is_user_role_scaffolding(row) is False
        assert _is_real_user_message(row) is True
        section = _build_verbatim_user_section([row])
        assert followup in section
        assert "Background process proc_9" not in section
        snapshot = ContextCompressor._latest_user_task_snapshot([row])
        assert snapshot is not None and followup in snapshot
        assert "Background process proc_9" not in snapshot
        anchors = ContextCompressor(model="m")._fallback_anchors([row])
        assert any(followup in ask for ask in anchors["user_asks"])
        assert all("Background process proc_9" not in ask for ask in anchors["user_asks"])
        # Read-only projection: replayed row content is never mutated.
        assert row["content"] == original_content


@pytest.mark.parametrize(
    "text",
    [
        f'Why did you say "{MAX_ITERATIONS_SUMMARY_REQUEST}"? Explain.',
        f"{MAX_ITERATIONS_SUMMARY_REQUEST} — and also rename the project",
        f"{_ISO_TS}deploy log line: please fix the migration",
        f"{_HUMAN_TS}please rename the project to hermes",
        f"{_WIN_SPACED_TS}please rename the project to hermes",
    ],
)
def test_genuine_user_text_is_never_classified_synthetic(text):
    row = {"role": "user", "content": text}
    assert _is_synthetic_compression_user_turn(row) is False
    assert ContextCompressor._is_synthetic_compression_user_turn(row) is False
    assert _synthetic_user_row(text) is False
    assert is_user_role_scaffolding(row) is False
    section = _build_verbatim_user_section([row])
    assert text in section


def test_latest_user_task_snapshot_ignores_timestamped_max_iterations_nudge():
    turns = [
        {"role": "user", "content": "Refactor the auth middleware to support key rotation"},
        {"role": "assistant", "content": "Working on it..."},
        {"role": "user", "content": _HUMAN_TS + MAX_ITERATIONS_SUMMARY_REQUEST},
    ]
    snapshot = ContextCompressor._latest_user_task_snapshot(turns)
    assert snapshot is not None
    assert "Refactor the auth middleware" in snapshot
    assert MAX_ITERATIONS_SUMMARY_REQUEST not in snapshot


def test_real_consecutive_user_merge_preserves_followup_without_notice():
    """Production _merge_consecutive_users joining notice + user keeps only the follow-up."""
    notice = _WIN_SPACED_TS + "[IMPORTANT: Background process proc_42 exited with code 0]"
    followup = "Deploy the staging migration next"
    merged, count = _merge_consecutive_users([
        {"role": "user", "content": notice, "message_uid": "u-notice"},
        {"role": "user", "content": followup, "message_uid": "u-user"},
    ])
    assert count == 1 and len(merged) == 1
    row = merged[0]
    assert _is_synthetic_compression_user_turn(row) is False
    assert is_user_role_scaffolding(row) is False
    section = _build_verbatim_user_section([row])
    assert followup in section
    assert "Background process proc_42" not in section
    snapshot = ContextCompressor._latest_user_task_snapshot([row])
    assert snapshot is not None and followup in snapshot
    assert "Background process proc_42" not in snapshot


@pytest.mark.parametrize(
    "runtime_text",
    [
        "[System: The active model for this chat has changed to anthropic/claude-opus-5-5]",
        "Cronjob Response: nightly backup succeeded",
        "[System note: the language server reported problems in files you edited this turn, after those tool results had returned. Fix them if they are real, then give your final answer.]\n\nfoo.py:1 error",
    ],
)
def test_runtime_markers_excluded_across_owner_quotes_and_snapshot(runtime_text):
    turns = [
        {"role": "user", "content": "Audit the retry backoff"},
        {"role": "assistant", "content": "Checking..."},
        {"role": "user", "content": _HUMAN_TS + runtime_text},
    ]
    assert is_runtime_user_text(_HUMAN_TS + runtime_text) is True
    assert _is_synthetic_compression_user_turn(turns[-1]) is True
    assert is_user_role_scaffolding(turns[-1]) is True
    assert _build_verbatim_user_section([turns[-1]]) == ""
    snapshot = ContextCompressor._latest_user_task_snapshot(turns)
    assert snapshot is not None and "Audit the retry backoff" in snapshot
    assert runtime_text[:20] not in snapshot


def test_async_delegation_row_skipped_by_task_snapshot_but_not_runtime_text():
    """Async delegation rows must stay verbatim (not runtime text) yet not hijack task snapshot."""
    async_row = {"role": "user", "content": "[ASYNC DELEGATION COMPLETED] child finished"}
    assert is_runtime_user_text(async_row["content"]) is False
    turns = [
        {"role": "user", "content": "Review the release checklist"},
        {"role": "assistant", "content": "Delegated."},
        async_row,
    ]
    snapshot = ContextCompressor._latest_user_task_snapshot(turns)
    assert snapshot is not None and "Review the release checklist" in snapshot
    assert "ASYNC DELEGATION" not in snapshot


@given(
    ts=st.sampled_from(["", _HUMAN_TS, _ISO_TS, _WIN_SPACED_TS, _WIN_DOTTED_TS, _HUMAN_TS + _ISO_TS]),
    body=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd"), whitelist_characters=" .,_-?"),
        min_size=5,
        max_size=80,
    ).filter(lambda s: s.strip() != ""),
)
def test_property_timestamped_plain_user_text_stays_real(ts, body):
    text = f"{ts}please help with {body.strip()}"
    row = {"role": "user", "content": text}
    assert _is_synthetic_compression_user_turn(row) is False
    assert _synthetic_user_row(text) is False
