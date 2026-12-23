"""Regression and contract tests for synthetic user-row provenance (AGT-10, #164202).

Verifies that runtime nudges (bare, gateway-timestamped, or hidden/machinery display_kind)
are classified identically by session_rules.turns, ContextCompressor, verbatim user quotes,
and user-role scaffolding, while genuine user text (including literal quotes of nudges or
timestamped real prompts) stays real.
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
from agent.conversation_compression_scaffolding import is_user_role_scaffolding
from session_rules.turns import (
    TODO_INJECTION_HEADER,
    _is_synthetic_compression_user_turn,
)

_HUMAN_TS = "[Sat 2026-12-05 01:26:54 CST] "
_ISO_TS = "[2026-12-05T01:26:54+0100] "


@pytest.mark.parametrize(
    "row",
    [
        {"role": "user", "content": MAX_ITERATIONS_SUMMARY_REQUEST},
        {"role": "user", "content": _HUMAN_TS + MAX_ITERATIONS_SUMMARY_REQUEST},
        {"role": "user", "content": _ISO_TS + MAX_ITERATIONS_SUMMARY_REQUEST},
        {"role": "user", "content": _HUMAN_TS + "[IMPORTANT: Background process proc_1 exited with code 0]"},
        {"role": "user", "content": _ISO_TS + TODO_INJECTION_HEADER + "\n- task a"},
        {"role": "user", "content": "internal heartbeat prompt", "display_kind": "hidden"},
        {"role": "user", "content": "internal notice", "display_kind": "internal_notification"},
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
        _HUMAN_TS + "[IMPORTANT: Background process proc_1 exited with code 0]",
        _ISO_TS + TODO_INJECTION_HEADER + "\n- task a",
    ],
)
def test_synthetic_user_row_and_scaffolding_match_owner_for_timestamped_nudges(text):
    assert _synthetic_user_row(text) is True
    assert is_user_role_scaffolding({"role": "user", "content": text}) is True


@pytest.mark.parametrize(
    "text",
    [
        f'Why did you say "{MAX_ITERATIONS_SUMMARY_REQUEST}"? Explain.',
        f"{MAX_ITERATIONS_SUMMARY_REQUEST} — and also rename the project",
        f"{_ISO_TS}deploy log line: please fix the migration",
        f"{_HUMAN_TS}please rename the project to hermes",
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
    assert "Refactor the auth middleware" in snapshot
    assert MAX_ITERATIONS_SUMMARY_REQUEST not in snapshot


@given(
    ts=st.sampled_from(["", _HUMAN_TS, _ISO_TS, _HUMAN_TS + _ISO_TS]),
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
