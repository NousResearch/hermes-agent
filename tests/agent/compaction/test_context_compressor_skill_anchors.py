"""Hypothesis property tests for skill anchors, verbatim quotes, and recovery footer (zero mocks)."""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from agent.compaction.context_compressor_skill_anchors import (
    _build_anchor_index,
    _build_recovery_footer,
    _collect_protected_skill_names,
    _reinject_pruned_skill_markers,
    _synthetic_user_row,
)
from agent.compaction.context_compressor_tool_summaries import _skill_pruned_marker


@given(
    summary=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789 \n#.-", min_size=0, max_size=200),
    skills=st.lists(
        st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", min_size=1, max_size=20),
        min_size=0,
        max_size=6,
        unique=True,
    ),
)
def test_reinject_pruned_skill_markers_is_idempotent_and_complete(summary: str, skills: list[str]):
    once = _reinject_pruned_skill_markers(summary, skills)
    for name in skills:
        assert _skill_pruned_marker(name) in once
    twice = _reinject_pruned_skill_markers(once, skills)
    assert twice == once


@given(
    session_id=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", min_size=1, max_size=32),
    region_len=st.integers(min_value=1, max_value=10_000),
)
def test_recovery_footer_contains_session_id_and_count(session_id: str, region_len: int):
    footer = _build_recovery_footer(session_id, region_len)
    assert session_id in footer
    assert str(region_len) in footer
    assert _build_recovery_footer("", region_len) == ""


@given(
    prefix=st.sampled_from(["[System:", "[CONTEXT", "[PRIOR CONTEXT", "[OUT-OF-BAND", "Cronjob Response:"]),
    body=st.text(max_size=60),
)
def test_synthetic_user_row_recognizes_known_scaffolding_prefixes(prefix: str, body: str):
    assert _synthetic_user_row(f"{prefix} {body}") is True
    assert _synthetic_user_row("   ") is True


@given(
    skill=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", min_size=2, max_size=20),
)
def test_collect_protected_skill_names_protects_recent_skill_view(skill: str):
    msgs = [
        {"role": "user", "content": "start"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "function": {"name": "skill_view", "arguments": f'{{"name": "{skill}"}}'}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "skill body"},
    ]
    protected = _collect_protected_skill_names(msgs, prune_boundary=len(msgs))
    assert skill.lower() in protected


def test_build_anchor_index_returns_str():
    out = _build_anchor_index([{"role": "user", "content": "See PR #176781 and /tmp/foo.py"}])
    assert isinstance(out, str)
