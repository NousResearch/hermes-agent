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

from agent.completion_notices.rendering import HEARTBEAT_DISPLAY_KIND, format_process_notification
from agent.context_compressor import (
    ContextCompressor,
    MAX_ITERATIONS_SUMMARY_REQUEST,
    _build_verbatim_user_section,
    _synthetic_user_row,
)
from agent.conversation_compression import _is_real_user_message
from agent.compaction.conversation_compression_scaffolding import is_user_role_scaffolding
from gateway.message_timestamps import render_user_content_with_timestamp
from session_rules.display_kinds import (
    INTERNAL_NOTIFICATION_DISPLAY_KIND,
    NOTICE_PRESENTATION,
    PRESENTATION_KEY,
    USER_PRESENTATION,
    declare_user_presentation,
    notice_presentation,
)
from session_rules.machinery_kind import PLUGIN_NOTICE_METADATA_KEY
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
    repair_message_sequence,
    user_originated_turn_view,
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


@pytest.mark.parametrize("notice", [
    {"content": "[IMPORTANT: Background process proc_9 exited with code 1] build failed"},
    {"content": "delegated build failed", "display_metadata": notice_presentation()},
])
def test_fallback_keeps_results_as_internal_context_not_requests(notice):
    compressor = ContextCompressor(model="m")
    rows = [{"role": "user", "content": "run tests"}, {"role": "user", **notice}]
    anchors = compressor._fallback_anchors(rows)
    assert anchors["user_asks"] == ["run tests"]
    result = "INTERNAL CONTEXT: " + notice["content"]
    assert anchors["last_dropped_turns"] == ["USER: run tests", result]
    assert result in compressor._build_static_fallback_summary(rows)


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


@pytest.mark.parametrize("notice_first", [True, False], ids=["notice_then_human", "human_then_notice"])
def test_a_hidden_plugin_notice_is_never_the_persons_words(notice_first):
    """Case hidden-plugin-notice: the marker, not ``hidden``, makes the row a notice for compaction."""
    notice = {"role": "user", "content": "watcher stopped: job_marker", "display_kind": "hidden",
              "display_metadata": {PLUGIN_NOTICE_METADATA_KEY: True}}
    human = {"role": "user", "content": "human_followup"}
    rows = [notice, human] if notice_first else [human, notice]
    assert [_is_real_user_message(row) for row in (notice, human)] == [False, True]
    assert is_user_role_scaffolding(notice) is True
    asks = ContextCompressor(model="m")._fallback_anchors(rows)["user_asks"]
    assert asks == ["human_followup"]
    for result in (_build_verbatim_user_section(rows), ContextCompressor._latest_user_task_snapshot(rows)):
        assert result and "human_followup" in result and "job_marker" not in result


def test_a_todo_block_never_unhides_the_plugin_notice_before_it():
    """Folding a todo block drops the survivor's display kind, so a hidden notice takes none."""
    notice = {"role": "user", "content": "watcher stopped", "display_kind": "hidden",
              "display_metadata": {PLUGIN_NOTICE_METADATA_KEY: True}}
    todo = {"role": "user", "content": TODO_INJECTION_HEADER + "\n- task a", "_todo_snapshot_synthetic": True}
    rows, merged_count = _merge_consecutive_users([notice.copy(), todo.copy()])
    assert merged_count == 0 and rows == [notice, todo]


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
    """Production _merge_consecutive_users keeps legacy notices separate from the follow-up."""
    notice = _WIN_SPACED_TS + "[IMPORTANT: Background process proc_42 exited with code 0]"
    followup = "Deploy the staging migration next"
    merged, count = _merge_consecutive_users([
        {"role": "user", "content": notice, "message_uid": "u-notice"},
        {"role": "user", "content": followup, "message_uid": "u-user"},
    ])
    assert count == 0 and len(merged) == 2
    row = merged[1]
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
    compressor = ContextCompressor(model="m")
    anchors = compressor._fallback_anchors(turns)
    assert anchors["user_asks"] == ["Review the release checklist"]
    assert anchors["last_dropped_turns"][-1] == "INTERNAL CONTEXT: " + async_row["content"]
    literal = dict(async_row, display_metadata=declare_user_presentation(None, None))
    assert compressor._fallback_anchors([literal])["user_asks"] == [async_row["content"]]
    joined = {"role": "user", MERGED_TURN_PREFIX: async_row["content"],
              "content": async_row["content"] + "\n\nnow deploy it"}
    assert compressor._fallback_anchors([joined])["user_asks"] == ["now deploy it"]
    assert "now deploy it" in (compressor._latest_user_task_snapshot([joined]) or "")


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


@given(
    notice_kind=st.sampled_from([INTERNAL_NOTIFICATION_DISPLAY_KIND, "hidden"]),
    order=st.sampled_from(["notice_then_human", "human_then_notice", "notice_then_notice"]),
    tz=st.sampled_from(["", _HUMAN_TS, _WIN_SPACED_TS, _WIN_DOTTED_TS]),
    followup=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd"), whitelist_characters=" ._-"),
        min_size=6,
        max_size=50,
    ).filter(lambda s: s.strip() != ""),
)
def test_property_merged_notice_presentation_and_followup_contract(notice_kind, order, tz, followup):
    """Generated schedule over real _merge_consecutive_users with producer notice_presentation() metadata."""
    clean_followup = f"please ship {followup.strip()}"
    notice_a = {
        "role": "user",
        "content": f"{tz}[IMPORTANT: Background process proc_a exited with code 0]",
        "message_uid": "u-na",
        "display_kind": notice_kind,
        "display_metadata": notice_presentation(),
    }
    notice_b = {
        "role": "user",
        "content": f"{tz}[IMPORTANT: Background process proc_b exited with code 0]",
        "message_uid": "u-nb",
        "display_kind": notice_kind,
        "display_metadata": notice_presentation(),
    }
    human = {"role": "user", "content": clean_followup, "message_uid": "u-human"}
    pair = (
        [notice_a, human] if order == "notice_then_human"
        else [human, notice_a] if order == "human_then_notice"
        else [notice_a, notice_b]
    )
    merged, count = _merge_consecutive_users(pair)
    assert count == 0 and merged == pair
    expect_human = order != "notice_then_notice"
    for row in merged:
        assert _is_synthetic_compression_user_turn(row) is (row is not human)
        assert is_user_role_scaffolding(row) is (row is not human)
        assert _is_real_user_message(row) is (row is human)
    section = _build_verbatim_user_section(merged)
    snapshot = ContextCompressor._latest_user_task_snapshot(merged) or ""
    anchors = ContextCompressor(model="m")._fallback_anchors(merged)["user_asks"]
    if expect_human:
        assert clean_followup in section
        assert clean_followup in snapshot
        assert any(clean_followup in a for a in anchors)
    else:
        assert section == ""
        assert snapshot == ""
        assert anchors == []
    assert "Background process proc_" not in section
    assert "Background process proc_" not in snapshot
    assert all("Background process proc_" not in a for a in anchors)


def test_malformed_merge_markers_cannot_bypass_notice_or_scaffolding_flags():
    """Malformed _merged_turn_spans or _merged_turn_prefix must never override notice provenance or runtime flags."""
    bad_spans_notice = {
        "role": "user",
        "content": "notice body",
        "display_kind": INTERNAL_NOTIFICATION_DISPLAY_KIND,
        "display_metadata": notice_presentation(),
        MERGED_TURN_SPANS: [["u1", 999]],
    }
    bad_prefix_flagged = {
        "role": "user",
        "content": "custom runtime stop nudge",
        "_verification_stop_synthetic": True,
        MERGED_TURN_PREFIX: "nonexistent prefix",
    }
    assert _is_synthetic_compression_user_turn(bad_spans_notice) is True
    assert is_user_role_scaffolding(bad_spans_notice) is True
    assert is_user_role_scaffolding(bad_prefix_flagged) is True


def test_valid_merged_followup_survives_scaffolding_flag_and_carrier_is_never_welded():
    """Valid merged human text survives a scaffolding flag; a legacy carrier is never welded onto an adjacent notice."""
    notice_txt = "[IMPORTANT: Background process proc_7 exited with code 0]"
    followup_txt = "Run the migration verification"
    flagged_merged = {
        "role": "user",
        "content": f"{notice_txt}\n\n{followup_txt}",
        "_todo_snapshot_synthetic": True,
        MERGED_TURN_SPANS: [["u-n", len(notice_txt)], ["u-u", len(followup_txt)]],
    }
    assert _is_synthetic_compression_user_turn(flagged_merged) is False
    assert is_user_role_scaffolding(flagged_merged) is False
    assert followup_txt in _build_verbatim_user_section([flagged_merged])

    carrier = {
        "role": "user",
        "display_kind": "hidden",
        "content": (
            f"{_MERGED_PRIOR_CONTEXT_HEADER}\nFix the billing webhook retry bug\n\n"
            f"{_MERGED_SUMMARY_DELIMITER}\n\n{LEGACY_SUMMARY_PREFIX}\nOlder summary body"
        ),
    }
    notice = {"role": "user", "content": notice_txt, "display_metadata": notice_presentation()}
    repaired, count = _merge_consecutive_users([carrier, notice])
    assert count == 0 and len(repaired) == 2
    assert "Fix the billing webhook retry bug" in _build_verbatim_user_section(repaired)


def test_merged_formatted_heartbeat_origin_never_leaks_in_either_order():
    """Case merged-heartbeat-origin: formatted production heartbeat merged before or after human text never leaks."""
    hb_text = format_process_notification(
        {"type": "heartbeat", "session_id": "process1", "command": "job_marker", "seq": 2, "interval": 60, "elapsed": 10, "output": "status"}
    )
    hb = {"role": "user", "content": hb_text, "display_kind": HEARTBEAT_DISPLAY_KIND, "display_metadata": notice_presentation()}
    human = {"role": "user", "content": "human_followup"}
    for pair in ([hb, human], [human, hb]):
        rows, merged_count = _merge_consecutive_users([r.copy() for r in pair])
        assert merged_count == 0 and rows == pair
        row = rows[pair.index(human)]
        assert _is_synthetic_compression_user_turn(row) is False
        assert is_user_role_scaffolding(row) is False
        quotes = _build_verbatim_user_section(rows)
        snapshot = ContextCompressor._latest_user_task_snapshot(rows) or ""
        anchors = ContextCompressor(model="m")._fallback_anchors(rows)["user_asks"]
        assert "human_followup" in quotes and "job_marker" not in quotes
        assert "human_followup" in snapshot and "job_marker" not in snapshot
        assert any("human_followup" in a for a in anchors) and all("job_marker" not in a for a in anchors)
    # Two consecutive heartbeats remain synthetic with empty quotes.
    hb_only, hb_count = _merge_consecutive_users([hb.copy(), hb.copy()])
    assert hb_count == 0 and all(map(_is_synthetic_compression_user_turn, hb_only))
    assert _build_verbatim_user_section(hb_only) == ""
    # Store-read repair preserves per-constituent provenance on restored in-memory history.
    restored = [hb.copy(), human.copy()]
    repair_message_sequence(None, restored, store_read=True)
    assert restored == [hb, human]
    restored_quotes = _build_verbatim_user_section(restored)
    assert "human_followup" in restored_quotes and "job_marker" not in restored_quotes
    # Store-read repair preserves the notice boundary even for three bare legacy rows.
    bare_three = [
        {"role": "user", "content": "[IMPORTANT: Background process p3 exited with code 0]"},
        {"role": "user", "content": "Deploy staging"},
        {"role": "user", "content": "Then run smoke tests"},
    ]
    repair_message_sequence(None, bare_three, store_read=True)
    assert len(bare_three) == 2
    bare_quotes = _build_verbatim_user_section(bare_three)
    assert "Deploy staging" in bare_quotes and "Then run smoke tests" in bare_quotes
    assert "Background process p3" not in bare_quotes


def test_declared_user_presentation_preserves_runtime_lookalike_text():
    """Case declared-user-runtime-lookalike: explicit declare_user_presentation(None, None) wins over runtime prefix."""
    literal = {
        "role": "user",
        "content": "Cronjob Response: this is a literal example",
        "display_metadata": declare_user_presentation(None, None),
    }
    unlabelled = {"role": "user", "content": "Cronjob Response: this is a literal example"}
    assert _is_synthetic_compression_user_turn(literal) is False
    assert is_user_role_scaffolding(literal) is False
    assert _is_real_user_message(literal) is True
    assert "literal example" in _build_verbatim_user_section([literal])
    assert "literal example" in (ContextCompressor._latest_user_task_snapshot([literal]) or "")
    # Rewind / user_originated_turn_view also preserves declared user requests.
    view = user_originated_turn_view(literal)
    assert view is not None and "literal example" in view["content"]
    # Ambiguous unlabelled legacy row still falls back to runtime classification.
    assert _is_synthetic_compression_user_turn(unlabelled) is True
    assert _build_verbatim_user_section([unlabelled]) == ""
    assert user_originated_turn_view(unlabelled) is None

@pytest.mark.parametrize("notice_first", [True, False])
@pytest.mark.parametrize("replacement", ["edited", "updated request ☃", "Cronjob Response: literal"])
def test_source_boundary_survives_edit_and_sqlite_reload(tmp_path, notice_first, replacement):
    from copy import deepcopy
    from typing import Any
    from types import SimpleNamespace

    from agent.agent_runtime_helpers import drop_thinking_only_and_merge_users
    from agent.compaction.micro_compaction import MicroCompactionMixin
    from agent.session_persistence import SessionPersistenceMixin, _db_flush_row
    from hermes_state import SessionDB

    notice = {"role": "user", "content": "job_marker", "display_kind": HEARTBEAT_DISPLAY_KIND,
              "display_metadata": notice_presentation()}
    prompt = {"role": "user", "content": "prompt", "display_metadata": declare_user_presentation(None, None)}
    rows = [notice, prompt] if notice_first else [prompt, notice]
    agent: Any = SimpleNamespace(_persist_user_message_idx=rows.index(prompt), _persist_user_message_override=replacement)
    expected = [r["content"] if r is notice else replacement for r in rows]
    repair_message_sequence(agent, rows)
    SessionPersistenceMixin._apply_persist_user_message_override(agent, rows)
    assert [r["content"] for r in rows] == expected
    assert MicroCompactionMixin._merge_adjacent_user_turns(agent, deepcopy(rows)) == rows
    db = SessionDB(db_path=str(tmp_path / "state.db"))
    try:
        db.create_session("case", source="desktop")
        for row in rows:
            record = _db_flush_row(agent, row, False)
            db.append_message("case", **{k: record[k] for k in ("role", "content", "display_kind", "display_metadata")})
        restored = db.get_messages_as_conversation("case")
    finally:
        db.close()
    repair_message_sequence(None, restored, store_read=True)
    assert [r["content"] for r in restored] == expected
    assert [r["content"] for r in restored if user_originated_turn_view(r)] == [replacement]
    for result in (_build_verbatim_user_section(restored), ContextCompressor._latest_user_task_snapshot(restored)):
        assert result and result.count(replacement) == 1 and "job_marker" not in result
    saved = deepcopy(restored)
    wire = drop_thinking_only_and_merge_users(restored)
    assert [r["content"] for r in wire] == ["\n\n".join(expected)]
    assert restored == saved


def test_legacy_batches_and_declared_human_copies():
    from types import SimpleNamespace

    from agent.completion_notices.rendering import ProcessNotificationBatch
    from gateway.session_automation import _fold_completion

    events = [dict(type="completion", session_id=str(i), command="job_marker", exit_code=0, output="done")
              for i in (1, 2)]
    pair = tuple((event, format_process_notification(event) or "") for event in events)
    incoming = SimpleNamespace(text=pair[1][1], metadata={})
    _fold_completion(incoming, {"request_id": "one", "payload": {"text": pair[0][1]}}, "two")
    batch = ProcessNotificationBatch(pair).render(SimpleNamespace(is_completion_consumed=lambda _: False))
    for body in (incoming.text, batch, "[IMPORTANT: 2 background processes completed for this session.\n...",
                 "[IMPORTANT: 2 background subagent delegations completed for this session. Treat these results as one ...]"):
        assert body
        legacy = {"role": "user", "content": _WIN_SPACED_TS + body}
        literal = {**legacy, "display_metadata": declare_user_presentation(None, None)}
        assert not _is_real_user_message(legacy) and not _build_verbatim_user_section([legacy])
        assert _is_real_user_message(literal) and body.replace("\n", "\n> ") in _build_verbatim_user_section([literal])
        assert _merge_consecutive_users([legacy, literal])[1] == 0
