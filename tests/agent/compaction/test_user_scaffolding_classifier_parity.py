"""One answer to "did a person type this user row?" across compaction's classifiers (no mocks).

``session_rules.turns`` owns the runtime-text markers. ``agent.compaction._scaffolding`` adds only producer flags
and the lone task-list snapshot, and ``cut_plan.is_real_user_turn`` is the one composite compaction asks. For every
runtime nudge, with or without a gateway timestamp and with or without text after it, every classifier must agree.
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from agent.compaction import cut_plan, row_kinds
from agent.message_metadata import MERGED_TURN_PREFIX
from agent.compaction._scaffolding import is_user_role_scaffolding
from agent.conversation_loop import _get_continuation_prompt
from session_rules import turns

# Every runtime user-row text the agent writes: exact nudges and the openings of the interpolated ones.
_RUNTIME_SEEDS = (
    turns._LENGTH_CONTINUATION_NETWORK_STUB,
    turns._LENGTH_CONTINUATION_OUTPUT_LIMIT,
    turns._LEGACY_LENGTH_CONTINUATION_NETWORK_STUB,
    turns._LENGTH_CONTINUATION_DROPPED_TOOLS_PREFIX + "(write_file) was too large",
    _get_continuation_prompt(True, ["write_file"]),
    # Older tail wordings: recognized while the bracket closes the whole text, or is never closed.
    "[System: Your previous response was truncated. Please continue.]",
    "[System: The previous response was cut off by the provider. Resume the task.]",
    "[System: Your previous response was truncated. Continue.",
    "[System: The previous response was cut off",
    turns._CODEX_INCOMPLETE_NUDGE,
    turns._CODEX_ACK_CONTINUATION_NUDGE,
    turns._DEGENERATE_FINAL_NUDGE,
    turns._POST_TOOL_PLACEHOLDER_NUDGE,
    turns._DROPPED_TOOLCALL_NUDGE_CONTENT,
    turns._EMPTY_TOOL_RESPONSE_NUDGE,
    turns.MAX_ITERATIONS_SUMMARY_REQUEST,
    turns.COMPRESSION_CONTINUATION_USER_CONTENT,
    turns._BACKGROUND_PROCESS_NOTIFICATION_PREFIX + "proc_1 finished.]",
    turns.HOOK_WAKE_PREFIX + " Output 1.]",
    turns.TODO_INJECTION_HEADER + "\n- [ ] ship it",
)
_TIMESTAMPS = ("", "[Sat 2026-12-05 01:26:54 CST] ", "[2026-12-05T01:26:54+0100] ")
_APPENDED = st.one_of(st.just(""), st.text(alphabet="abcdefghij .,()-\n", max_size=40))


def _verdicts(row: dict) -> dict[str, bool]:
    """Each classifier's answer to "is this scaffolding, not a person"."""
    return {
        "scaffolding": is_user_role_scaffolding(row),
        "turns_synthetic": turns.is_synthetic_compression_user_turn(row),
        "not_real_message": not row_kinds.is_real_user_message(row),
        "not_turns_real_turn": not turns._is_real_user_turn(row),
        "not_compaction_real_turn": not cut_plan.is_real_user_turn(row),
    }


@settings(max_examples=300, deadline=None)
@given(seed=st.sampled_from(_RUNTIME_SEEDS), stamp=st.sampled_from(_TIMESTAMPS), tail=_APPENDED)
def test_every_classifier_agrees_on_a_runtime_nudge(seed: str, stamp: str, tail: str) -> None:
    verdicts = _verdicts({"role": "user", "content": stamp + seed + tail})
    assert len(set(verdicts.values())) == 1, verdicts


@given(seed=st.sampled_from(_RUNTIME_SEEDS), stamp=st.sampled_from(_TIMESTAMPS))
def test_a_bare_runtime_nudge_is_scaffolding_everywhere(seed: str, stamp: str) -> None:
    assert all(_verdicts({"role": "user", "content": stamp + seed}).values())


@given(text=st.from_regex(r"[a-z][a-z ,.]{0,40}", fullmatch=True), stamp=st.sampled_from(_TIMESTAMPS))
def test_plain_typed_text_is_a_person_everywhere(text: str, stamp: str) -> None:
    assert not any(_verdicts({"role": "user", "content": stamp + text}).values())


@given(flag=st.sampled_from((
    "_todo_snapshot_synthetic", "_empty_recovery_synthetic", "_verification_stop_synthetic", "_pre_verify_synthetic",
    "_dropped_toolcall_nudge", "_kanban_stop_synthetic",
)))
def test_a_producer_flagged_row_is_never_a_person_to_compaction(flag: str) -> None:
    row = {"role": "user", "content": "plain words", flag: True}
    assert is_user_role_scaffolding(row)
    assert not row_kinds.is_real_user_message(row)
    assert not cut_plan.is_real_user_turn(row)


_NUDGES = (
    turns._LENGTH_CONTINUATION_OUTPUT_LIMIT,
    turns._LENGTH_CONTINUATION_NETWORK_STUB,
    turns._LEGACY_LENGTH_CONTINUATION_NETWORK_STUB,
    "[System: Your previous response was truncated. Please continue.]",
)


@given(nudge=st.sampled_from(_NUDGES), stamp=st.sampled_from(_TIMESTAMPS),
       question=st.from_regex(r"[a-z][a-z ,.?]{0,30}", fullmatch=True), sep=st.sampled_from((" ", "\n", "\n\n")))
def test_words_typed_after_a_quoted_nudge_keep_the_row_a_person(nudge, stamp, question, sep) -> None:
    row = {"role": "user", "content": stamp + nudge + sep + question}
    assert not any(_verdicts(row).values()), _verdicts(row)
    assert turns.user_row_provenance(row).human_text.endswith(question)


def test_a_merged_part_quoting_a_nudge_keeps_its_question() -> None:
    first = turns._LENGTH_CONTINUATION_OUTPUT_LIMIT
    second = turns._LENGTH_CONTINUATION_OUTPUT_LIMIT + " why do I see this?"
    row = {"role": "user", "content": first + "\n\n" + second, MERGED_TURN_PREFIX: first}
    verdict = turns.user_row_provenance(row)
    assert verdict.has_merged_human and verdict.human_text == second
    assert not any(_verdicts(row).values()), _verdicts(row)


def test_text_after_the_closing_or_a_reopened_bracket_is_not_a_nudge() -> None:
    for text in ("[System: The previous response was cut off, why [x]",
                 "[System: Your previous response was truncated.] why?",
                 "[System: Your previous response was truncated.]]"):
        assert not turns.is_runtime_user_text(text), text
