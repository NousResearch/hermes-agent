"""Tests for D4 deterministic safe answer-only continuation eligibility."""
from __future__ import annotations

from session_rules.safe_continuation import evaluate_safe_continuation


def _asst_call(*ids: str) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": tc_id, "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
            for tc_id in ids
        ],
    }


def _tool_result(tc_id: str, text: str = "ok") -> dict:
    return {"role": "tool", "tool_call_id": tc_id, "content": text}


def test_single_and_multi_step_serial_verified_tool_results_are_eligible():
    single = [{"role": "user", "content": "append once"}, _asst_call("c1"), _tool_result("c1", "APPENDED:M1")]
    verdict = evaluate_safe_continuation(single)
    assert verdict.eligible is True
    assert verdict.reason == "verified_post_tool_answer_only"
    assert verdict.completed_tool_call_ids == ("c1",)

    serial = [
        {"role": "user", "content": "two steps"},
        _asst_call("c1"),
        _tool_result("c1", "step1"),
        {"role": "assistant", "content": "notice", "display_kind": "status_card"},
        _asst_call("c2"),
        _tool_result("c2", "step2"),
    ]
    verdict2 = evaluate_safe_continuation(serial)
    assert verdict2.eligible is True
    assert verdict2.completed_tool_call_ids == ("c1", "c2")


def test_external_fences_block_automatic_continuation():
    base = [{"role": "user", "content": "append"}, _asst_call("c1"), _tool_result("c1")]
    assert evaluate_safe_continuation(base, has_unverified_hold=True).reason == "unverified_worker_hold"
    assert evaluate_safe_continuation(base, user_stopped=True).reason == "user_stopped"
    assert evaluate_safe_continuation(base, pending_wait=True).reason == "pending_wait"
    assert evaluate_safe_continuation(base, followup_started=True).reason == "followup_already_started"


def test_uncertain_transcript_shapes_pause_instead_of_continuing():
    assert evaluate_safe_continuation([]).reason == "missing_turn_anchor"
    assert evaluate_safe_continuation([{"role": "user", "content": "hi"}]).reason == "no_verified_tool_result"

    # Unanswered tool call: tool may have run and died before saving.
    unanswered = [{"role": "user", "content": "run"}, _asst_call("c1")]
    assert evaluate_safe_continuation(unanswered).reason == "unanswered_tool_call"

    # Parallel batch: partial-effect ambiguity pauses.
    parallel = [{"role": "user", "content": "run two"}, _asst_call("c1", "c2"), _tool_result("c1"), _tool_result("c2")]
    assert evaluate_safe_continuation(parallel).reason == "parallel_tool_round"

    # Already answered: final reply already stored.
    answered = [
        {"role": "user", "content": "append"},
        _asst_call("c1"),
        _tool_result("c1"),
        {"role": "assistant", "content": "Done!"},
    ]
    assert evaluate_safe_continuation(answered).reason == "already_answered"

    # Unmatched tool result id.
    mismatched = [{"role": "user", "content": "append"}, _asst_call("c1"), _tool_result("wrong_id")]
    assert evaluate_safe_continuation(mismatched).reason == "unmatched_tool_result"

    # Unexpected second user row inside slice.
    two_users = [{"role": "user", "content": "a"}, _asst_call("c1"), _tool_result("c1"), {"role": "user", "content": "b"}]
    assert evaluate_safe_continuation(two_users).reason == "unexpected_user_row"
