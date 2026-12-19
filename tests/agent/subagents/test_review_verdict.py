"""A reviewer subagent's verdict is reported apart from its run status.

``status: completed`` only says the child finished. A child whose ``output_schema`` declares a ``verdict``
carries a ``review`` block: the verdict it returned when the envelope validates, ``needs_review`` when it
is missing or invalid, and a ``gate`` that holds everything except a valid approval. The raw summary is
never discarded, and the parent's completion notice leads with the verdict.
"""
import json
from types import SimpleNamespace

import pytest

from agent.completion_notices.rendering import async_delegation_display_text, format_process_notification
from agent.subagents.child_run import _SchemaOutcome, _build_result_entry
from agent.subagents.output_schema import validate_output
from agent.subagents.review import REVIEW_ENVELOPE_SCHEMA


def _entry(text: str, schema=REVIEW_ENVELOPE_SCHEMA, **result_extra):
    valid, errors = validate_output(text, schema)
    result = {"final_response": text, "messages": [], "api_calls": 3, "completed": True, **result_extra}
    child = SimpleNamespace(model="m", session_estimated_cost_usd=0.0, session_cost_status="unknown",
                            session_prompt_tokens=1, session_completion_tokens=1, _delegate_role="leaf")
    return _build_result_entry(child, result, 0, 4.0, _SchemaOutcome(schema, valid, errors, 0 if valid else 1))


def test_completed_reviewer_requesting_changes_holds_the_gate_and_keeps_its_report():
    text = json.dumps({"verdict": "request_changes", "summary": "Retry loop never backs off.",
                       "warnings": ["retry() sleeps 0s between attempts"],
                       "evidence": ["agent/retry.py::retry"]})
    entry = _entry(text)

    assert entry["status"] == "completed"  # the run finished ...
    assert entry["summary"] == text  # ... its report survives verbatim ...
    review = entry["review"]  # ... and the verdict is its own field
    assert review["verdict"] == "request_changes"
    assert review["gate"] == "hold"
    assert review["warnings"] == ["retry() sleeps 0s between attempts"]
    assert review["evidence"] == ["agent/retry.py::retry"]

    notice = format_process_notification({
        "type": "async_delegation", "delegation_id": "d1", "is_batch": True, "goals": ["Review the retry change"],
        "status": "completed", "results": [entry]})
    assert "REVIEW VERDICT: request_changes" in notice
    assert "retry() sleeps 0s between attempts" in notice
    assert "status=completed" in notice
    assert text in notice
    assert "Changes Requested" in async_delegation_display_text(
        {"type": "async_delegation", "goals": ["Review the retry change"], "results": [entry]})


@pytest.mark.parametrize("text", [
    "LGTM, approve",  # prose, no JSON at all
    '{"verdict": "approve", "summary": ',  # truncated JSON
    '{"verdict": "ship it", "summary": "fine"}',  # not a standard verdict
    '{"summary": "fine"}',  # verdict missing
])
def test_invalid_or_missing_verdict_never_becomes_approval(text):
    entry = _entry(text)

    assert entry["summary"] == text
    assert entry["review"]["verdict"] == "needs_review"
    assert entry["review"]["gate"] == "hold"
    assert entry["review"]["reason"]


def test_only_a_valid_approval_opens_the_gate_and_schemaless_children_are_untouched():
    approved = _entry(json.dumps({"verdict": "approve", "summary": "ok", "warnings": [], "evidence": []}))
    assert approved["review"] == {"verdict": "approve", "gate": "pass", "warnings": [], "evidence": []}

    failed = _entry(json.dumps({"verdict": "approve", "summary": "ok"}), failed=True, error="provider 500")
    assert failed["review"]["verdict"] == "needs_review" and failed["review"]["gate"] == "hold"

    plain = _entry("just a summary", schema=None)
    assert "review" not in plain
