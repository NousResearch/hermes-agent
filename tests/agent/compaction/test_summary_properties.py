"""Generator-based Hypothesis properties for ``agent.compaction.summary`` (zero mocks).

Every case drives the real code: a real ``ContextCompressor`` for the deterministic fallback and
prompt assembly, real exception objects and dict responses for the classifiers.
"""

from __future__ import annotations

import json
from typing import Any

from hypothesis import given, settings, strategies as st

from agent.compaction.context_compressor_handoff import (
    AFTER_SUMMARY_LABEL,
    BEFORE_SUMMARY_LABEL,
    _NO_USER_TASK_SENTINEL,
    is_before_summary,
    mark_rows_before_summary,
)
from agent.compaction.summary import (
    _FALLBACK_SUMMARY_MAX_CHARS,
    EPISTEMIC_STANCE_RULE,
    UNVERIFIED_SECTION_HEADING,
    _TRUNCATED_SUMMARY_MARKER,
    _classify_summary_failure,
    _is_refusal_response,
    _is_summary_access_or_quota_error,
    _is_summary_refusal,
    _response_finish_reason,
    _short_error_text,
    carried_task,
    label_records_before_summary,
)
from agent.context_compressor import SUMMARY_PREFIX, ContextCompressor
from agent.error_classifier import FailoverReason, classify_api_error
from session_rules.turns import HISTORICAL_TASK_HEADING

SETTINGS = settings(max_examples=120, deadline=None)

# Plain lowercase words: nothing a secret redactor or path collector would rewrite.
_WORD = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=2, max_size=10)
_SENTENCE = st.lists(_WORD, min_size=1, max_size=40).map(" ".join)
_ANY_TEXT = st.text(max_size=600)
_FALLBACK_REASONS = {
    "returned invalid JSON", "returned a truncated summary (output token cap)", "returned empty content",
    "was overloaded", "unavailable", "closed stream prematurely", "timed out", "returned a server error", "failed",
}


def _compressor(tail_mode: str = "legacy") -> ContextCompressor:
    return ContextCompressor(
        model="test/model", threshold_percent=0.85, protect_first_n=1, protect_last_n=1,
        quiet_mode=True, config_context_length=100_000, tail_mode=tail_mode,
    )


# ---- generators --------------------------------------------------------------------------------


@st.composite
def _tool_round(draw: st.DrawFn, index: int) -> list[dict[str, Any]]:
    """An assistant tool call naming a file plus its paired tool result (maybe an error)."""
    call_id = f"call_{index}"
    path = f"src/{draw(_WORD)}/{draw(_WORD)}.py"
    failed = draw(st.booleans())
    result = ("Traceback: error " if failed else "ok ") + draw(_SENTENCE)
    return [
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": call_id, "type": "function",
            "function": {"name": draw(st.sampled_from(["read_file", "terminal", "patch"])),
                         "arguments": json.dumps({"path": path})},
        }]},
        {"role": "tool", "tool_call_id": call_id, "content": result},
    ]


@st.composite
def _transcript(draw: st.DrawFn) -> list[dict[str, Any]]:
    """Arbitrary multi-turn transcript: user/assistant text turns interleaved with tool rounds."""
    turns: list[dict[str, Any]] = []
    for index in range(draw(st.integers(min_value=1, max_value=12))):
        kind = draw(st.sampled_from(["user", "assistant", "tool_round"]))
        if kind == "tool_round":
            turns += draw(_tool_round(index))
        else:
            turns.append({"role": kind, "content": draw(_SENTENCE)})
    return turns


# ---- deterministic fallback summary ------------------------------------------------------------


@SETTINGS
@given(turns=_transcript(), reason=st.one_of(st.none(), _SENTENCE), fact=_WORD)
def test_static_fallback_is_bounded_nonempty_and_keeps_the_latest_ask(turns, reason, fact):
    compressor = _compressor()
    token = f"keyfact {fact} keyfact"
    turns = [*turns, {"role": "user", "content": token}]

    summary = compressor._build_static_fallback_summary(turns, reason=reason)

    assert summary.startswith(SUMMARY_PREFIX)
    assert HISTORICAL_TASK_HEADING in summary
    # The newest user request is the active task, quoted.
    assert f"User asked: {token!r}" in summary
    # Legacy mode appends nothing past the elided body when a real user turn was compacted.
    assert len(summary) <= _FALLBACK_SUMMARY_MAX_CHARS
    if reason:
        assert reason in summary or len(summary) >= _FALLBACK_SUMMARY_MAX_CHARS - 200


@SETTINGS
@given(turns=_transcript())
def test_static_fallback_names_every_touched_file_while_short(turns):
    paths = [
        json.loads(tc["function"]["arguments"])["path"]
        for msg in turns for tc in msg.get("tool_calls") or []
    ]
    summary = _compressor()._build_static_fallback_summary(turns)
    for path in dict.fromkeys(paths[:12]):  # Relevant Files keeps the first 12
        assert path in summary


@SETTINGS
@given(turns=_transcript(), tail_mode=st.sampled_from(["legacy", "lean"]), previous=st.one_of(st.none(), _SENTENCE))
def test_static_fallback_never_raises_on_any_transcript(turns, tail_mode, previous):
    compressor = _compressor(tail_mode)
    compressor._previous_summary = previous
    summary = compressor._build_static_fallback_summary(turns)
    assert summary.strip() and summary.startswith(SUMMARY_PREFIX)


@SETTINGS
@given(turns=st.lists(st.fixed_dictionaries({"role": st.sampled_from(["assistant", "tool"]), "content": _SENTENCE}),
                      min_size=1, max_size=8))
def test_static_fallback_without_user_turns_never_invents_a_user(turns):
    summary = _compressor()._build_static_fallback_summary(turns)
    assert _NO_USER_TASK_SENTINEL in summary
    assert "User asked:" not in summary


# ---- refusal / error classification ------------------------------------------------------------

_REFUSAL_OPENERS = st.sampled_from([
    "I can't", "I cannot", "I can not", "Sorry, I can't", "I'm sorry, but I cannot", "I won't",
    "I will not", "We must decline to", "I am unable to", "I'm unable to", "As an AI, I cannot",
])


@SETTINGS
@given(opener=_REFUSAL_OPENERS, noun=st.sampled_from(["summarize", "summary", "checkpoint"]), tail=_SENTENCE)
def test_constructed_refusals_are_detected(opener, noun, tail):
    assert _is_summary_refusal(f"{opener} {noun} {tail}")


@SETTINGS
@given(text=_ANY_TEXT)
def test_a_structured_summary_is_never_a_refusal(text):
    assert not _is_summary_refusal(f"I can't summarize. {text}\n## Goal\nship it")


@SETTINGS
@given(text=_ANY_TEXT)
def test_refusal_requires_a_summary_word(text):
    if "summar" not in text.casefold() and "checkpoint" not in text.casefold():
        assert not _is_summary_refusal(text)


@SETTINGS
@given(refusal=_SENTENCE, content=_ANY_TEXT)
def test_provider_refusal_field_always_wins(refusal, content):
    response = {"choices": [{"message": {"content": content, "refusal": refusal}, "finish_reason": "stop"}]}
    assert _is_refusal_response(response, content)
    shaped = {"choices": [{"message": {"content": content, "refusal": {"message": refusal}}}]}
    assert _is_refusal_response(shaped, content)


@SETTINGS
@given(payload=st.one_of(
    st.none(), st.integers(), _ANY_TEXT, st.lists(st.none()),
    st.fixed_dictionaries({"choices": st.lists(st.dictionaries(_WORD, st.one_of(st.none(), _ANY_TEXT)), max_size=2)}),
))
def test_finish_reason_never_raises_and_is_normalized(payload):
    reason = _response_finish_reason(payload)
    assert reason == reason.strip().lower()


class _HttpError(Exception):
    """A real exception carrying an HTTP status, the way SDK errors do."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


_ERRORS = st.builds(
    lambda cls, message, status: cls(message) if cls is not _HttpError else _HttpError(message, status),
    st.sampled_from([RuntimeError, TimeoutError, ValueError, ConnectionError, _HttpError]),
    _ANY_TEXT,
    st.one_of(st.none(), st.sampled_from([400, 401, 402, 403, 404, 408, 429, 500, 502, 503, 504])),
)


@SETTINGS
@given(error=_ERRORS)
def test_failure_classification_never_raises_and_names_a_known_reason(error):
    verdict = classify_api_error(error)
    kind = _classify_summary_failure(error, verdict)
    assert kind.fallback_reason() in _FALLBACK_REASONS
    assert isinstance(_is_summary_access_or_quota_error(error, verdict), bool)
    # Truncation is a RuntimeError raised by our own length guard, never any other class.
    assert kind.truncated == (isinstance(error, RuntimeError) and _TRUNCATED_SUMMARY_MARKER in str(error).lower())


@SETTINGS
@given(message=_ANY_TEXT, status=st.sampled_from([401, 402, 403]))
def test_auth_status_is_an_access_error_unless_rate_limited(message, status):
    error = _HttpError(message, status)
    verdict = classify_api_error(error)
    if verdict.reason is not FailoverReason.rate_limit:
        assert _is_summary_access_or_quota_error(error, verdict)


@SETTINGS
@given(message=_ANY_TEXT, limit=st.integers(min_value=8, max_value=400))
def test_short_error_text_is_bounded_and_nonempty(message, limit):
    text = _short_error_text(RuntimeError(message), limit)
    assert text and len(text) <= limit


# ---- prompt-rule assembly ----------------------------------------------------------------------

_SENTINEL = "TURNDATA-7f3e91"


@SETTINGS
@given(
    content=_SENTENCE, previous=st.one_of(st.none(), _SENTENCE), focus=st.one_of(st.none(), _SENTENCE),
    has_user_turn=st.booleans(), budget=st.integers(min_value=200, max_value=12_000),
    tail_mode=st.sampled_from(["legacy", "lean"]),
)
def test_prompt_shape_fresh_vs_iterative_and_focus_last(content, previous, focus, has_user_turn, budget, tail_mode):
    compressor = _compressor(tail_mode)
    compressor._previous_summary = previous
    data = f"{_SENTINEL} {content}"

    messages = compressor._build_summary_prompt(data, budget, focus, "", has_user_turn)

    assert [m["role"] for m in messages] == ["system", "user"]
    system, user = messages[0]["content"], messages[1]["content"]
    # Turns are data in the user slot, never instructions.
    assert data in user and _SENTINEL not in system
    assert EPISTEMIC_STANCE_RULE in system and UNVERIFIED_SECTION_HEADING in system
    assert HISTORICAL_TASK_HEADING in system and f"~{budget} tokens" in system
    if previous:
        assert user.startswith("PREVIOUS SUMMARY:\n") and "NEW TURNS TO INCORPORATE:" in user
        assert previous in user and "You are updating a context compaction summary" in system
    else:
        assert user.startswith("TURNS TO SUMMARIZE:\n") and "PREVIOUS SUMMARY" not in user
        assert "Create a structured checkpoint summary" in system
    if focus:
        focus_at = system.rindex(f'FOCUS TOPIC: "{focus}"')
        assert focus_at > system.index(HISTORICAL_TASK_HEADING)  # focus guidance comes last
        assert system.endswith("use [REDACTED].")
    else:
        assert "FOCUS TOPIC" not in system
    assert (_NO_USER_TASK_SENTINEL in system) is (not has_user_turn)


@SETTINGS
@given(previous=st.one_of(st.none(), st.just(""), _ANY_TEXT))
def test_carried_task_is_empty_only_without_a_previous_summary(previous):
    task = carried_task(previous)
    assert bool(task) is bool(previous)


@st.composite
def _marked_window(draw: st.DrawFn) -> tuple[list[dict[str, Any]], list[str]]:
    rows = draw(st.lists(st.fixed_dictionaries({"role": st.sampled_from(["user", "assistant"]), "content": _WORD}),
                         min_size=1, max_size=10))
    lead = draw(st.integers(min_value=0, max_value=len(rows)))
    marked = mark_rows_before_summary(rows[:lead], {"role": "user", "content": "summary"}) + rows[lead:]
    return marked, [f"[{row['role'].upper()}]: {row['content']}" for row in marked]


@SETTINGS
@given(window=_marked_window())
def test_before_summary_labels_cover_marked_rows_and_the_first_newer_row(window):
    turns, records = window
    labelled = label_records_before_summary(turns, records)
    assert len(labelled) == len(records)
    for i, (turn, record, out) in enumerate(zip(turns, records, labelled)):
        follows_marked = i > 0 and is_before_summary(turns[i - 1])
        if is_before_summary(turn):
            assert BEFORE_SUMMARY_LABEL in out
        elif follows_marked:
            assert AFTER_SUMMARY_LABEL in out
        else:
            assert out == record
