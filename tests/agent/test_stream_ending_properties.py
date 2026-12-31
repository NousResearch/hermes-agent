"""``agent.stream_ending``: how a Responses reply ended, parsed once into a frozen typed fact.

Properties:

* ``StreamEnding`` is strictly typed (real ``str`` / ``int``, never ``bool`` as ``int``, never a
  negative ``streamed_chars``), rejects every incoherent ``kind`` / ``status`` / ``incomplete_reason``
  combination, and is immutable;
* ``classify_stream_ending`` is total and deterministic over arbitrary statuses, ``incomplete_details``
  dicts / objects / junk and the partial-stub verdict, and always returns a valid fact;
* every migrated decision site keeps its exact verdict, checked against the deleted parsers kept here
  verbatim as oracles: the turn's Codex finish reason (``stop`` / ``incomplete`` / ``length`` /
  ``content_filter``, tool calls cut by the cap, the #178604 cut answer), the Codex incomplete
  continuation's budget escalation, the normalizer's content-filter / Persistent-deadline / failed
  handling, and the stream's terminal-status warning;
* importing ``agent.stream_ending`` loads only the standard library (fresh interpreter).
"""

from __future__ import annotations

import ast
import dataclasses
import logging
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import pytest
from hypothesis import HealthCheck, assume, given, settings, strategies as st

from agent.codex_responses_adapter import _normalize_codex_response
from agent.stream_ending import (
    INCOMPLETE_KINDS,
    OUTPUT_CAP_REASONS,
    REASONING_DEADLINE_EXCEEDED,
    StreamEndKind,
    StreamEnding,
    classify_stream_ending,
    responses_stream_ending,
)
from agent.turn_response_check import _derive_finish_reason
from hermes_constants import PARTIAL_STREAM_STUB_ID
from tests.agent.test_codex_incomplete_budget_escalation import _agent as _continuation_agent
from tests.agent.test_codex_incomplete_budget_escalation import _run as _run_continuation
from tests.agent.test_codex_pending_tool_text import FINAL, TEXT_DONE, _answer, _asker

REPO = Path(__file__).resolve().parents[2]

_KNOWN_STATUSES = ("completed", "incomplete", "failed", "cancelled", "queued", "in_progress")
_KNOWN_REASONS = (*sorted(OUTPUT_CAP_REASONS), "content_filter", REASONING_DEADLINE_EXCEEDED)


def _respell(word: str) -> st.SearchStrategy[str]:
    """``word`` with arbitrary case and surrounding whitespace, as a wire might spell it."""
    return st.tuples(
        st.sampled_from(["", " ", "\t", "\n "]), st.lists(st.booleans(), min_size=len(word), max_size=len(word)),
        st.sampled_from(["", " ", "\n"]),
    ).map(lambda t: t[0] + "".join(c.upper() if up else c for c, up in zip(word, t[1])) + t[2])


_JUNK = st.one_of(st.none(), st.integers(), st.floats(allow_nan=False), st.booleans(), st.binary(max_size=4),
                  st.lists(st.integers(), max_size=2))
_STATUSES = st.one_of(st.sampled_from(_KNOWN_STATUSES).flatmap(_respell), st.text(max_size=12), _JUNK)
_REASONS = st.one_of(st.sampled_from(_KNOWN_REASONS).flatmap(_respell), st.text(max_size=12), _JUNK)
_DETAILS = st.one_of(
    _REASONS.map(lambda r: {"reason": r}), _REASONS.map(lambda r: NS(reason=r)),
    st.dictionaries(st.text(max_size=5), st.text(max_size=5), max_size=2), _JUNK, st.just(NS()),
)
_TOKENS = st.one_of(st.none(), st.sampled_from([*_KNOWN_STATUSES, *_KNOWN_REASONS, "x", "stop"]))


# --- the deleted parsers, verbatim: the oracles every migrated site must still agree with -------------

def _old_codex_finish_reason(response: Any) -> str:
    """``turn_response_check._codex_finish_reason`` before the migration."""
    status = getattr(response, "status", None)
    if isinstance(status, str):
        status = status.strip().lower()
    incomplete_details = getattr(response, "incomplete_details", None)
    if isinstance(incomplete_details, dict):
        incomplete_reason = incomplete_details.get("reason")
    else:
        incomplete_reason = getattr(incomplete_details, "reason", None)
    if incomplete_reason is not None:
        incomplete_reason = str(incomplete_reason).strip().lower()
    if status == "incomplete" and incomplete_reason in {"max_output_tokens", "length"}:
        return "incomplete"
    if status == "incomplete" and incomplete_reason == "content_filter":
        return "content_filter"
    return "stop"


def _old_derive_codex_finish_reason(response: Any, has_tool_calls: bool) -> tuple[str, bool]:
    """The ``codex_responses`` branch of ``_derive_finish_reason`` before the migration."""
    if getattr(response, "id", "") == PARTIAL_STREAM_STUB_ID:
        return "length", False
    finish_reason = _old_codex_finish_reason(response)
    if finish_reason == "incomplete" and has_tool_calls:
        return "length", False
    return finish_reason, False


def _old_adapter_facts(response: Any) -> tuple[Any, bool, bool, bool]:
    """``_normalize_codex_response``'s ending reads before the migration: (status, content_filter,
    deadline_exceeded, raises_failed)."""
    raw = getattr(response, "status", None)
    response_status = raw.strip().lower() if isinstance(raw, str) else None
    details = getattr(response, "incomplete_details", None)
    reason_obj = details.get("reason") if isinstance(details, dict) else getattr(details, "reason", "")
    incomplete_reason = str(reason_obj or "").strip().lower()
    return (
        response_status,
        response_status == "incomplete" and incomplete_reason == "content_filter",
        response_status == "incomplete" and incomplete_reason == REASONING_DEADLINE_EXCEEDED,
        response_status in {"failed", "cancelled"},
    )


def _codex_agent(has_tool_calls: bool) -> NS:
    transport = NS(normalize_response=lambda _response: NS(tool_calls=[NS()] if has_tool_calls else []))
    return NS(api_mode="codex_responses", _get_transport=lambda: transport)


# --- the fact itself ----------------------------------------------------------------------------------

@given(status=_STATUSES, details=_DETAILS, stub=st.booleans(), chars=st.integers(0, 10**9))
def test_classification_is_total_deterministic_and_always_a_valid_fact(status, details, stub, chars):
    ending = classify_stream_ending(status=status, incomplete_details=details, partial_stub=stub, streamed_chars=chars)
    assert ending == classify_stream_ending(status=status, incomplete_details=details, partial_stub=stub,
                                            streamed_chars=chars)
    # Every field survives re-validation: the parser never builds a fact the type would reject.
    assert StreamEnding(**{f.name: getattr(ending, f.name) for f in dataclasses.fields(StreamEnding)}) == ending
    assert ending.streamed_chars == chars
    assert (ending.kind is StreamEndKind.CUT_ANSWER) is stub
    assert (ending.kind in INCOMPLETE_KINDS) is (not stub and ending.status == "incomplete")
    if ending.incomplete_reason is not None:
        assert ending.status == "incomplete"
    assert ending.hit_output_cap is (ending.status == "incomplete" and ending.incomplete_reason in OUTPUT_CAP_REASONS)


@given(status=_STATUSES, details=_DETAILS)
def test_the_object_reader_is_the_keyword_parser(status, details):
    response = NS(status=status, incomplete_details=details)
    assert responses_stream_ending(response) == classify_stream_ending(status=status, incomplete_details=details)
    assert responses_stream_ending(None) == StreamEnding(StreamEndKind.COMPLETE)


@given(kind=st.sampled_from(list(StreamEndKind)), status=_TOKENS, reason=_TOKENS, chars=st.integers(-5, 5))
def test_only_coherent_facts_construct(kind, status, reason, chars):
    try:
        ending = StreamEnding(kind, status, reason, chars)
    except (TypeError, ValueError):
        coherent = False
    else:
        coherent = True
        assert ending.kind is kind
    expected_kind = classify_stream_ending(status=status, incomplete_details={"reason": reason}).kind
    reason_ok = reason is None or status == "incomplete"
    kind_ok = kind is StreamEndKind.CUT_ANSWER or (
        kind is expected_kind
        and classify_stream_ending(status=status, incomplete_details={"reason": reason}).incomplete_reason == reason)
    assert coherent is (chars >= 0 and reason_ok and kind_ok)


@pytest.mark.parametrize("bad", [
    {"kind": "complete"}, {"kind": StreamEndKind.COMPLETE, "streamed_chars": True},
    {"kind": StreamEndKind.COMPLETE, "streamed_chars": 1.0}, {"kind": StreamEndKind.COMPLETE, "streamed_chars": -1},
    {"kind": StreamEndKind.COMPLETE, "status": b"completed"}, {"kind": StreamEndKind.COMPLETE, "status": "Completed"},
    {"kind": StreamEndKind.COMPLETE, "status": " completed"}, {"kind": StreamEndKind.COMPLETE, "status": ""},
    {"kind": StreamEndKind.COMPLETE, "status": "completed", "incomplete_reason": "length"},
    {"kind": StreamEndKind.LENGTH_CUT, "status": "incomplete", "incomplete_reason": "content_filter"},
    {"kind": StreamEndKind.INCOMPLETE, "status": "incomplete", "incomplete_reason": "length"},
    {"kind": StreamEndKind.FAILED, "status": "cancelled"}, {"kind": StreamEndKind.COMPLETE, "status": "failed"},
    {"kind": StreamEndKind.IN_PROGRESS},
])
def test_strict_types_and_coherence_reject(bad):
    with pytest.raises((TypeError, ValueError)):
        StreamEnding(**bad)


@pytest.mark.parametrize("stub", [1, 0, "yes", None])
def test_the_stub_verdict_must_be_a_real_bool(stub):
    with pytest.raises(TypeError):
        classify_stream_ending(status="completed", partial_stub=stub)


@given(status=_STATUSES, details=_DETAILS, value=st.integers())
def test_a_fact_is_immutable(status, details, value):
    ending = classify_stream_ending(status=status, incomplete_details=details)
    for name in ("kind", "status", "incomplete_reason", "streamed_chars"):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(ending, name, value)
    assert not hasattr(ending, "__dict__")  # slots: no stray attribute can ride along
    hash(ending)


# --- parity with every migrated site ------------------------------------------------------------------

@given(status=_STATUSES, details=_DETAILS, stub=st.booleans(), has_tool_calls=st.booleans())
def test_turn_finish_reason_matches_the_deleted_codex_parser(status, details, stub, has_tool_calls):
    """stop / incomplete / length / content_filter / tool calls cut by the cap / the #178604 stub."""
    response = NS(status=status, incomplete_details=details, id=PARTIAL_STREAM_STUB_ID if stub else "resp_1")
    assert _derive_finish_reason(_codex_agent(has_tool_calls), response, []) == \
        _old_derive_codex_finish_reason(response, has_tool_calls)


@pytest.mark.parametrize(("response", "verdict"), [
    (NS(status="completed"), ("stop", False)),
    (NS(), ("stop", False)),
    (NS(status=None, incomplete_details=None), ("stop", False)),
    (NS(status="incomplete", incomplete_details={"reason": "max_output_tokens"}), ("incomplete", False)),
    (NS(status="INCOMPLETE ", incomplete_details=NS(reason="Length")), ("incomplete", False)),
    (NS(status="incomplete", incomplete_details={"reason": "content_filter"}), ("content_filter", False)),
    (NS(status="incomplete", incomplete_details={"reason": REASONING_DEADLINE_EXCEEDED}), ("stop", False)),
    (NS(status="incomplete", incomplete_details=None), ("stop", False)),
    (NS(status="failed"), ("stop", False)),
    (NS(status="completed", id=PARTIAL_STREAM_STUB_ID), ("length", False)),
])
def test_turn_finish_reason_examples(response, verdict):
    assert _derive_finish_reason(_codex_agent(False), response, []) == verdict


def test_a_tool_call_cut_by_the_output_cap_goes_to_the_length_path():
    response = NS(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
    assert _derive_finish_reason(_codex_agent(True), response, []) == ("length", False)


@given(status=_STATUSES, details=_DETAILS, stub=st.booleans())
@settings(suppress_health_check=[HealthCheck.too_slow], max_examples=60)
def test_codex_continuation_escalates_exactly_when_the_deleted_parser_said_incomplete(status, details, stub):
    response = NS(status=status, incomplete_details=details, id=PARTIAL_STREAM_STUB_ID if stub else "resp_1",
                  usage=NS(output_tokens=3000))
    agent = _continuation_agent()
    assert _run_continuation(agent, response) is None
    assert agent._ephemeral_reasoning_off is (_old_codex_finish_reason(response) == "incomplete")
    assert responses_stream_ending(response).hit_output_cap is (_old_codex_finish_reason(response) == "incomplete")


def test_codex_continuation_without_a_response_never_escalates():
    agent = _continuation_agent()
    assert _run_continuation(agent, None) is None
    assert agent._ephemeral_reasoning_off is False


@given(status=_STATUSES, details=_DETAILS)
def test_normalizer_ending_reads_match_the_deleted_inline_parser(status, details):
    response = NS(status=status, incomplete_details=details)
    old_status, old_filter, old_deadline, old_failed = _old_adapter_facts(response)
    ending = responses_stream_ending(response)
    # "" and whitespace read as no status: neither spelling is in any status set the normalizer tests.
    assert ending.status == (old_status or None)
    assert (ending.kind is StreamEndKind.CONTENT_FILTER) is old_filter
    assert (ending.kind is StreamEndKind.DEADLINE_EXCEEDED) is old_deadline
    assert (ending.kind in (StreamEndKind.FAILED, StreamEndKind.CANCELLED)) is old_failed


@given(status=_STATUSES, details=_DETAILS)
@settings(max_examples=80)
def test_normalizer_finish_reason_matches_the_deleted_inline_parser(status, details):
    """One finished answer message: the ending alone decides the normalizer's verdict."""
    message = NS(type="message", role="assistant", status="completed", phase="final_answer", id="msg_1",
                 content=[NS(type="output_text", text="Hello")])
    response = NS(status=status, incomplete_details=details, output=[message], output_text="Hello",
                  error=NS(code="server_error", message="boom"))
    old_status, old_filter, old_deadline, old_failed = _old_adapter_facts(response)
    if old_failed:
        with pytest.raises(RuntimeError, match="server_error: boom"):
            _normalize_codex_response(response)
        return
    expected = (REASONING_DEADLINE_EXCEEDED if old_deadline else "content_filter" if old_filter
                else "incomplete" if old_status in {"queued", "in_progress"} else "stop")
    assert _normalize_codex_response(response)[1] == expected


@given(reason=st.sampled_from(["content_filter", REASONING_DEADLINE_EXCEEDED]).flatmap(_respell))
def test_normalizer_keeps_an_empty_safety_block_or_expired_deadline_terminal(reason):
    response = NS(status="incomplete", incomplete_details={"reason": reason}, output=[], output_text="")
    expected = "content_filter" if reason.strip().lower() == "content_filter" else REASONING_DEADLINE_EXCEEDED
    assert _normalize_codex_response(response)[1] == expected


@given(status=st.one_of(st.sampled_from(_KNOWN_STATUSES), st.text(max_size=12)))
def test_terminal_warning_fires_for_the_same_canonical_statuses(status):
    """The warning condition, ``status in {"incomplete", "failed"}`` before (the assembler's status is
    always a str); spellings a wire actually sends (already lower-case, unpadded) agree exactly."""
    assume(status == status.strip().lower())
    ending = responses_stream_ending(NS(status=status))
    warns = ending.kind in INCOMPLETE_KINDS or ending.kind is StreamEndKind.FAILED
    assert warns is (status in {"incomplete", "failed"})


def test_run_codex_stream_warns_once_with_the_streamed_chars(caplog):
    incomplete = NS(type="response.incomplete", response=NS(
        id="resp_1", status="incomplete", incomplete_details=NS(reason="max_output_tokens")))
    ask, _calls, _shown = _asker("https://chatgpt.com/backend-api/codex", _answer("Hel", "lo") + [incomplete])
    with caplog.at_level(logging.WARNING, logger="agent.codex_runtime"):
        answer = ask()
    warnings = [r.getMessage() for r in caplog.records if "stream terminal status" in r.getMessage()]
    assert len(warnings) == 1 and "status=incomplete" in warnings[0] and "streamed_chars=5" in warnings[0]
    assert responses_stream_ending(answer).kind is StreamEndKind.LENGTH_CUT


_DELTA = st.text(st.characters(codec="utf-8", exclude_categories=("Cs",)), min_size=1, max_size=8)


@given(deltas=st.lists(_DELTA, min_size=1, max_size=3), finished=st.sampled_from(["cut", "text-done", "final"]))
@settings(suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture], max_examples=25,
          deadline=None)
def test_178604_a_cut_answer_is_continued_and_a_finished_one_stands(deltas, finished):
    """An answer an OpenAI endpoint stopped mid-sentence is the CUT_ANSWER ending, routed to the
    continuation; one that finished (text done, or a terminal frame) never is."""
    events = _answer(*deltas) + {"cut": [], "text-done": [TEXT_DONE], "final": [FINAL]}[finished]
    ask, calls, _shown = _asker("https://chatgpt.com/backend-api/codex", events)
    answer = ask()
    is_stub = getattr(answer, "id", None) == PARTIAL_STREAM_STUB_ID
    assert is_stub is (finished == "cut")
    ending = responses_stream_ending(answer, partial_stub=is_stub)
    assert (ending.kind is StreamEndKind.CUT_ANSWER) is (finished == "cut")
    verdict = _derive_finish_reason(NS(api_mode="codex_responses"), answer, [])
    assert verdict == _old_derive_codex_finish_reason(answer, False)
    assert verdict == (("length", False) if finished == "cut" else ("stop", False))
    assert len(calls) == 1


# --- rolling-update safety ----------------------------------------------------------------------------

def test_the_module_imports_only_the_standard_library():
    tree = ast.parse((REPO / "agent" / "stream_ending.py").read_text(encoding="utf-8"))
    roots = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import)
             for alias in node.names}
    roots |= {node.module.split(".")[0] for node in ast.walk(tree)
              if isinstance(node, ast.ImportFrom) and node.module and node.level == 0}
    assert roots and all(root in sys.stdlib_module_names or root == "__future__" for root in roots), roots
    assert not any(isinstance(node, ast.ImportFrom) and node.level for node in ast.walk(tree))


def test_a_fresh_interpreter_loads_nothing_but_stdlib_for_it():
    code = textwrap.dedent("""
        import sys
        import agent
        before = set(sys.modules)
        import agent.stream_ending
        added = sorted(set(sys.modules) - before - {"agent.stream_ending"})
        foreign = [m for m in added if m.split(".")[0] not in sys.stdlib_module_names]
        print(foreign)
        raise SystemExit(1 if foreign else 0)
    """)
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=120,
                          check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
