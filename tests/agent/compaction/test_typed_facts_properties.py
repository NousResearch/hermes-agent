"""Typed downstream compaction facts (``agent.compaction.facts``) and the surfaces that format them.

Properties, no mocks:

* a committed, deferred or skipped outcome is never an error and its notice carries no failure framing,
  whether built directly or from a real ``hermes.compaction`` attempt record;
* prose that merely contains ``sse`` inside a word ("processed", "assessed") is never classified as a
  stream drop, while a real drop marker still is;
* every ``CompactionEvent`` kind maps onto the ``compacting``/``compacted`` status kinds viewers key on,
  its internal fact dict round-trips unchanged, and its ``status.update`` payload satisfies the gateway's
  declared wire contract (which the internal fact dict does not);
* a count the record does not carry stays ``None`` and the notice omits the token range; a committed
  record keeps its best known trigger label; the notice is formatted from the live fields;
* a fatal failure the user can recover from never recommends ``/new``;
* importing ``agent.compaction.facts`` loads only the standard library (fresh interpreter).
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings, strategies as st

from agent.compaction.facts import (
    ERROR_OUTCOME_KINDS,
    EVENT_KINDS,
    OUTCOME_KINDS,
    CompactionEvent,
    CompactionOutcome,
    ContextSnapshot,
)
from agent.compaction.ui import display
from agent.error_surface import build_error_surface_from_result
from hermes_cli.observability.shared_metrics_contract import COMPRESSION_FAILURE_CLASSES
from tui_gateway.contracts import registry
from tui_gateway.contracts.events import StatusUpdatePayload

REPO = Path(__file__).resolve().parents[3]

BENIGN = ("committed", "deferred", "skipped")
_FAILURE_FRAMING = ("⚠", "❌", "failed", "failure", "error", "aborted")
_REASONS = st.sampled_from(sorted(COMPRESSION_FAILURE_CLASSES | {"", "blocked:cooldown", "manual", "overflow"}))
_TOKENS = st.integers(0, 10**7)


def _framing(notice: str, reason: str) -> str:
    """The notice's own wording: the reason it quotes is a class name, not framing."""
    return (notice.replace(f"({reason})", "") if reason else notice).lower()


def _surface_code(text: str, reason: str = "") -> str:
    surface = build_error_surface_from_result({"failed": True, "error": text, "failure_reason": reason})
    assert surface is not None
    return surface["code"]


@given(kind=st.sampled_from(BENIGN), reason=_REASONS, before=_TOKENS, after=_TOKENS, count=st.integers(0, 50))
def test_benign_outcomes_are_never_errors_and_never_framed_as_failures(
    kind: Any, reason: str, before: int, after: int, count: int,
) -> None:
    outcome = CompactionOutcome.of(kind, reason=reason, before_tokens=before, after_tokens=after,
                                   compression_count=count)
    assert outcome.is_error is False
    with pytest.raises(ValueError):
        CompactionOutcome(kind, reason, before, after, count, True)
    notice = display.compaction_outcome_notice(outcome)
    assert not any(word in _framing(notice, reason) for word in _FAILURE_FRAMING), notice
    # A client that classifies the notice as error text never reads it as a dropped stream.
    assert _surface_code(notice) != "stream_drop"
    assert outcome.event_kind == ("compacted" if kind == "committed" else kind)


@given(kind=st.sampled_from(sorted(ERROR_OUTCOME_KINDS)), reason=_REASONS)
def test_failed_outcomes_are_errors_framed_as_failures(kind: Any, reason: str) -> None:
    outcome = CompactionOutcome.of(kind, reason=reason)
    assert outcome.is_error is True
    with pytest.raises(ValueError):
        CompactionOutcome(kind, reason, 0, 0, 0, False)
    assert display.compaction_outcome_notice(outcome).startswith("⚠ Compression failed")
    assert outcome.event_kind == "failed"


@given(kind=st.text(max_size=12).filter(lambda k: k not in OUTCOME_KINDS))
def test_unknown_outcome_kinds_are_refused(kind: str) -> None:
    with pytest.raises(ValueError):
        CompactionOutcome.of(kind)  # ty: ignore[invalid-argument-type]


_RECORDS = st.fixed_dictionaries({
    "commit_status": st.sampled_from(["committed", "aborted", "blocked", "failed", "skipped", "unknown", None]),
    "failure_class": st.one_of(st.none(), st.sampled_from(sorted(COMPRESSION_FAILURE_CLASSES | {
        "blocked:cooldown", "summary_server_failure", "exception:ValueError"}))),
    "history_rewritten": st.sampled_from([None, True, False]),
    "trigger_source": st.sampled_from([None, "auto", "manual", "overflow", "preflight"]),
    "tokens_before": st.one_of(st.none(), _TOKENS),
    "tokens_after": st.one_of(st.none(), _TOKENS),
})


@given(record=_RECORDS, count=st.one_of(st.none(), st.integers(0, 50)))
def test_attempt_records_become_typed_outcomes_without_misclassified_deferrals(
    record: dict[str, Any], count: Any,
) -> None:
    payload = display.attempt_payload(record, compression_count=count)
    outcome = display.compaction_outcome(payload)
    benign = payload["outcome"] in {"committed", "blocked", "skipped", "aborted"}
    assert outcome.is_error is (not benign)
    if payload["outcome"] == "blocked":
        assert outcome.kind == "deferred"
    # An unmeasured count stays unknown: never an invented zero.
    assert (outcome.before_tokens, outcome.after_tokens) == (payload["tokens_before"], payload["tokens_after"])
    assert outcome.compression_count == count
    notice = display.compaction_outcome_notice(outcome)
    assert ("~0 → ~0" in notice) is (outcome.kind == "committed" and outcome.before_tokens == 0
                                      and outcome.after_tokens == 0)
    if outcome.kind == "committed":
        assert "unknown" not in notice
        if record["trigger_source"] == "auto":
            assert outcome.reason == "auto"
    if benign:
        assert not any(word in _framing(notice, outcome.reason) for word in _FAILURE_FRAMING)
        assert _surface_code(notice) != "stream_drop"


def test_records_without_counts_keep_them_unknown_and_omit_the_token_range() -> None:
    """``provider_native_payload`` and ``prune_payload`` are the real producers of count-less records."""
    native = display.compaction_outcome(display.provider_native_payload(session_id="s"))
    assert (native.before_tokens, native.after_tokens, native.compression_count) == (None, None, None)
    assert display.compaction_outcome_notice(native) == "Compressed (provider)."
    auto = display.compaction_outcome(display.attempt_payload(
        {"commit_status": "committed", "trigger_source": "auto", "route": "codex_app_server"}))
    assert (auto.reason, display.compaction_outcome_notice(auto)) == ("auto", "Compressed (auto).")
    pruned = display.compaction_outcome(display.prune_payload(
        session_id="s", tokens_before=9000, tokens_after=4000, messages=3, tool_results_pruned=2))
    assert pruned.compression_count is None
    assert display.compaction_outcome_notice(pruned) == "Compressed (proactive_prune): ~9,000 → ~4,000 tokens"
    event = display.compaction_event(native, mode="native", timestamp=1.0)
    assert (event.before_tokens, event.after_tokens) == (None, None)
    assert CompactionEvent.from_fact(json.loads(json.dumps(event.to_fact()))) == event


@given(before=_TOKENS, after=_TOKENS, new_after=_TOKENS, reason=_REASONS)
def test_the_notice_follows_replaced_fields(before: int, after: int, new_after: int, reason: str) -> None:
    outcome = CompactionOutcome.of("committed", reason=reason, before_tokens=before, after_tokens=after)
    changed = dataclasses.replace(outcome, after_tokens=new_after)
    assert display.compaction_outcome_notice(changed).endswith(f"~{before:,} → ~{new_after:,} tokens")
    assert not hasattr(changed, "display_notice")


@pytest.mark.parametrize(("reason", "advice"), [
    ("summary_auth_failure", "credentials, permissions and quota, then retry with /compress."),
    ("empty_transcript", "You can continue this conversation unchanged."),
])
def test_recoverable_fatal_failures_do_not_recommend_a_new_session(reason: str, advice: str) -> None:
    payload = display.attempt_payload({"commit_status": "failed", "failure_class": reason})
    outcome = display.compaction_outcome(payload)
    assert outcome.kind == "failed_fatal"
    notice = display.compaction_outcome_notice(outcome)
    assert notice.endswith(advice) and "/new" not in notice
    transient = display.compaction_outcome(
        display.attempt_payload({"commit_status": "failed", "failure_class": "summary_network_failure"}))
    assert display.compaction_outcome_notice(transient).endswith("Run /compress to retry.")
    assert display.compaction_outcome_notice(CompactionOutcome.of("failed_fatal", reason="other")).endswith(
        "Run /new to start a fresh session.")


# Words that contain "sse" without naming an SSE stream, plus neutral filler.
_SSE_INSIDE = ["processed", "assessed", "passes", "classes", "possess", "lesser", "assessment", "PROCESSED",
               "Assessed", "dressed", "ASSESSMENT", "obsessed", "addressed", "compression"]
_FILLER = ["the", "context", "was", "reply", "tokens", "under", "threshold", "deferred", "request", "summary",
           "model", "answer", "empty", "late", "42"]
_PROSE = st.lists(st.sampled_from(_SSE_INSIDE + _FILLER), min_size=1, max_size=12).flatmap(
    lambda words: st.lists(st.sampled_from([" ", ", ", ". ", "\n", " - "]), min_size=len(words),
                           max_size=len(words)).map(lambda seps: "".join(w + s for w, s in zip(words, seps))))
_DROP_MARKERS = st.sampled_from(["SSE stream interrupted", "sse: unexpected eof", "httpx_sse.SSEError: decode",
                                 "mid-stream abort", "peer closed connection", "Stream ended prematurely"])


@given(prose=_PROSE, reason=st.sampled_from(["", "upstream_glitch"]))
def test_words_containing_sse_are_never_a_stream_drop(prose: str, reason: str) -> None:
    assert _surface_code(prose, reason) != "stream_drop"
    surface = build_error_surface_from_result({"failed": True, "error": prose, "failure_reason": reason})
    assert surface is not None and surface["layer"] != "streaming"


@given(prose=_PROSE, marker=_DROP_MARKERS)
def test_a_real_stream_drop_marker_is_still_a_stream_drop(prose: str, marker: str) -> None:
    assert _surface_code(f"{prose} {marker}") == "stream_drop"


_EVENTS = st.builds(
    CompactionEvent, kind=st.sampled_from(sorted(EVENT_KINDS)), mode=st.sampled_from(["auto", "manual", "native"]),
    reason=st.text(max_size=20), before_tokens=st.one_of(st.none(), _TOKENS),
    after_tokens=st.one_of(st.none(), _TOKENS),
    timestamp=st.floats(min_value=0, max_value=4e9, allow_nan=False, allow_infinity=False),
)


@given(event=_EVENTS, text=st.text(min_size=1, max_size=40).filter(str.strip))
def test_event_facts_round_trip_and_status_updates_meet_the_gateway_contract(
    event: CompactionEvent, text: str,
) -> None:
    assert CompactionEvent.from_fact(json.loads(json.dumps(event.to_fact()))) == event
    wire = event.status_update(text)
    # The TUI and Desktop key on exactly these two status kinds; any terminal edge closes "compacting" and
    # names what the attempt left behind, so a viewer can style a failure as one.
    if event.kind == "compacting":
        assert wire == {"kind": "compacting", "text": text}
    else:
        assert wire == {"kind": "compacted", "text": text, "outcome": event.kind}
    # The declared ``status.update`` contract the gateway checks every emit against (strict under test).
    StatusUpdatePayload.model_validate(wire)
    registry.check_payload("status.update", wire)
    # The internal fact dict is not a wire message: the contract refuses it.
    with pytest.raises(Exception, match="text|extra"):
        StatusUpdatePayload.model_validate({"kind": event.status_kind, "compaction": event.to_fact()})


@pytest.mark.parametrize("text", ["", "   ", "\n"])
def test_status_updates_refuse_text_viewers_would_drop(text: str) -> None:
    """The TUI returns before reading ``kind`` when ``text`` is empty, so the edge would be lost."""
    with pytest.raises(ValueError):
        CompactionEvent("compacted", "auto", "", None, None, 0.0).status_update(text)


@given(kind=st.sampled_from(sorted(OUTCOME_KINDS)), reason=_REASONS, ts=st.floats(0, 4e9))
def test_outcomes_report_as_the_matching_terminal_event(kind: Any, reason: str, ts: float) -> None:
    outcome = CompactionOutcome.of(kind, reason=reason)
    event = display.compaction_event(outcome, mode="auto", timestamp=ts)
    assert event.kind == outcome.event_kind
    assert event.status_kind == "compacted"
    assert event.kind != "failed" or outcome.is_error


@given(kind=st.text(max_size=12).filter(lambda k: k not in EVENT_KINDS))
def test_unknown_event_kinds_are_refused(kind: str) -> None:
    with pytest.raises(ValueError):
        CompactionEvent(kind, "auto", "", None, None, 0.0)  # ty: ignore[invalid-argument-type]


def test_facts_are_frozen() -> None:
    facts = (CompactionOutcome.of("deferred"), CompactionEvent("compacting", "auto", "", None, None, 0.0),
             ContextSnapshot(1, 2, 1, 0.5, 0, "compressor"))
    for fact in facts:
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(fact, "prompt_tokens" if isinstance(fact, ContextSnapshot) else "kind", "x")




@settings(max_examples=60, deadline=None)
@given(shown=st.one_of(st.none(), st.integers(-10, 2_000_000)), window=st.integers(1, 2_000_000),
       count=st.integers(0, 50), awaiting=st.booleans())
def test_context_snapshot_matches_the_usage_fields(shown: Any, window: int, count: int, awaiting: bool) -> None:
    from agent.compaction.context_compressor import ContextCompressor

    compressor = ContextCompressor(model="gpt-4o", config_context_length=window, quiet_mode=True)
    compressor.context_length = window
    compressor.last_prompt_tokens, compressor.compression_count = shown, count
    compressor.awaiting_real_usage_after_compression = awaiting
    snapshot = display.engine_snapshot(compressor)
    assert snapshot is not None
    fields = display.context_usage_fields(compressor)
    assert fields == snapshot.usage_fields()
    assert (snapshot.context_window, snapshot.compression_count) == (window, count)
    assert snapshot.threshold_tokens == compressor.threshold_tokens
    if awaiting:  # the last reading priced the pre-compaction prompt: no surface may show it
        assert snapshot.prompt_tokens == 0 and fields == {}
        return
    if not snapshot.has_reading:
        assert fields == {}
        return
    assert snapshot.usage_ratio == snapshot.prompt_tokens / snapshot.context_window
    assert fields["context_used"] == min(snapshot.prompt_tokens, snapshot.context_window)
    assert fields["context_max"] == snapshot.context_window


def test_facts_module_imports_only_the_standard_library() -> None:
    """A fresh interpreter: everything ``agent.compaction.facts`` adds to ``sys.modules`` is stdlib."""
    code = textwrap.dedent("""
        import sys
        import agent.compaction
        before = set(sys.modules)
        import agent.compaction.facts
        added = sorted(set(sys.modules) - before - {"agent.compaction.facts"})
        foreign = [m for m in added if m.split(".")[0] not in sys.stdlib_module_names]
        print(foreign)
        raise SystemExit(1 if foreign else 0)
    """)
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=120,
                          check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
