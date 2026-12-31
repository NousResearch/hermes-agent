"""Hypothesis properties for ``agent.compaction.ui.display`` formatting (no mocks).

Compaction records keep a closed, stable shape for any attempt record; the ``/context`` grid always
renders the full window and never hides a nonzero category; occupancy fields stay inside the window;
``/compress`` feedback always answers with the same keys, describes the counts it was given and
never shows provider error text unredacted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hypothesis import given, settings, strategies as st

from agent.compaction.ui import display

_TRIGGERS, _TRIGGER_CLASSES, _TRIGGER_CLASS_VALUES, _OVERFLOW_REASONS = display._trigger_vocabulary()
_ANY = st.one_of(st.none(), st.booleans(), st.integers(-10**6, 10**9), st.text(max_size=24),
                 st.floats(allow_nan=False, allow_infinity=False))
_CLOSED_TEXT = {
    "commit_status": ["committed", "aborted", "failed", "skipped", "blocked", "unknown", "weird"],
    "trigger_source": ["auto", "manual", "overflow", "provider", "unknown", "pre_api", "made_up", ""],
    "route": ["codex_app_server", "chat", ""],
    "split_status": ["not_applicable", "in_place_committed", "rotated_committed", "failed_not_indexed", "aborted",
                     "other_status"],
    "method": ["llm_summary", "aux_fallback_main", "deterministic_fallback", "provider", "none", "new_method"],
    "overflow_reason": [*sorted(_OVERFLOW_REASONS), "rate_limit", ""],
    "failure_class": ["exception:ValueError", "rollback:KeyError", "would_grow", "no_progress", "blocked:cooldown",
                      "plugin_specific", ""],
}
_INT_KEYS = sorted(display._ATTEMPT_INTS)


@st.composite
def _records(draw: Any) -> dict[str, Any]:
    record: dict[str, Any] = {}
    for key, values in _CLOSED_TEXT.items():
        if draw(st.booleans()):
            record[key] = draw(st.one_of(st.sampled_from(values), _ANY))
    for key in draw(st.lists(st.sampled_from(_INT_KEYS), unique=True)):
        record[key] = draw(_ANY)
    record["history_rewritten"] = draw(st.sampled_from([True, False, None, "yes"]))
    record["has_focus_topic"] = draw(st.sampled_from([True, False, None, 1]))
    record["attempt_id"] = draw(st.sampled_from([None, "", "a1"]))
    return record


@given(record=_records(), count=_ANY)
def test_attempt_payload_has_a_closed_stable_shape(record: dict[str, Any], count: Any) -> None:
    payload = display.attempt_payload(record, compression_count=count)
    assert tuple(payload) == display._FIELDS
    assert payload["harness"] == "hermes"
    assert payload["kind"] in display._KINDS and payload["scope"] in display._SCOPES
    assert payload["method"] in display._METHODS | {"other"}
    assert payload["trigger"] in _TRIGGERS | {"other"}
    assert payload["trigger_class"] in _TRIGGER_CLASS_VALUES | {"auto"}
    assert payload["outcome"] in display._OUTCOMES | {"other"}
    assert payload["overflow_reason"] in _OVERFLOW_REASONS | {None, "other"}
    assert payload["split_status"] in display._SPLIT_STATUSES | {None, "other"}
    assert payload["failure_class"] in display._failure_classes() | {"none", "other"}
    assert isinstance(payload["attempt_id"], str) and payload["attempt_id"]
    for key in (*display._ATTEMPT_INTS.values(), "compression_count"):
        value = payload[key]
        assert value is None or (isinstance(value, int) and not isinstance(value, bool)), key
    committed = payload["outcome"] == "committed" and payload["scope"] in {"history", "provider"}
    assert display.event_name(payload) == (display.COMPACTION_MARK if committed else display.ATTEMPT_MARK)
    if record.get("history_rewritten") is True:
        assert payload["outcome"] == "committed"


@given(value=st.one_of(_ANY, st.sampled_from(_CLOSED_TEXT["failure_class"])))
def test_failure_class_is_closed_and_idempotent(value: Any) -> None:
    once = display.failure_class(value)
    assert once in display._failure_classes() | {"none", "other"}
    assert display.failure_class(once) == once


_CATEGORY_IDS = st.sampled_from([*display._CATEGORIES, "unknown_category"])


@st.composite
def _grid_payloads(draw: Any) -> dict[str, Any]:
    context_max = draw(st.integers(min_value=0, max_value=400_000))
    # Bias toward tiny categories: a share under half a cell is the case that must still render.
    tokens = st.one_of(st.integers(0, 3), st.integers(0, max(context_max // 50, 1)), st.integers(0, 500_000))
    categories = [{"id": draw(_CATEGORY_IDS), "tokens": draw(tokens)} for _ in range(draw(st.integers(0, 8)))]
    return {"context_max": context_max, "categories": categories}


@given(payload=_grid_payloads())
def test_context_grid_always_renders_the_whole_window(payload: dict[str, Any]) -> None:
    rows = display.render_context_grid(payload)
    assert len(rows) == display._GRID_ROWS
    cells = [cell for row in rows for cell in row.split(" ")]
    assert all(len(row.split(" ")) == display._GRID_COLUMNS for row in rows)
    used = [cell for cell in cells if cell != display._FREE_GLYPH]
    if payload["context_max"] <= 0:
        assert not used
        return
    wanted = 0
    for category in payload["categories"]:
        share = round(category["tokens"] / payload["context_max"] * len(cells))
        wanted += share or (1 if category["tokens"] > 0 else 0)
    assert len(used) == min(wanted, len(cells))
    # A nonzero category is never invisible while the window still has room for it.
    if wanted <= len(cells):
        for category in payload["categories"]:
            if category["tokens"] > 0:
                assert display._glyph(category) in used


@dataclass
class _Compressor:
    last_prompt_tokens: Any = 0
    last_real_prompt_tokens: Any = None
    context_length: Any = 0
    awaiting_real_usage_after_compression: Any = False


_TOKENS = st.one_of(st.none(), st.integers(-1000, 2_000_000))


def _real_compressor(shown: Any, real: Any, window: int, awaiting: Any) -> Any:
    """The built-in compressor holding these ledger readings (the meter reads real engines only)."""
    from agent.compaction.context_compressor import ContextCompressor

    compressor = ContextCompressor(model="gpt-4o", config_context_length=window, quiet_mode=True)
    compressor.context_length = window
    compressor.last_prompt_tokens, compressor.last_real_prompt_tokens = shown, real
    compressor.awaiting_real_usage_after_compression = awaiting
    return compressor


@settings(max_examples=60, deadline=None)
@given(shown=_TOKENS, real=st.one_of(_TOKENS, st.floats(0, 1e6)),
       window=st.integers(1, 2_000_000), awaiting=st.sampled_from([True, False, None, 1]))
def test_context_usage_fields_stay_inside_the_window(shown: Any, real: Any, window: Any, awaiting: Any) -> None:
    compressor = _real_compressor(shown, real, window, awaiting)
    fields = display.context_usage_fields(compressor)
    if awaiting is True or not shown or shown <= 0 or not window:
        assert fields == {}
        return
    assert 0 < fields["context_used"] <= fields["context_max"]
    assert 0 <= fields["context_percent"] <= 100
    assert fields["context_source"] in display._CONTEXT_SOURCES
    assert fields["context_estimated"] is (fields["context_source"] != "provider_usage")


def test_a_duck_typed_engine_has_no_meter() -> None:
    """Only a ``ContextEngine`` is read: a look-alike object yields no occupancy, never a guessed one."""
    assert display.context_usage_fields(_Compressor(5_000, None, 10_000, False)) == {}


_MESSAGES = st.lists(st.fixed_dictionaries({"role": st.sampled_from(["user", "assistant", "tool"]),
                                            "content": st.text(max_size=8)}), max_size=6)
_SECRET = "sk-ant-api03-" + "Q7x" * 16
_STATUSES = st.sampled_from([None, "unchanged", "commit_failed", "committed"])


@dataclass
class _State:
    _last_compress_aborted: Any = False
    _last_compress_refused_would_grow: Any = False
    _last_summary_fallback_used: Any = False
    _last_summary_dropped_count: Any = None
    _last_summary_error: Any = None


@given(before=_MESSAGES, after=_MESSAGES, before_tokens=st.integers(0, 10**7), after_tokens=st.integers(0, 10**7),
       status=_STATUSES, fallback=st.booleans(), aborted=st.booleans(), grow=st.booleans(),
       saved_only=st.booleans(), leak=st.booleans())
def test_manual_compression_feedback_is_total_consistent_and_redacted(
    before: list, after: list, before_tokens: int, after_tokens: int, status: Any, fallback: bool, aborted: bool,
    grow: bool, saved_only: bool, leak: bool,
) -> None:
    error = f"provider said no (key {_SECRET})" if leak else None
    outcome = (display.CompressionOutcome(status, fallback, None, error, saved_only)
               if status is not None else None)
    state = _State(aborted, grow, fallback, None, error)
    result = display.summarize_manual_compression(before, after, before_tokens, after_tokens,
                                                  compression_state=state, outcome=outcome)
    assert set(result) == {"noop", "aborted", "commit_failed", "blocked_by_data_policy", "refused_would_grow",
                           "fallback_used", "headline", "token_line", "note"}
    assert result["headline"] and result["token_line"].startswith("Approx request size: ~")
    text = " ".join(str(result[key]) for key in ("headline", "token_line", "note"))
    assert _SECRET not in text
    assert result["commit_failed"] is (status == "commit_failed")
    if status == "commit_failed":
        assert result["aborted"] is True
        assert result["headline"] == "Compression failed: no messages were removed"
    if result["noop"]:
        assert list(after) == list(before if status in (None, "committed") else after)
    shown_before = len(after) if status not in (None, "committed") else len(before)
    if not result["aborted"] and not result["refused_would_grow"] and not (status and saved_only):
        assert str(shown_before) in result["headline"]


@given(reason=st.one_of(_ANY, st.text(max_size=30).map(lambda t: f"data_policy_denied: {t}")))
def test_aborted_warning_never_claims_messages_were_dropped(reason: Any) -> None:
    warning = display.compression_aborted_warning(reason)
    assert warning.startswith("⚠ Compression ")
    assert "No messages were dropped" in warning
    assert (display.DATA_POLICY_COMPRESSION_NOTE in warning) is display.summary_blocked_by_data_policy(reason)
