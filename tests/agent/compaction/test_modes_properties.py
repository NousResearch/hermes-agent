"""Property tests for the three compaction modes, against the real modules and plain data (no mocks).

* ``modes.native``: the native threshold resolver, pre-checkpoint pruning, interim-item merging, the
  rejection classifier, the new-checkpoint detector and the Codex app-server cooldown reader.
* ``modes.manual``: the shared ``/compress`` argument parser and the result accounting every surface renders.
* ``modes.prepared``: window identity matching (a window planned on a transcript splices into that
  transcript and any extension of it, never into one whose covered messages changed) and the saved-row
  round trip a closed chat's summary takes.
"""

from __future__ import annotations

from typing import Any

from hypothesis import HealthCheck, assume, given, settings, strategies as st

from agent.compaction.modes import manual, native, prepared

SETTINGS = settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_SESSION = "S1"

# --- native -----------------------------------------------------------------------------------------------

_text = st.text(alphabet=st.characters(codec="utf-8", exclude_categories=("Cs",)), max_size=60)
_ascii = st.text(alphabet="abcdefghij klmnop", min_size=1, max_size=200)


@st.composite
def _checkpoint(draw: st.DrawFn) -> dict[str, Any]:
    return {"type": "compaction", "id": f"cp{draw(st.integers(0, 50))}", "encrypted_content": "enc-" + draw(_ascii)}


@st.composite
def _pre_item(draw: st.DrawFn) -> dict[str, Any]:
    kind = draw(st.sampled_from(["user", "assistant", "function_call", "empty_cp"]))
    if kind == "function_call":
        return {"type": "function_call", "call_id": "c1", "name": "t", "arguments": "{}"}
    if kind == "empty_cp":  # an unusable checkpoint never anchors a rebuild
        return {"type": "compaction", "encrypted_content": "   "}
    return {"type": "message", "role": kind, "content": draw(_ascii)}


@st.composite
def _responses_input(draw: st.DrawFn) -> tuple[list[dict[str, Any]], int, int]:
    """Items with a contiguous usable-checkpoint run at a drawn position; returns (items, first_cp, last_cp)."""
    pre = draw(st.lists(_pre_item(), max_size=12))
    run = draw(st.lists(_checkpoint(), min_size=1, max_size=3))
    post = draw(st.lists(_pre_item().filter(lambda item: item.get("type") != "compaction"), max_size=6))
    return pre + run + post, len(pre), len(pre) + len(run) - 1


@SETTINGS
@given(configured=st.one_of(st.none(), st.booleans(), st.integers(-5, 400_000), st.floats(allow_nan=False), _text),
       local=st.one_of(st.none(), st.booleans(), st.integers(-5, 400_000)))
def test_native_threshold_never_exceeds_the_local_trigger_and_is_never_a_bool(configured, local):
    threshold = native.resolve_compact_threshold(configured, local)
    assert isinstance(threshold, int) and not isinstance(threshold, bool) and threshold > 0
    positive_local = isinstance(local, int) and not isinstance(local, bool) and local > 0
    if positive_local:
        upper = max(1_024, local - native.LOCAL_TRIGGER_SAFETY_MARGIN if local > native.LOCAL_TRIGGER_SAFETY_MARGIN
                    else int(local * 0.8))
        assert 1_024 <= threshold <= upper
    explicit = isinstance(configured, int) and not isinstance(configured, bool) and configured > 0
    if not explicit:
        assert threshold == (upper if positive_local else native.DEFAULT_COMPACT_THRESHOLD)
    elif not positive_local:
        assert threshold == configured


@SETTINGS
@given(items=st.lists(_pre_item().filter(lambda item: item.get("encrypted_content") != "   "), max_size=12))
def test_native_prune_leaves_input_without_a_usable_checkpoint_untouched(items):
    assert native.prune_pre_checkpoint_items(items) is items


@SETTINGS
@given(data=_responses_input(), user_budget=st.integers(0, 400), summary_budget=st.integers(0, 400))
def test_native_prune_leads_with_the_newest_checkpoint_run_and_keeps_later_items_verbatim(data, user_budget,
                                                                                         summary_budget):
    items, first_cp, last_cp = data
    out = native.prune_pre_checkpoint_items(items, user_budget, summary_budget)
    run, post = items[first_cp:last_cp + 1], items[last_cp + 1:]
    assert out[:len(run)] == run
    assert out[len(out) - len(post):] == post if post else True
    retained = out[len(run):len(out) - len(post)]
    pre = items[:first_cp]
    # Retained items are pre-checkpoint user asks (whole or a prefix of their text), in their original order.
    cursor = 0
    for item in retained:
        assert item.get("role") == "user"
        while cursor < len(pre) and not (pre[cursor].get("role") == "user"
                                         and pre[cursor]["content"].startswith(item["content"])):
            cursor += 1
        assert cursor < len(pre), item
        cursor += 1
    assert sum(native._approx_tokens(item["content"]) for item in retained) <= max(user_budget, 0)


@SETTINGS
@given(data=_responses_input())
def test_native_prune_is_idempotent(data):
    items, _first, _last = data
    once = native.prune_pre_checkpoint_items(items)
    assert native.prune_pre_checkpoint_items(once) == once


@SETTINGS
@given(prior=st.lists(st.one_of(_checkpoint(), _pre_item()), max_size=6),
       new=st.lists(st.one_of(_checkpoint(), _pre_item()), max_size=6))
def test_native_merge_keeps_every_new_item_last_and_prior_checkpoints_only_when_new_has_none(prior, new):
    merged = native.merge_interim_reasoning_items(prior, new)
    assert merged[len(merged) - len(new):] == new if new else True
    carried = merged[:len(merged) - len(new)]
    if native.has_compaction_checkpoint(new):
        assert not any(item.get("type") == "compaction" for item in carried)
    else:
        assert [i for i in carried if i.get("type") == "compaction"] == [i for i in prior if i.get("type") == "compaction"]


@SETTINGS
@given(text=_text, status=st.one_of(st.none(), st.integers(100, 599)),
       field=st.sampled_from(["context_management", "compact_threshold", ""]),
       marker=st.sampled_from(["unknown", "unsupported", "invalid", "", "temporarily"]))
def test_native_rejection_needs_the_field_rejection_language_and_a_400(text, status, field, marker):
    error = f"{text} {field} {marker}"
    verdict = native.is_native_compaction_rejection(error, status)
    lowered = error.lower()
    if verdict:
        assert "context_management" in lowered or "compact_threshold" in lowered
        assert status in (None, 400)
        assert any(m in lowered for m in native._REJECTION_MARKERS)
    elif field and marker in ("unknown", "unsupported", "invalid") and status in (None, 400):
        raise AssertionError(f"structured rejection not recognised: {error!r} {status!r}")


@SETTINGS
@given(rows=st.lists(st.lists(st.one_of(_checkpoint(), _pre_item()), max_size=4), max_size=5))
def test_native_new_checkpoint_detection_is_irreflexive_and_sees_an_added_payload(rows):
    messages = [{"role": "assistant", "content": "a", "codex_reasoning_items": items} for items in rows]
    assert native.has_new_native_compaction_checkpoint(messages, messages) is False
    added = messages + [{"role": "assistant", "content": "b", "codex_reasoning_items": [
        {"type": "compaction", "encrypted_content": "fresh-payload-never-drawn"}]}]
    assert native.has_new_native_compaction_checkpoint(messages, added) is True


class _Compressor:
    """A ``CooldownEngine`` stand-in that reports a cooldown state, or raises, like the summariser's getter."""

    _consecutive_timeout_failures = 0
    _fallback_compression_streak = 0

    def __init__(self, state: Any) -> None:
        self.state = state

    def get_active_compression_failure_cooldown(self, refresh: bool = False) -> Any:
        if isinstance(self.state, Exception):
            raise self.state
        return self.state

    def _record_compression_failure_cooldown(self, cooldown_seconds: float, error: Any) -> None: ...

    def _clear_compression_failure_cooldown(self) -> None: ...

    def lift_structural_backoff_if_grown(self, n_messages: int) -> None: ...

    def record_timeout_failure(self, error: str, failure_kind: str = "timeout") -> None: ...

    def _record_structural_no_op(self, reason: str, n_messages: int = 0) -> None: ...

    def _automatic_compression_blocked(self, *, ignore_cooldown: bool = False) -> bool:
        return False

    def _compression_block_reason(self, *, ignore_cooldown: bool = False) -> Any:
        return None


class _Agent:
    def __init__(self, compressor: Any) -> None:
        self.context_compressor = compressor


@SETTINGS
@given(state=st.one_of(
    st.none(), st.just({}), st.builds(dict, remaining_seconds=st.one_of(
        st.none(), st.floats(allow_nan=False, allow_infinity=False, min_value=-1e6, max_value=1e6),
        st.integers(-1000, 1000), _text)),
    st.just(RuntimeError("store down"))))
def test_codex_cooldown_is_never_negative_and_never_raises(state):
    remaining = native._codex_compaction_cooldown_remaining(_Agent(_Compressor(state)))
    assert isinstance(remaining, float) and remaining >= 0.0
    raw = state.get("remaining_seconds") if isinstance(state, dict) else None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
        assert remaining == float(raw)


def test_codex_cooldown_is_zero_without_a_cooldown_getter():
    assert native._codex_compaction_cooldown_remaining(_Agent(None)) == 0.0
    assert native._codex_compaction_cooldown_remaining(_Agent(object())) == 0.0


# --- manual -----------------------------------------------------------------------------------------------

_word = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=8)
_flag = st.sampled_from(["--preview", "--dry-run", "--DRYRUN", "--aggressive", "--Aggressive"])


@SETTINGS
@given(words=st.lists(_word, max_size=5), flags=st.lists(_flag, max_size=4), data=st.data())
def test_manual_flags_parse_anywhere_and_never_leak_into_the_focus_topic(words, flags, data):
    tokens = list(words)
    for flag in flags:
        tokens.insert(data.draw(st.integers(0, len(tokens))), flag)
    request = manual.parse_compress_args(" ".join(tokens))
    assert request.preview == any(f.lower() != "--aggressive" for f in flags)
    assert request.aggressive == any(f.lower() == "--aggressive" for f in flags)
    assert manual.parse_compress_args(" ".join(words)) == manual.CompressRequest(
        partial=request.partial, keep_last=request.keep_last, focus_topic=request.focus_topic)
    if request.focus_topic:
        assert not any(flag.lower() in request.focus_topic.lower().split() for flag in flags)


_summary = st.one_of(st.none(), st.fixed_dictionaries({}, optional={
    "noop": st.booleans(), "aborted": st.booleans(), "refused_would_grow": st.booleans(),
    "headline": st.one_of(st.none(), _word), "token_line": st.one_of(st.none(), _word),
    "note": st.one_of(st.none(), _word)}))


@SETTINGS
@given(status=st.sampled_from(["preview", "compressed", "lock_skipped", "nothing_to_do"]),
       before=st.integers(0, 20), after=st.integers(0, 20), summary=_summary, prefix=st.sampled_from(["", "> "]))
def test_manual_result_removes_messages_only_when_it_committed(status, before, after, summary, prefix):
    result = manual.CompressResult(status, [{"role": "user"}] * before, [{"role": "user"}] * after, 0, 0,
                                   manual.CompressRequest(), lines=["l1", "l2"], summary=summary)
    assert result.committed == (status == "compressed" and manual.summary_committed(summary))
    assert result.removed == (before - after if result.committed else 0)
    if status != "lock_skipped":
        lines = manual.render_compress_result(result, prefix=prefix)
        assert all(line.startswith(prefix) and line[len(prefix):] for line in lines)


@SETTINGS
@given(summary=_summary)
def test_manual_summary_commits_only_without_a_noop_abort_or_refusal(summary):
    expected = bool(summary) and not any(summary.get(k) for k in ("noop", "aborted", "refused_would_grow"))
    assert manual.summary_committed(summary) is expected


# --- prepared ---------------------------------------------------------------------------------------------


@st.composite
def _transcript(draw: st.DrawFn) -> list[dict[str, Any]]:
    n = draw(st.integers(1, 14))
    rows: list[dict[str, Any]] = []
    for idx in range(n):
        role = draw(st.sampled_from(["user", "assistant", "tool"]))
        row: dict[str, Any] = {"role": role, "content": f"{role}-{idx}-" + draw(_word)}
        if role == "tool":
            row["tool_call_id"] = f"call{idx}"
        if draw(st.booleans()):
            row["message_uid"] = f"uid-{idx}-{draw(st.integers(0, 3))}"
        rows.append(row)
    return rows


@st.composite
def _window(draw: st.DrawFn) -> tuple[list[dict[str, Any]], prepared._Window]:
    messages = draw(_transcript())
    end = draw(st.integers(1, len(messages)))
    start = draw(st.integers(0, end - 1))
    return messages, prepared._Window(_SESSION, start, end, prepared.prefix_identities(messages, end))


def _code(miss: Any) -> str:
    assert miss is not None
    return miss.code


@SETTINGS
@given(planned=_window(), extra=_transcript())
def test_prepared_window_matches_its_transcript_and_any_extension(planned, extra):
    messages, window = planned
    assert prepared._mismatch(window, messages, _SESSION, window.compress_start) is None
    assert prepared._mismatch(window, messages + extra, _SESSION, window.compress_start) is None


@SETTINGS
@given(planned=_window(), other=st.integers(0, 20))
def test_prepared_window_never_matches_another_session_head_or_a_shorter_transcript(planned, other):
    messages, window = planned
    assert _code(prepared._mismatch(window, messages, "S2", window.compress_start)) == "other_session"
    shorter = messages[:window.compress_end - 1]
    assert _code(prepared._mismatch(window, shorter, _SESSION, window.compress_start)) == "transcript_shorter"
    assume(other != window.compress_start)
    assert _code(prepared._mismatch(window, messages, _SESSION, other)) == "head_moved"


@SETTINGS
@given(planned=_window(), data=st.data())
def test_prepared_window_never_matches_when_a_covered_message_changes(planned, data):
    messages, window = planned
    idx = data.draw(st.integers(0, window.compress_end - 1))
    changed = [dict(m) for m in messages]
    change = data.draw(st.sampled_from(["role", "uid", "text"]))
    row = changed[idx]
    if change == "role":
        row["role"] = {"user": "assistant", "assistant": "user", "tool": "user"}[row["role"]]
        row.pop("tool_call_id", None)
    elif change == "uid":
        assume("message_uid" in row)
        row["message_uid"] += "-other"
    else:
        assume(row["role"] != "tool")
        row["content"] += " edited"
    assert _code(prepared._mismatch(window, changed, _SESSION, window.compress_start)) == {"role": "shape_changed", "uid": "rewound", "text": "text_changed"}[change]


@SETTINGS
@given(planned=_window(), summary=_word, body=_word,
       telemetry=st.dictionaries(_word, st.one_of(st.integers(), _word), max_size=3))
def test_prepared_saved_row_round_trips_and_restores_as_restored(planned, summary, body, telemetry):
    messages, window = planned
    entry = prepared.PreparedSummary(window.session_id, window.compress_start, window.compress_end,
                                     window.identities, summary, body, telemetry=telemetry)
    back = prepared._from_saved_row(prepared._saved_row(entry))
    assert back is not None and back.restored is True
    assert (back.session_id, back.compress_start, back.compress_end, back.identities, back.summary, back.body,
            back.telemetry) == (entry.session_id, entry.compress_start, entry.compress_end, entry.identities,
                                entry.summary, entry.body, entry.telemetry)
    assert prepared._mismatch(back, messages, _SESSION, window.compress_start) is None


@SETTINGS
@given(planned=_window(), drop=st.integers(1, 3), version=st.integers(-2, 5))
def test_prepared_saved_row_with_missing_identities_or_another_version_is_refused(planned, drop, version):
    _messages, window = planned
    row = prepared._saved_row(prepared.PreparedSummary(window.session_id, window.compress_start, window.compress_end,
                                                       window.identities, "s", "b"))
    assert prepared._from_saved_row({**row, "identities": row["identities"][:-drop]}) is None
    if version != row["version"]:
        assert prepared._from_saved_row({**row, "version": version}) is None
    assert prepared._from_saved_row(None) is None
