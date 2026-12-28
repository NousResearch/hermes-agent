"""Hypothesis properties for the pure compaction pipeline invariants (zero mocks).

Every case drives the shipped code: a real ``ContextCompressor`` (the summary model is the only stand-in,
answered through the ``_call_summary_llm`` seam the e2e harness uses), the real archive-list renderer and
stripper, the real prune and the real assembly. The invariants:

1. Bounded output: an archive list never exceeds its cap and still round-trips through the stripper; the
   previous summary and the new turns share ONE summarizer input cap; a model-written summary body is
   capped however long the model writes.
2. Immutable spans: no prune stubs a row of the protected head (``protect_first_n``), and the proactive /
   cold prune never shortens a row of the turn a signed thinking block or encrypted reasoning item replays
   against.
3. Provenance: a tool result that quotes the summary prefix is never a summary; a tool result is labelled
   with the nearest preceding call carrying its id (ids repeat); compacting the same in-flight turn again
   and again restates its request at most once after the summary; no ``session_search`` pointer is written
   for a session whose toolset lacks the tool.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, Optional

from hypothesis import HealthCheck, given, settings, strategies as st

from agent.compaction.stubs import carries_signed_reasoning, signed_replay_span, tool_calls_by_result_index
from agent.compaction.summary import summary_output_cap
from agent.context_compressor import SUMMARY_PREFIX, ContextCompressor
from agent.prompt_builder import steer_user_row
from session_rules.turns import (
    _SUMMARY_END_MARKER,
    COMPRESSED_SUMMARY_METADATA_KEY,
    _content_text_for_contains,
    is_compaction_summary_message,
    stamp_message_uid,
)
from tools.results import (
    ARCHIVE_LIST_HEADING,
    ARCHIVE_LIST_MAX_CHARS,
    archive_list_for_summary,
    bounded_archive_list,
    pruned_archive_refs,
    strip_archive_list,
)

Row = dict[str, Any]
SETTINGS = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
SLOW = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])

_WORD = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=2, max_size=9)
_SENTENCE = st.lists(_WORD, min_size=1, max_size=12).map(" ".join)
_TOOLS = ("read_file", "terminal", "search_files")


# -- the summary model and compressors -------------------------------------------------------------------


class RecordingCompressor(ContextCompressor):
    """The shipped compressor; its one summary-model call returns ``reply`` and records the prompt."""

    reply: str = "## Goal\nContinue the user's current task.\n## Progress\nCondensed deterministically."
    prompts: list[list[Mapping[str, Any]]]

    def _call_summary_llm(self, messages, prompt_started_at, data_use=frozenset()):
        self.prompts.append(list(messages))
        return self.reply


def _compressor(*, tail_mode: str = "lean", first: int = 3, last: int = 2, input_cap: Optional[int] = None,
                reply: Optional[str] = None) -> RecordingCompressor:
    attrs: dict[str, Any] = {}
    if input_cap is not None:
        attrs["_SUMMARY_INPUT_MAX_CHARS"] = input_cap
    cls = type("BoundedCompressor", (RecordingCompressor,), attrs) if attrs else RecordingCompressor
    c = cls(model="test/model", threshold_percent=0.5, protect_first_n=first, protect_last_n=last,
            quiet_mode=True, config_context_length=100_000, tail_mode=tail_mode)
    c.prompts = []
    if reply is not None:
        c.reply = reply
    return c


# -- transcript builders ---------------------------------------------------------------------------------


def _call(call_id: str, name: str, arg: str) -> Row:
    key = {"read_file": "path", "terminal": "command", "search_files": "pattern"}[name]
    return {"role": "assistant", "content": "", "tool_calls": [{
        "id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps({key: arg})}}]}


def _result(call_id: str, body: str) -> Row:
    return {"role": "tool", "tool_call_id": call_id, "content": body}


def _body(seed: str, size: int) -> str:
    unit = f"{seed} line output\n"
    return (unit * (size // len(unit) + 1))[:size]


@st.composite
def _history(draw: st.DrawFn, *, min_rounds: int = 2, max_rounds: int = 8, big: bool = True) -> list[Row]:
    """User asks, each answered by a tool round (large distinct outputs) and an assistant reply."""
    rows: list[Row] = []
    for i in range(draw(st.integers(min_rounds, max_rounds))):
        name = draw(st.sampled_from(_TOOLS))
        size = draw(st.sampled_from((6_000, 12_000, 20_000) if big else (40, 300, 2_400)))
        rows += [{"role": "user", "content": f"ask {i}: {draw(_SENTENCE)}"},
                 _call(f"h{i}", name, f"target_{i}"), _result(f"h{i}", _body(f"r{i}", size)),
                 {"role": "assistant", "content": f"answer {i}: {draw(_SENTENCE)}"}]
    return rows


# -- 1. bounded archive list -----------------------------------------------------------------------------


_ARCHIVE_NAME = st.builds("session_{}_{}_{}.txt".format, st.integers(0, 10**6), st.sampled_from(_TOOLS),
                          st.text(alphabet="0123456789abcdef", min_size=8, max_size=16))


@SETTINGS
@given(names=st.lists(_ARCHIVE_NAME, min_size=1, max_size=400, unique=True),
       cap=st.integers(300, 12_000), body=_SENTENCE)
def test_archive_list_is_bounded_keeps_the_newest_and_round_trips(names, cap, body):
    paths = [f"~/.hermes/cache/pruned/{name}" for name in names]
    block = bounded_archive_list(paths, cap)
    assert len(block) <= cap
    listed = [line[2:] for line in block.split("\n") if line.startswith("- ") and "cache/pruned/" in line]
    assert listed == paths[len(paths) - len(listed):]  # a suffix: the newest paths
    if block:
        omitted = len(paths) - len(listed)
        assert (f"{omitted:,} older archived output(s) not listed" in block) == (omitted > 0)
    summary = f"{SUMMARY_PREFIX}\n{body}"
    # The next compaction's stripper removes the whole block, overflow line included: nothing re-stacks.
    assert strip_archive_list(summary + block) == summary.rstrip()
    assert {ref.rsplit("/", 1)[-1] for ref in pruned_archive_refs([{"content": block}])} == {
        p.rsplit("/", 1)[-1] for p in listed}


@SETTINGS
@given(names=st.lists(_ARCHIVE_NAME, min_size=1, max_size=600, unique=True))
def test_committed_archive_list_never_exceeds_its_cap(names):
    named = {f"cache/pruned/{name}" for name in names}
    block = archive_list_for_summary(named, [])
    assert block.lstrip().startswith(ARCHIVE_LIST_HEADING)
    assert len(block) <= ARCHIVE_LIST_MAX_CHARS


# -- 1. one summarizer input cap; bounded summary output -------------------------------------------------


def _source_chars(prompt: Sequence[Mapping[str, Any]]) -> int:
    """Characters of everything the summarizer reads except its system instructions."""
    total = 0
    for message in prompt[1:]:
        total += len(_content_text_for_contains(message.get("content")))
        for tc in message.get("tool_calls") or ():
            total += len(tc["function"]["arguments"])
    return total


_INPUT_CAP = 6_000
_PROMPT_SLACK = 1_500  # fixed scaffolding around the material: headers, pointer, language anchor, wrappers


@SLOW
@given(history=_history(min_rounds=1, max_rounds=6), prev=st.integers(0, 3 * _INPUT_CAP),
       mode=st.sampled_from(["lean", "legacy"]))
def test_previous_summary_and_turns_share_one_input_cap(history, prev, mode):
    # The iterative update compress() runs once the transcript holds a summary: previous summary + window.
    c = _compressor(tail_mode=mode, first=1, last=1, input_cap=_INPUT_CAP)
    c._previous_summary = _body("previous summary", prev) if prev else None
    assert c._generate_summary(history) is not None
    assert _source_chars(c.prompts[-1]) <= _INPUT_CAP + _PROMPT_SLACK


@SLOW
@given(history=_history(min_rounds=3, max_rounds=6, big=False), reply_chars=st.integers(10, 200_000))
def test_model_written_summary_is_hard_capped(history, reply_chars):
    c = _compressor(tail_mode="legacy", first=1, last=1, reply="## Goal\n" + _body("verbose summary", reply_chars))
    turns = history
    summary = c._generate_summary(turns)
    assert summary is not None
    cap = summary_output_cap(c._compute_summary_budget(turns))
    assert len(summary) <= len(SUMMARY_PREFIX) + 1 + cap + 600  # prefix + capped body + reinjected markers


# -- 2. immutable protected head ---------------------------------------------------------------------------


@st.composite
def _head_transcripts(draw: st.DrawFn) -> tuple[list[Row], int]:
    first = draw(st.integers(1, 4))
    head: list[Row] = [{"role": "system", "content": "sys"}, {"role": "user", "content": "start the job"}]
    for i in range(2):
        head += [_call(f"p{i}", draw(st.sampled_from(_TOOLS)), f"head_{i}"),
                 _result(f"p{i}", _body(f"head{i}", draw(st.sampled_from((800, 9_000, 30_000)))))]
    return head + draw(_history(min_rounds=4, max_rounds=8)) + [{"role": "user", "content": "now finish"}], first


@SLOW
@given(case=_head_transcripts())
def test_no_prune_stubs_a_protected_head_row(case):
    rows, first = case
    c = _compressor(first=first, last=2)
    head = c._protect_head_size(rows)
    planned, _count = c._prune_outside_protected_head(rows, protect_tail_count=2, protect_tail_tokens=None)
    assert planned[:head] == rows[:head]
    pruned, _ = c.prune_tool_results_only(rows, cold_cache=True)
    assert pruned[:head] == rows[:head]


@SLOW
@given(case=_head_transcripts())
def test_compress_keeps_the_protected_head_verbatim(case):
    rows, first = case
    c = _compressor(first=first, last=2)
    head = c._protect_head_size(rows)
    out = c.compress(rows, force=True)
    if len(out) >= len(rows):
        return  # nothing compacted
    # The system prompt gains the compaction note; every other protected row is kept verbatim.
    assert [(r.get("role"), r.get("content")) for r in out[1:head]] == [
        (r.get("role"), r.get("content")) for r in rows[1:head]]


# -- 2. immutable signed-reasoning replay span ------------------------------------------------------------


_SIGNED = st.sampled_from([
    {"reasoning_details": [{"type": "thinking", "thinking": "plan", "signature": "c2lnbmVk"}]},
    {"reasoning_details": [{"type": "redacted_thinking", "data": "b3BhcXVl"}]},
    {"codex_reasoning_items": [{"type": "reasoning", "id": "rs_1", "encrypted_content": "ZW5jcnlwdGVk"}]},
])


@st.composite
def _signed_turns(draw: st.DrawFn) -> list[Row]:
    rows: list[Row] = [{"role": "system", "content": "sys"}, *draw(_history(min_rounds=3, max_rounds=6))]
    rows.append({"role": "user", "content": "run the long migration"})
    rounds = draw(st.integers(3, 7))
    signed_at = draw(st.integers(0, rounds - 1))
    for i in range(rounds):
        call = _call(f"s{i}", draw(st.sampled_from(_TOOLS)), f"step_{i}")
        if i <= signed_at:
            call.update(draw(_SIGNED))
        rows += [call, _result(f"s{i}", _body(f"step{i}", draw(st.sampled_from((3_000, 12_000)))))]
    return rows


@SLOW
@given(rows=_signed_turns())
def test_cold_prune_never_rewrites_the_signed_replay_span(rows):
    span = signed_replay_span(rows)
    assert span and any(carries_signed_reasoning(rows[i]) for i in span)
    c = _compressor(first=0, last=1)
    pruned, _count = c.prune_tool_results_only(rows, cold_cache=True)
    assert [pruned[i] for i in span] == [rows[i] for i in span]


# -- 3. provenance: quoted summaries, repeated tool-call ids ------------------------------------------------


@SETTINGS
@given(quote=_SENTENCE, role=st.sampled_from(["user", "assistant"]))
def test_a_tool_row_quoting_the_summary_prefix_is_never_a_summary(quote, role):
    quoted = _result("q1", f"{SUMMARY_PREFIX}\n{quote}")
    assert not is_compaction_summary_message(quoted)
    real = {"role": role, "content": f"{SUMMARY_PREFIX}\n{quote}", COMPRESSED_SUMMARY_METADATA_KEY: True}
    assert is_compaction_summary_message(real)


@SLOW
@given(history=_history(min_rounds=3, max_rounds=6), quote=_SENTENCE)
def test_compress_keeps_a_tail_tool_result_that_quotes_a_summary(history, quote):
    quoted = f"{SUMMARY_PREFIX}\n{quote} (from a session dump)"
    rows = [{"role": "system", "content": "sys"}, *history, {"role": "user", "content": "read the old dump"},
            _call("dump", "read_file", "dump.md"), _result("dump", quoted)]
    out = _compressor(first=1, last=2).compress(rows, force=True)
    kept = [i for i, r in enumerate(out) if r.get("role") == "tool" and r.get("tool_call_id") == "dump"]
    assert len(kept) == 1 and out[kept[0]]["content"] == quoted
    assert any("dump" in {tc["id"] for tc in (r.get("tool_calls") or ())} for r in out[:kept[0]])


@st.composite
def _reused_id_rounds(draw: st.DrawFn) -> list[Row]:
    rows: list[Row] = []
    for i in range(draw(st.integers(1, 5))):
        call_id = draw(st.sampled_from(["call_0", "call_1"]))
        rows += [_call(call_id, draw(st.sampled_from(_TOOLS)), f"t{i}"), _result(call_id, f"result {i} ok")]
    return rows


def _nearest_call_names(rows: list[Row]) -> dict[int, str]:
    out: dict[int, str] = {}
    for idx, row in enumerate(rows):
        if row["role"] == "tool":
            prior = next(r for r in reversed(rows[:idx]) if r["role"] == "assistant"
                         and any(tc["id"] == row["tool_call_id"] for tc in r["tool_calls"]))
            out[idx] = prior["tool_calls"][0]["function"]["name"]
    return out


@SETTINGS
@given(rows=_reused_id_rounds())
def test_tool_results_pair_with_the_nearest_preceding_call(rows):
    expected = _nearest_call_names(rows)
    assert {i: name for i, (name, _args) in tool_calls_by_result_index(rows).items()} == expected
    actions = [a for a in _compressor()._fallback_anchors(rows)["completed"] if not a.split(". ", 1)[1].startswith("Called")]
    assert [a.split(". ", 1)[1].split("]", 1)[0].lstrip("[") for a in actions] == list(expected.values())


# -- 3. consecutive compactions restate the in-flight request once ------------------------------------------


def _after_summary_requests(rows: list[Row]) -> str:
    """The user words the model reads after the newest summary (a carrier counts only after its end marker)."""
    idx = max((i for i, r in enumerate(rows) if is_compaction_summary_message(r)), default=-1)
    parts = []
    for i, row in enumerate(rows[max(idx, 0):], max(idx, 0)):
        sidecar = row.get("api_content")
        text = sidecar if isinstance(sidecar, str) and sidecar else _content_text_for_contains(row.get("content"))
        if i == idx:
            text = text.split(_SUMMARY_END_MARKER, 1)[1] if _SUMMARY_END_MARKER in text else ""
        elif row.get("role") != "user":
            continue
        parts.append(text)
    return "\n".join(parts)


@st.composite
def _inflight_turns(draw: st.DrawFn) -> tuple[list[Row], str, str]:
    ask, steer = f"ASK {draw(_SENTENCE)}", f"STEER {draw(_SENTENCE)}"
    rows: list[Row] = [{"role": "system", "content": "sys"}, *draw(_history(min_rounds=0, max_rounds=4, big=False))]
    request = {"role": "user", "content": ask}
    if draw(st.booleans()):
        stamp_message_uid(request)
    rows.append(request)
    rounds = draw(st.integers(1, 8))
    steer_at = draw(st.one_of(st.none(), st.integers(0, rounds - 1)))
    for i in range(rounds):
        if steer_at == i:
            rows.append(steer_user_row(steer))
        rows += [_call(f"w{i}", "terminal", f"step {i}"), _result(f"w{i}", _body(f"w{i}", draw(st.sampled_from((80, 6_000)))))]
    return rows, ask, steer


@SLOW
@given(case=_inflight_turns(), first=st.sampled_from([0, 1, 3]), last=st.sampled_from([1, 2, 6]),
       mode=st.sampled_from(["lean", "legacy"]))
def test_repeated_compactions_never_duplicate_the_in_flight_request(case, first, last, mode):
    rows, ask, steer = case
    c = _compressor(tail_mode=mode, first=first, last=last)
    for _ in range(3):
        rows = c.compress(rows, force=True)
        after = _after_summary_requests(rows)
        assert after.count(ask) <= 1 and after.count(steer) <= 1


# -- 3. no session_search pointer without the tool ---------------------------------------------------------


@SLOW
@given(history=_history(min_rounds=3, max_rounds=6), has_tool=st.booleans())
def test_recovery_pointers_follow_the_session_toolset(history, has_tool):
    c = _compressor(tail_mode="lean", first=1, last=2)
    c.on_session_start("pipeline-invariants")
    c.available_tool_names = frozenset({"read_file", "terminal", *(["session_search"] if has_tool else [])})
    summary = c._augment_summary_lean("## Goal\nkeep going", history)
    demoted = c._demote_stale_tail_tools(history, 0)
    records = [_body(f"rec{i}", 3_000) for i in range(80)]
    sampled, _ = c._sample_summary_records(records, max_chars=20_000, recovery_hint=c._session_search_available())
    texts = [summary, sampled, *(_content_text_for_contains(r.get("content")) for r in demoted)]
    assert any("session_search" in t for t in texts) == has_tool
