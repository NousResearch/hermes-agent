"""Lean compaction makes EXACTLY ONE auxiliary LLM request per attempt.

Contract (#96603 — the per-chunk digest loop made up to 28 extra aux calls
and pushed compactions to 7-11 minutes on slow aux routes):

(a) exactly one ``call_llm`` per compaction attempt in lean mode;
(b) the single response's detailed-session-log section lands in the summary;
(c) an oversized region is EVEN-SAMPLED into the one request's input (with
    explicit elision markers), never split into extra requests;
(d) the LLM-free anchor index and the session_search recovery footer are
    still appended.
"""

import json
from unittest.mock import patch, MagicMock

import pytest

from agent.compaction.context_compressor import (
    ContextCompressor,
    _LEAN_ANCHOR_HEADING,
    _build_anchor_index,
    _LEAN_RECOVERY_HEADING,
    _LEAN_SESSION_LOG_HEADING,
)


def _mk_compressor(**overrides):
    kwargs = dict(
        model="test/model",
        threshold_percent=0.85,
        protect_first_n=2,
        protect_last_n=2,
        quiet_mode=True,
        tail_mode="lean",
    )
    kwargs.update(overrides)
    with patch(
        "agent.compaction.context_compressor.get_model_context_length", return_value=100_000
    ):
        c = ContextCompressor(**kwargs)
        _ = c.context_length
    c._session_id = "sess-lean-1call"
    return c


@pytest.mark.parametrize("previous", [None, "Earlier summary"])
@pytest.mark.parametrize("lean", [True, False])
@pytest.mark.parametrize("size", [500, 60_000])
def test_session_log_shares_the_summary_target(previous, lean, size):
    c = _mk_compressor(tail_mode="lean" if lean else "legacy")
    c._previous_summary = previous
    turns = [{"role": "user", "content": "Keep issue #12345. " * size}]
    budget = c._compute_summary_budget(turns)
    prompt = c._build_summary_prompt("turns", budget, None, "", True)[0]["content"]
    assert f"Target ~{budget} tokens" in prompt
    assert (_LEAN_SESSION_LOG_HEADING in prompt) is lean
    if lean:
        assert f"up to ~{budget // 3} tokens" in prompt


def _llm_response(text):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message = MagicMock()
    resp.choices[0].message.content = text
    return resp


def _big_region(n_rounds=60, tool_chars=6_000):
    """Synthetic compacted region: user + assistant/tool rounds, ~360K chars."""
    turns = [
        {"role": "user", "content": "Please fix PR #12345 in agent/foo.py"},
    ]
    for i in range(n_rounds):
        turns.append({
            "role": "assistant",
            "content": f"Working on step {i}: editing agent/foo.py line {i}",
        })
        turns.append({
            "role": "tool",
            "tool_call_id": f"tc{i}",
            "tool_name": "terminal",
            "content": f"round {i} output: " + ("x" * tool_chars),
        })
    return turns


SUMMARY_BODY = (
    "## Historical Task Snapshot\nUser asked: 'Please fix PR #12345 in agent/foo.py'\n\n"
    "## Goal\nFix the bug.\n\n"
    "## Completed Actions\n1. EDIT agent/foo.py — done [tool: patch]\n\n"
    f"{_LEAN_SESSION_LOG_HEADING}\n- Edited agent/foo.py; PR #12345; ran pytest.\n"
)


def test_branch_and_error_scanners_match_their_patterns():
    """The ``str.find`` scanners yield exactly ``finditer``'s matches: boundaries, overlaps, cut tails."""
    import random

    from agent.compaction.anchors import _BRANCH, _ERROR, _branch_matches, _error_matches
    parts = ["fix/", "feat/", "ent/", "agent/", "docs", "/", "abc", "x" * 59, "Error", "ValueError", "aError",
             "Exception", "TracebackError", "ENOSPC", "SIGKILL", "_", "9", "é", "ß", " — ", " ", "\n", ":", "y" * 88]
    rnd = random.Random(11)
    for _ in range(4000):
        text = "".join(rnd.choice(parts) for _ in range(rnd.randint(0, 14)))
        for pattern, scan in ((_BRANCH, _branch_matches), (_ERROR, _error_matches)):
            assert [m.span() for m in scan(text)] == [m.span() for m in pattern.finditer(text)], repr(text)


def test_file_anchors_skip_long_nonmatches_without_losing_paths():
    # Repeated word boundaries used to make a failed search restart at every slash.
    text = 'ab/' * 8192 + 'miss.txt 路径/a.py ../lib/b.ts 路径/a.py x/a.md/y.rs'
    result = _build_anchor_index([{'role': 'assistant', 'content': text}])
    assert 'files: 路径/a.py(x2), x/a.md/y.rs, lib/b.ts' in result


class TestLeanSingleAuxiliaryCall:
    def test_exactly_one_call_llm_per_lean_attempt(self):
        c = _mk_compressor()
        turns = _big_region()
        with patch(
            "agent.compaction.context_compressor.call_llm",
            return_value=_llm_response(SUMMARY_BODY),
        ) as main_call, patch(
            "agent.auxiliary_client.call_llm",
            return_value=_llm_response(SUMMARY_BODY),
        ) as aux_call:
            summary = c._generate_summary(turns)
        assert summary is not None
        # THE contract: one auxiliary request per compaction attempt, total.
        assert main_call.call_count + aux_call.call_count == 1


    def test_anchor_index_and_recovery_footer_present(self):
        c = _mk_compressor()
        turns = _big_region(n_rounds=5)
        with patch(
            "agent.compaction.context_compressor.call_llm",
            return_value=_llm_response(SUMMARY_BODY),
        ):
            summary = c._generate_summary(turns)
        assert _LEAN_ANCHOR_HEADING in summary
        assert _LEAN_RECOVERY_HEADING in summary
        assert "session_search" in summary

    def test_oversized_region_sampled_not_split_into_more_requests(self):
        c = _mk_compressor()
        turns = _big_region(n_rounds=120, tool_chars=6_000)  # ~720K chars raw
        with patch(
            "agent.compaction.context_compressor.call_llm",
            return_value=_llm_response(SUMMARY_BODY),
        ) as mock_call:
            c._generate_summary(turns)
        assert mock_call.call_count == 1
        prompt = "\n".join(m["content"] for m in mock_call.call_args.kwargs["messages"])
        # Bounded input with explicit elision markers, not a second request.
        assert len(prompt) <= c._SUMMARY_INPUT_MAX_CHARS + 20_000
        assert "chars elided" in prompt


class TestSampledSummaryInput:
    def test_small_input_passes_through(self):
        records = ["[USER]: abc" * 100] * 3
        assert ContextCompressor._sample_summary_records(records)[0] == "\n\n".join(records)

    def test_sampling_is_bounded_ordered_and_marked(self):
        # Distinct decade markers let us verify oldest-to-newest order and
        # uniform coverage across the whole region.
        # Too many records to keep each above the fair floor, so whole records are sampled.
        records = [f"<seg{i:02d}>" + ("x" * 50_000) for i in range(40)]
        out, _coverage = ContextCompressor._sample_summary_records(records)
        assert len(out) <= ContextCompressor._SUMMARY_INPUT_MAX_CHARS
        assert "chars elided" in out
        seen = [i for i in range(40) if f"<seg{i:02d}>" in out]
        # Coverage reaches past the head AND includes the newest end.
        assert seen == sorted(seen)
        assert any(i >= 20 for i in seen)
        # The newest record anchors the last slice, so its token must be present outright.
        assert "<seg39>" in out

    def test_legacy_mode_keeps_head_tail_bound(self):
        c = _mk_compressor(tail_mode="legacy")
        turns = _big_region(n_rounds=120, tool_chars=6_000)
        with patch(
            "agent.compaction.context_compressor.call_llm",
            return_value=_llm_response("## Historical Task Snapshot\nNone."),
        ) as mock_call:
            c._generate_summary(turns)
        assert mock_call.call_count == 1
        prompt = "\n".join(m["content"] for m in mock_call.call_args.kwargs["messages"])
        assert len(prompt) <= c._SUMMARY_INPUT_MAX_CHARS + 20_000
        # One elided run, in the middle: the oldest and the newest records are kept.
        assert prompt.count("...[records ") == 1
        assert "round 0 output" in prompt and "round 119 output" in prompt and "round 60 output" not in prompt

    @pytest.mark.parametrize("previous_summary", ["", "Earlier work. " * 4_000])
    def test_legacy_mode_input_cap_covers_rebuilt_tool_arguments(self, previous_summary):
        """Arguments cut by the serializer are wrapped as a JSON string again, which escapes their quotes."""
        c = _mk_compressor(tail_mode="legacy")
        c._previous_summary = previous_summary or None
        arguments = json.dumps({"path": "a.json", "content": json.dumps([{"id": n, "name": "item"} for n in range(100)])})
        turns = [{"role": "user", "content": "Write the fixtures."}]
        for i in range(140):
            turns += [
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": f"c{i}", "type": "function", "function": {"name": "write_file", "arguments": arguments}}]},
                {"role": "tool", "tool_call_id": f"c{i}", "content": "Saved"},
            ]
        cap = c._turns_input_cap()
        with patch(
            "agent.compaction.context_compressor.call_llm",
            return_value=_llm_response("## Historical Task Snapshot\nNone."),
        ) as mock_call:
            c._generate_summary(turns)
        _system, *sent, _pointer = mock_call.call_args.kwargs["messages"]
        calls = [call["function"]["arguments"] for m in sent for call in m.get("tool_calls", ())]
        assert calls and all("a.json" in json.loads(a)["arguments"] for a in calls)
        assert sum(map(len, calls)) + sum(len(m["content"]) for m in sent) <= cap

    def test_legacy_mode_keeps_arguments_that_fit_and_marks_cut_ones(self):
        c = _mk_compressor(tail_mode="legacy")
        short = ["[1, 2]", "null", "", "echo " + "b" * 55, '{"path": "a.py"}']
        turns = [{"role": "user", "content": "Run them."}]
        for i, arguments in enumerate([*short, json.dumps({"path": "a.txt", "content": "abc " * 1_000})]):
            turns += [
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": f"c{i}", "type": "function", "function": {"name": "run", "arguments": arguments}}]},
                {"role": "tool", "tool_call_id": f"c{i}", "content": "ok"},
            ]
        with patch(
            "agent.compaction.context_compressor.call_llm",
            return_value=_llm_response("## Historical Task Snapshot\nNone."),
        ) as mock_call:
            c._generate_summary(turns)
        sent = [json.loads(call["function"]["arguments"])
                for m in mock_call.call_args.kwargs["messages"] for call in m.get("tool_calls", ())]
        assert sent[:-1] == [*({"arguments": raw} for raw in short[:-1]), {"path": "a.py"}]
        assert sent[-1]["arguments"].startswith('{"path": "a.txt"') and sent[-1]["arguments"].endswith("...")


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
