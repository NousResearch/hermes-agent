"""#137105: the pre-compression pressure pass must not lose a tool result the model has not read.

Two ways a still-unread round lost its body:

1. ``_pending_tool_round`` only recognised a round the transcript *ends* with, so any row appended after it
   (a background-process notice delivered as a user row, a queued prompt) made the round look answered and
   the newest result was demoted even when small.
2. When an unread result alone exceeds the tail's hard share it must still give way, but the replacement was
   a 1-line stub naming neither what was lost nor where it lives — so the model re-ran the call.

Plus a counting bug: the terminal/execute_code stub counted newlines on the JSON envelope, so every result
read "1 lines output".
"""

from __future__ import annotations

import json

import pytest

from agent.compaction.context_compressor import ContextCompressor, _summarize_tool_result
from agent.compaction.stubs import tool_output_text

CTX = 200_000
MAX_TOKENS = 32_000


def _compressor() -> ContextCompressor:
    comp = ContextCompressor(model="claude-opus-5-5", quiet_mode=True, config_context_length=CTX, max_tokens=MAX_TOKENS)
    comp.context_length = CTX
    comp.max_tokens = MAX_TOKENS
    return comp


def _call(i: int, name: str = "terminal", command: str = "cat big.json") -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": f"c{i}", "type": "function",
                        "function": {"name": name, "arguments": json.dumps({"command": command})}}],
    }


def _result(i: int, chars: int = 30_000, body: str | None = None) -> dict:
    payload = body if body is not None else "x" * chars
    return {"role": "tool", "tool_call_id": f"c{i}",
            "content": json.dumps({"output": payload, "exit_code": 0})}


def _transcript(newest_chars: int = 30_000) -> list[dict]:
    """Older demotable rounds, then a fresh unread round."""
    msgs: list[dict] = []
    for i in range(12):
        msgs += [_call(i, command=f"cat old{i}.json"), _result(i, 24_000)]
    msgs += [_call(99), _result(99, newest_chars)]
    return msgs


# --- 1. a harness row after the round does not answer it -------------------------------------------------

def test_the_unread_round_survives_a_notice_row_in_the_pressure_pass():
    """Case C2 from the issue: the round the model asked for keeps its body.

    Uses the issue's own repro shape (``protect_tail_count=20``, 12 older 24k-char results, a 30k newest
    result): with the old detector the empty spared range hands the newest body to the last resort, which
    stubs it to 55 chars. A smaller tail budget or a smaller newest body passes under both detectors and
    proves nothing (mercant1982 on #156097).
    """
    comp = _compressor()
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    for i in range(12):
        msgs += [_call(i, command=f"cat old{i}.json"), _result(i, 24_000)]
    msgs += [_call(999), _result(999, 30_000)]
    newest_before = msgs[-1]["content"]
    msgs.append({"role": "user", "content": "[IMPORTANT: Background process proc_1 exited unexpectedly.]"})

    pruned, count = comp._prune_old_tool_results(msgs, protect_tail_count=20, protect_tail_tokens=5_000)
    newest = next(m for m in pruned if m.get("tool_call_id") == "c999")["content"]
    assert newest == newest_before, f"demoted while still unread: {newest[:70]!r}"
    assert count > 0, "the older rounds must still give way"


def test_a_parallel_unread_round_keeps_evidence_for_every_result():
    """One assistant calling two tools: neither result has been read, so neither may become a bare stub.

    The first result of the batch is the one the old code sent through the one-line path (kvnloo on
    #156097): its markers vanished and the model could neither answer from it nor page it.
    """
    comp = _compressor()
    first = "FIRST_BATCH_HEAD\n" + ("a" * 91_000) + "\nFIRST_BATCH_TAIL"
    second = "SECOND_BATCH_HEAD\n" + ("b" * 91_000) + "\nSECOND_BATCH_TAIL"
    msgs: list[dict] = []
    for i in range(12):
        msgs += [_call(i, command=f"cat old{i}.json"), _result(i, 24_000)]
    msgs += [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "ca", "type": "function", "function": {"name": "terminal", "arguments": json.dumps({"command": "cat a"})}},
            {"id": "cb", "type": "function", "function": {"name": "terminal", "arguments": json.dumps({"command": "cat b"})}},
        ]},
        _result(0, body=first) | {"tool_call_id": "ca"},
        _result(1, body=second) | {"tool_call_id": "cb"},
    ]
    pruned, count = comp._prune_old_tool_results(msgs, protect_tail_count=10, protect_tail_tokens=5_000)
    assert count > 0
    bodies = {m["tool_call_id"]: m["content"] for m in pruned if m.get("tool_call_id") in ("ca", "cb")}
    for call_id, head, tail in (("ca", "FIRST_BATCH_HEAD", "FIRST_BATCH_TAIL"),
                                ("cb", "SECOND_BATCH_HEAD", "SECOND_BATCH_TAIL")):
        body = bodies[call_id]
        assert len(body) < 20_000, f"{call_id} must still shrink: {len(body):,} chars"
        assert head in body and tail in body, f"{call_id} lost its evidence to a one-line stub: {body[:80]!r}"
        assert "excerpt" in body.lower(), f"{call_id} does not say the body was cut"


# --- 2. an oversize unread result that must give way keeps an excerpt -----------------------------------

def test_an_oversize_unread_result_keeps_a_head_and_tail_excerpt():
    """Case B: the single 200 KB read must still give way, but not to a bare one-liner."""
    comp = _compressor()
    big = "FIRST_LINE_MARKER\n" + ("y" * 161_000) + "\nLAST_LINE_MARKER"
    msgs = _transcript()[:-1] + [_call(99), _result(99, body=big)]
    pruned, count = comp._prune_old_tool_results(msgs, protect_tail_count=10, protect_tail_tokens=5_000)
    body = next(m for m in pruned if m.get("tool_call_id") == "c99")["content"]
    assert count > 0
    assert len(body) < len(big) / 10, "it must still shrink"
    assert "FIRST_LINE_MARKER" in body, "the head of the output must survive"
    assert "LAST_LINE_MARKER" in body, "the tail of the output must survive"
    assert "excerpt" in body.lower(), "the stub must say the body was cut, not present it as the whole result"
    # Older rounds in the same pass still get plain one-line stubs; only the unread one keeps an excerpt.
    older = next(m for m in pruned if m.get("tool_call_id") == "c0")["content"]
    assert "excerpt" not in older.lower() and len(older) < 500, older


def _wide_round(*results: dict) -> list[dict]:
    """Older answered rounds, then one assistant calling every tool in *results*, none of them read yet."""
    msgs = _transcript()[:-2]
    calls = [{"id": r["tool_call_id"], "type": "function",
              "function": {"name": "terminal", "arguments": json.dumps({"command": f"cat {r['tool_call_id']}"})}}
             for r in results]
    return msgs + [{"role": "assistant", "content": "", "tool_calls": calls}, *results]


def test_an_unread_image_result_in_an_oversize_round_still_gives_way():
    """The excerpt is for text: an unread screenshot in a round over the hard share must still lose its
    payload, or the round the pressure pass cannot spare keeps 400 KB of base64 in the tail."""
    image = {"role": "tool", "tool_call_id": "shot", "content": [
        {"type": "text", "text": "screenshot"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 400_000}}]}
    msgs = _wide_round(image, _result(0, body="HEAD\n" + "y" * 200_000 + "\nTAIL") | {"tool_call_id": "big"})
    pruned, _ = _compressor()._prune_old_tool_results(msgs, protect_tail_count=10, protect_tail_tokens=5_000)
    shot = next(m for m in pruned if m.get("tool_call_id") == "shot")
    assert "base64" not in json.dumps(shot), "the unread image payload survived the pressure pass"


def test_a_wide_unread_round_keeps_one_excerpt_per_result_and_never_grows_a_row():
    """Every pass that walks the round keeps an excerpt: twelve 60k results push the first ones before the
    prune boundary, where the ordinary pass used to one-line them. An excerpt is not demoted again by a later
    pass, and a body barely past the excerpt size takes the one-line stub instead of growing by the framing."""
    small = _result(0, body="s" * 1_300) | {"tool_call_id": "small"}
    wide = [_result(k, body=f"HEAD_{k}\n" + "q" * 60_000 + f"\nTAIL_{k}") | {"tool_call_id": f"w{k}"} for k in range(12)]
    pruned, _ = _compressor()._prune_old_tool_results(
        _wide_round(small, *wide), protect_tail_count=10, protect_tail_tokens=5_000)
    bodies = {m["tool_call_id"]: m["content"] for m in pruned if m.get("role") == "tool"}
    for k in range(12):
        assert f"HEAD_{k}" in bodies[f"w{k}"] and f"TAIL_{k}" in bodies[f"w{k}"], bodies[f"w{k}"][:80]
        assert len(bodies[f"w{k}"]) < 5_000
    assert len(bodies["small"]) < len(small["content"]), f"demotion grew the row to {len(bodies['small']):,} chars"


def test_an_unread_result_that_quotes_the_excerpt_framing_is_still_excerpted_once():
    """Whether a row is already an excerpt is the compressor's own record, not the row's text: a tool may print
    the framing lines itself (a log of an earlier session), and the next prune must not excerpt an excerpt."""
    text = "HEAD\n--- begin excerpt ---\n" + "n" * 200_000 + "\nTAIL"
    msgs = _transcript()[:-1] + [{"role": "tool", "tool_call_id": "c99", "content": text}]
    comp = _compressor()
    first, _ = comp._prune_old_tool_results(msgs, protect_tail_count=10, protect_tail_tokens=5_000)
    second, _ = comp._prune_old_tool_results(first, protect_tail_count=10, protect_tail_tokens=5_000)
    body, again = (next(m for m in p if m.get("tool_call_id") == "c99")["content"] for p in (first, second))
    assert len(body) < 5_000 and "HEAD" in body and "TAIL" in body, f"kept {len(body):,} chars unshrunk"
    assert again == body, "a second prune re-demoted the excerpt"


def test_an_answered_newest_result_takes_the_plain_stub_in_the_last_resort():
    """Only an unread row earns an excerpt: a result the model already answered gives way to the one-liner."""
    msgs = _transcript()[:-1] + [_result(99, body="HEAD\n" + "n" * 200_000 + "\nTAIL"),
                                 {"role": "assistant", "content": "done"}, {"role": "user", "content": "next"}]
    pruned, _ = _compressor()._prune_old_tool_results(msgs, protect_tail_count=10, protect_tail_tokens=5_000)
    body = next(m for m in pruned if m.get("tool_call_id") == "c99")["content"]
    assert "excerpt" not in body.lower() and len(body) < 500, body[:120]


# --- 3. the line count comes from the tool's output, not the JSON envelope -------------------------------

def test_execute_code_stub_counts_lines_in_the_output():
    output = "\n".join(f"row {i}" for i in range(40))
    content = json.dumps({"output": output, "exit_code": 0})
    stub = _summarize_tool_result("execute_code", json.dumps({"code": "print(1)"}), content)
    assert "40 lines" in stub, stub


def test_output_text_falls_back_when_the_envelope_is_malformed():
    broken = '{"output": "unterminated'
    assert tool_output_text("terminal", broken) == broken


def test_duplicate_in_an_unread_round_points_to_the_result_that_survived():
    """A,B,A and B,B,A used to give the model the very same three results after pruning."""
    a, b = "A" * 300, "B" * 300
    second, third = _result(21, body=b), _result(22, body=a)

    def first_pointer(first: str) -> str:
        msgs = _wide_round(_result(20, body=first), second, third)
        msgs.append({"role": "user", "content": "[background task finished]"})
        pruned, _ = _compressor()._prune_old_tool_results(msgs, protect_tail_count=4)
        assert pruned[-3:-1] == [second, third]
        return pruned[-4]["content"]

    assert "call #3" in first_pointer(a)
    assert "call #2" in first_pointer(b)


def test_unread_duplicates_point_directly_to_the_newest_copy_within_the_round():
    msgs = _wide_round(_result(20, 500), _result(21, 500), _result(22, 500))
    msgs[1]["content"] = msgs[-1]["content"]  # The first, already answered round saw the same output.
    pruned, _ = _compressor()._prune_old_tool_results(msgs, protect_tail_count=4)
    assert "more recent call" in pruned[1]["content"]
    assert "call #3" in pruned[-3]["content"]
    assert pruned[-3]["content"] == pruned[-2]["content"]
    assert pruned[-1] == msgs[-1]


def test_reordering_completed_results_cannot_change_which_call_a_duplicate_names():
    from session_rules.tool_result_order import order_tool_results_by_call

    # The third call finished before the second. A replay can reorder these rows after compaction.
    msgs = _wide_round(_result(20, 500), _result(21, 600), _result(22, 500))
    msgs[-2], msgs[-1] = msgs[-1], msgs[-2]
    pruned, _ = _compressor()._prune_old_tool_results(msgs, protect_tail_count=4)
    replay, _ = order_tool_results_by_call(pruned)
    assert "call #3" in replay[-3]["content"]
    assert replay[-1]["content"] == msgs[-3]["content"]


def test_no_call_number_when_a_provider_may_drop_an_intervening_pair():
    # Responses can match the short alias, but Anthropic drops this pair and renumbers the third call.
    msgs = _wide_round(_result(20, 500), _result(21, 600), _result(22, 500))
    msgs[-4]["tool_calls"][1]["id"] = "c21|fc_21"
    pruned, _ = _compressor()._prune_old_tool_results(msgs, protect_tail_count=4)
    assert "more recent call" in pruned[-3]["content"]


def test_no_call_number_when_folded_batches_replay_in_different_orders():
    # Each Responses turn numbered its own calls 0, 1. After folding, Responses sorts them as
    # c0, c2, c1, c3 but a provider without those positions sees c0, c1, c2, c3.
    msgs = _wide_round(*[_result(i, body=letter * 300) for i, letter in enumerate("ABAC")])[-5:]
    for call, index in zip(msgs[0]["tool_calls"], (0, 1, 0, 1)):
        call["_codex_output_index"] = index
    pruned, _ = _compressor()._prune_old_tool_results(msgs, protect_tail_count=5)
    assert "more recent call" in pruned[1]["content"]


def test_no_call_number_when_native_video_can_move_a_call_to_the_front():
    video = {"role": "tool", "tool_call_id": "c3", "content": json.dumps({"duration_seconds": 3})}
    msgs = _wide_round(_result(0, 500), _result(1, 600), _result(2, 500), video)[-5:]
    msgs[0]["tool_calls"][-1]["function"] = {
        "name": "video_read", "arguments": json.dumps({"type": "video_metadata_call", "video_id": "v-1"}),
    }
    pruned, _ = _compressor()._prune_old_tool_results(msgs, protect_tail_count=5)
    assert "more recent call" in pruned[1]["content"]


@pytest.mark.parametrize("key, blocks", [
    ("anthropic_content_blocks", [{"type": "tool_use", "id": f"c{i}", "name": "terminal", "input": {}} for i in range(3)]),
    ("bedrock_content_blocks", [{"toolUse": {"toolUseId": f"c{i}", "name": "terminal", "input": {}}} for i in range(3)]),
])
def test_native_replay_must_include_the_call_named_by_a_duplicate(key, blocks):
    # Folded turns can keep the first turn's native blocks but append both turns' tool_calls.
    msgs = _wide_round(_result(0, 500), _result(1, 600), _result(2, 500))[-4:]
    msgs[0][key] = blocks[:2]
    pruned, _ = _compressor()._prune_old_tool_results(msgs, protect_tail_count=4)
    assert "more recent call" in pruned[1]["content"]

    msgs[0][key] = blocks
    pruned, _ = _compressor()._prune_old_tool_results(msgs, protect_tail_count=4)
    assert "call #3" in pruned[1]["content"]


def test_no_call_number_when_replay_drops_a_conflicting_result():
    from session_rules.turns import repair_message_sequence

    # The intervening receipt says read_file but the assistant called terminal.
    # Once replay removes that pair, call #3 would name C instead of A.
    msgs = _wide_round(*[_result(i, body=letter * 300) for i, letter in enumerate("ABAC")])[-5:]
    msgs[2]["tool_name"] = "read_file"
    pruned, _ = _compressor()._prune_old_tool_results(msgs, protect_tail_count=5)
    repair_message_sequence(None, pruned)
    assert [row["tool_call_id"] for row in pruned[1:]] == ["c0", "c2", "c3"]
    assert "more recent call" in pruned[1]["content"]


def test_numbered_duplicates_keep_each_calls_own_effect_status():
    # The same lost reply can be harmless for a read and leave a write unconfirmed.
    lost = json.dumps({"error": "connection closed " * 40, "outcome_uncertain": True})
    results = [{"role": "tool", "tool_call_id": f"c{i}", "content": lost} for i in range(3)]
    msgs = _wide_round(*results)[-4:]
    for call, name in zip(msgs[0]["tool_calls"], ("mcp_db_insert", "web_extract", "read_file")):
        call["function"]["name"] = name

    pruned, count = _compressor()._prune_old_tool_results(msgs, protect_tail_count=4)
    assert count == 2
    assert "call #3" in pruned[1]["content"]
    assert pruned[2]["content"] == pruned[1]["content"]
    assert pruned[1]["effect_disposition"] == "unknown"
    assert "effect_disposition" not in pruned[2]
    assert pruned[3] == results[2]
    assert all(row["content"] == lost for row in results)
