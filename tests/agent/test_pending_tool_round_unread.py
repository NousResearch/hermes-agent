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
    # No one result is over the tail's ceiling by itself: shortening that one alone would make room for the image.
    msgs = _wide_round(image, *(_result(k, body=f"{k}" + "y" * 20_000) | {"tool_call_id": f"big{k}"} for k in range(8)))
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


@pytest.mark.parametrize("answered", [False, True], ids=["unread", "answered"])
def test_an_oversized_newest_result_gives_way_before_the_small_ones_it_crowds_out(answered):
    """A result over the tail's ceiling is shortened whatever else goes, so stubbing the recent results
    before it first only made the model read those files again."""
    comp = _compressor()
    msgs = _transcript()[:-2]
    recent = [row for i in range(20, 24) for row in (_call(i, command=f"cat f{i}.py"), _result(i, body=f"F{i} " + "z" * 8_000))]
    msgs += recent + [_call(99), _result(99, body="HEAD\n" + "y" * 200_000 + "\nTAIL")]
    if answered:
        msgs += [{"role": "assistant", "content": "done"}, {"role": "user", "content": "next"}]
    pruned, _ = comp._prune_old_tool_results(msgs, protect_tail_count=20, protect_tail_tokens=10_000)
    bodies = {m["tool_call_id"]: m["content"] for m in pruned if m.get("role") == "tool"}
    assert len(bodies["c99"]) < 5_000
    assert {r["tool_call_id"]: r["content"] for r in recent if r["role"] == "tool"}.items() <= bodies.items()
    assert len(bodies["c0"]) < 500, "older results still give way"


@pytest.mark.parametrize("api_mode", ["", "codex_responses", "anthropic_messages"])
@pytest.mark.parametrize("unshrinkable", ["paste", "stored reasoning"])
def test_room_made_by_an_oversized_result_is_not_spent_on_rows_no_pass_can_shorten(unshrinkable, api_mode):
    """The kept tail grows back only over rows that fit: a long paste, or stored reasoning a route leaves out of
    its own prices, would push it over the ceiling again and cost the recent results it kept before."""
    comp = _compressor()
    comp.api_mode = api_mode
    msgs = _transcript()[:-2]
    if unshrinkable == "paste":
        msgs.append({"role": "user", "content": "log line " * 6_000})
    else:
        msgs += [row for i in range(30, 34) for row in (_call(i) | {"reasoning_content": "think " * 3_000}, _result(i, 400))]
    msgs += [_call(20), _result(20, 80_000)]
    recent = [row for i in range(21, 24) for row in (_call(i, command=f"cat f{i}.py"), _result(i, body=f"F{i} " + "z" * 10_000))]
    msgs += recent + [{"role": "assistant", "content": "done"}, {"role": "user", "content": "next"}]
    pruned, _ = comp._prune_old_tool_results(msgs, protect_tail_count=20, protect_tail_tokens=10_000)
    bodies = {m["tool_call_id"]: m["content"] for m in pruned if m.get("role") == "tool"}
    assert len(bodies["c20"]) < 500
    assert {r["tool_call_id"]: r["content"] for r in recent if r["role"] == "tool"}.items() <= bodies.items()


# --- 3. the line count comes from the tool's output, not the JSON envelope -------------------------------

def test_execute_code_stub_counts_lines_in_the_output():
    output = "\n".join(f"row {i}" for i in range(40))
    content = json.dumps({"output": output, "exit_code": 0})
    stub = _summarize_tool_result("execute_code", json.dumps({"code": "print(1)"}), content)
    assert "40 lines" in stub, stub


def test_output_text_falls_back_when_the_envelope_is_malformed():
    broken = '{"output": "unterminated'
    assert tool_output_text("terminal", broken) == broken
