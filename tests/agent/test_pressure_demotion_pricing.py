"""The pressure pass prices the protected region once, not once per row it visits."""

from unittest.mock import patch

import pytest

import agent.compaction.context_compressor as cc
from agent.compaction.stubs import tool_calls_by_result_index


def _compressor():
    with patch("agent.compaction.context_compressor.get_model_context_length", return_value=200_000):
        return cc.ContextCompressor(model="openai/gpt-test", quiet_mode=True, config_context_length=200_000)


def _call(i):
    return {"id": f"c{i}", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}


def _result(i, size):
    return {"role": "tool", "tool_call_id": f"c{i}", "content": f"{i} " + "x" * size}


def _stale_thinking_tail():
    rows = [{"role": "user", "content": "go"}]
    for i in range(60):  # thinking keeps the region over the ceiling, so every row is visited
        rows += [{"role": "assistant", "content": "", "reasoning_content": "think " * 400, "tool_calls": [_call(i)]}, _result(i, 420)]
    return rows, range(0)


def _spared_parallel_round():
    # One unread round that fits the hard share but not the soft ceiling: visited row by row, never rewritten.
    rows = [{"role": "user", "content": "go"}, {"role": "assistant", "content": "", "tool_calls": [_call(i) for i in range(120)]}]
    rows += [_result(i, 1_000) for i in range(120)]
    return rows, range(1, len(rows))


@pytest.mark.parametrize("build", [_stale_thinking_tail, _spared_parallel_round])
def test_pressure_pass_row_pricing_stays_linear(build):
    c = _compressor()
    rows, spared = build()
    result = [m.copy() for m in rows]
    with patch.object(cc, "_estimate_msg_budget_tokens", wraps=cc._estimate_msg_budget_tokens) as price:
        demoted = c._pressure_demote_tail(result, 1, 10_000, tool_calls_by_result_index(result), 200, spared)
    assert demoted == (0 if spared else 60)
    assert price.call_count <= 4 * len(rows)


def test_pressure_pass_stops_at_the_first_row_that_fits():
    c = _compressor()
    rows = [{"role": "user", "content": "go"}]
    for i in range(12):
        rows += [{"role": "assistant", "content": "", "tool_calls": [_call(i)]}, _result(i, 8_000)]
    rows.append({"role": "assistant", "content": "done"})
    result = [m.copy() for m in rows]
    demoted = c._pressure_demote_tail(result, 1, 10_000, tool_calls_by_result_index(result), 200, range(0))
    ceiling = c._tail_soft_ceiling(10_000)

    def region(shortened):
        kept = [result[i] if i in shortened else rows[i] for i in range(1, len(rows))]
        return sum(cc._estimate_msg_budget_tokens(m) for m in kept)

    changed = [i for i in range(len(rows)) if result[i] != rows[i]]
    assert demoted == len(changed) and 0 < demoted < 12
    assert region(changed) <= ceiling < region(changed[:-1])
