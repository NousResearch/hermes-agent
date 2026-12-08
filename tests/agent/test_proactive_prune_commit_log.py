"""A committed proactive prune must leave exactly one INFO line behind.

The commit path was the prune family's silent outcome: skips and store failures
logged, success did not — so in agent.log a healthy prune was indistinguishable
from a disabled one, and "is pruning running at all?" could only be answered
with forensics (state.db rearm marks, cache/pruned archives) instead of a grep.
One line per commit makes every outcome greppable under the same message family.
"""

from __future__ import annotations

import logging
from typing import Any
from unittest.mock import patch

from agent.context_compressor import ContextCompressor

_LOGGER = "agent.context_compressor"


def _compressor(**kw):
    defaults: dict[str, Any] = dict(
        model="test",
        quiet_mode=True,
        protect_first_n=2,
        protect_last_n=4,
        proactive_prune_tokens=64_000,
        proactive_prune_min_result_chars=1_000,
        proactive_prune_min_reclaim_tokens=64_000,
    )
    defaults.update(kw)
    with patch("agent.context_compressor.get_model_context_length", return_value=1_000_000):
        return ContextCompressor(**defaults)


def _history(n_pairs: int = 10, big=frozenset(range(5)), chars: int = 20_000) -> list[dict]:
    msgs: list[dict] = [{"role": "system", "content": "sys"}]
    for i in range(n_pairs):
        cid = f"call_{i}"
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function",
             "function": {"name": "terminal", "arguments": '{"cmd":"ls"}'}}]})
        msgs.append({"role": "tool", "tool_call_id": cid,
                     "content": chr(65 + i % 26) * chars if i in big else "ok"})
    return msgs


def _committed_lines(caplog) -> list:
    return [r for r in caplog.records
            if r.levelno == logging.INFO and "Proactive tool-result prune committed" in r.getMessage()]


def test_committed_prune_logs_exactly_one_info_line(caplog) -> None:
    """The commit is visible: one INFO line carrying the count, the reclaim and the rearm mark."""
    c = _compressor()
    msgs = _history()
    with caplog.at_level(logging.INFO, logger=_LOGGER):
        pruned, n = c.prune_tool_results_only(msgs, current_tokens=100_000, cold_cache=True)
    assert n >= 5 and pruned is not msgs  # the commit really happened (~25K over the 16K cold gate)
    lines = _committed_lines(caplog)
    assert len(lines) == 1, "a committed prune logs exactly one line"
    text = lines[0].getMessage()
    assert f"{n} results pruned" in text
    assert "tokens reclaimed" in text and "arms at" in text


def test_declined_prune_logs_no_committed_line(caplog) -> None:
    """The no-op contract stays quiet: only commits log the committed line, whatever declined them."""
    c = _compressor()
    msgs = _history(big=frozenset({0}))  # ~5K reclaimable: under the 16K cold gate
    with caplog.at_level(logging.INFO, logger=_LOGGER):
        pruned, n = c.prune_tool_results_only(msgs, current_tokens=100_000, cold_cache=True)
    assert (pruned, n) == (msgs, 0)
    assert not _committed_lines(caplog)