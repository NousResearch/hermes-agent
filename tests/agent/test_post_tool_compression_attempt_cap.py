"""Scripted tool-call response shape shared with ``tests/agent/test_deferred_holder_lifetime.py``.

The post-tool compression attempt-cap tests that lived here are covered by the zero-mock properties in
``tests/agent/compaction/test_compaction_d6b_properties.py``; only this helper, which another suite imports,
remains.
"""

from __future__ import annotations

from types import SimpleNamespace


def _tool_call(i: int):
    return SimpleNamespace(
        id=f"call_{i}",
        type="function",
        function=SimpleNamespace(name="web_search", arguments='{"query": "x"}'),
    )


def _tool_response(i: int):
    msg = SimpleNamespace(
        content=None,
        reasoning_content=None,
        reasoning=None,
        tool_calls=[_tool_call(i)],
    )
    choice = SimpleNamespace(message=msg, finish_reason="tool_calls")
    return SimpleNamespace(choices=[choice], model="test/model", usage=None)
