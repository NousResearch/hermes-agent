"""Regression for #176279: a repeated ``tool_call_id`` must label a shortened result with the call it
answers, not the last call in the transcript that used the id (llama.cpp returns one constant id, #70724)."""

from __future__ import annotations

import json
from types import SimpleNamespace

from agent.context_compressor import ContextCompressor
from agent.context_compressor_prune import excerpt_running_turn
from agent.context_compressor_window import summary_view


def _call(tool: str, **args):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}]}


def _result(name: str, text: str):
    return {"role": "tool", "tool_call_id": "call_1", "tool_name": name, "content": text}


def _config_lines(n: int = 200) -> str:
    return "\n".join(f"CONFIG line {i}" for i in range(n))


def _compressor() -> ContextCompressor:
    return ContextCompressor(model="test", config_context_length=128_000, quiet_mode=True)


def test_prune_labels_the_result_with_the_call_it_answers():
    rows = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Read the config."},
        _call("read_file", path="config.yaml"),
        _result("read_file", _config_lines()),
        {"role": "assistant", "content": "Read."},
        {"role": "user", "content": "Delete the cache."},
        _call("terminal", command="rm -rf cache"),
        _result("terminal", "done"),
        {"role": "assistant", "content": "Deleted."},
        {"role": "user", "content": "Thanks."},
    ]
    out, _ = _compressor()._prune_old_tool_results(rows, 2, None)
    assert "config.yaml" in out[3]["content"]
    assert "rm -rf cache" not in out[3]["content"]


def test_running_turn_excerpt_names_the_call_it_answers():
    rows = [
        _call("read_file", path="config.yaml"),
        _result("read_file", _config_lines(700)),
        {"role": "assistant", "content": "Read."},
        _call("terminal", command="rm -rf cache"),
        _result("terminal", "done"),
    ]
    excerpt_running_turn(rows, SimpleNamespace(proactive_prune_min_result_chars=8000))
    assert "config.yaml" in rows[1]["content"]
    assert "rm -rf cache" not in rows[1]["content"]


def test_fallback_anchors_name_the_call_each_result_answers():
    rows = [
        {"role": "user", "content": "Read the config."},
        _call("read_file", path="config.yaml"),
        _result("read_file", _config_lines(150)),
        {"role": "assistant", "content": "Read."},
        _call("terminal", command="rm -rf cache"),
        _result("terminal", "done"),
    ]
    completed = _compressor()._fallback_anchors(rows)["completed"]
    assert any("[read_file]" in item and "config.yaml" in item for item in completed)
    assert not any("[terminal]" in item and "config.yaml" in item for item in completed)


def test_two_skill_views_sharing_an_id_both_stay_ghosted():
    from agent.context_compressor import _collect_ghosted_skill_names

    rows = [
        {"role": "user", "content": "Load both skills."},
        _call("skill_view", name="alpha"),
        _result("skill_view", "alpha instructions"),
        _call("skill_view", name="beta"),
        _result("skill_view", "beta instructions"),
    ]
    assert _collect_ghosted_skill_names(rows) == ["alpha", "beta"]


def test_summary_view_keeps_a_result_whose_id_a_later_clarify_call_reuses():
    read = _config_lines(50)
    originals = [
        _call("read_file", path="config.yaml"),
        _result("read_file", read),
        _call("clarify", question="Run the delete?"),
        _result("clarify", "stub"),
    ]
    plan = [dict(row) for row in originals]
    plan[1]["content"] = "[read_file] config.yaml -> 50 lines output"
    view = summary_view(plan, originals, 1, 2)
    assert view[1]["content"] == read
