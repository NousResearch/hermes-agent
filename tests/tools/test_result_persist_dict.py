"""Dict/list tool results must be measured by their serialized size, not by ``len()``.

Regression: ``search_files`` returns ``{"total_count": 2923, "counts": {...}}``.
``len()`` of that is 2, so a 25 KB payload sailed past every threshold and rode the
whole session inline. Measured on the stand: 25 434 chars in context, no spillover file.
"""

import json

import tools.results as trs
from tools.results import BudgetConfig


def _budget(limit: int = 8_000) -> BudgetConfig:
    return BudgetConfig(default_result_size=limit)


def test_large_dict_is_persisted_by_serialized_size(tmp_path, monkeypatch):
    monkeypatch.setattr(trs, "_resolve_storage_dir", lambda env=None: str(tmp_path))
    payload = {"total_count": 3_000, "counts": {f"tools/file_{i}.py": 1 for i in range(400)}}
    assert len(payload) == 2  # what the old size check measured

    out = trs.maybe_persist_tool_result(payload, "search_files", "tc_dict", config=_budget())

    assert isinstance(out, str), "an oversized dict must come back as a persisted preview"
    assert "<persisted-output>" in out
    assert len(out) < len(json.dumps(payload))


def test_small_dict_is_returned_untouched():
    payload = {"total_count": 2, "counts": {"a.py": 1, "b.py": 1}}
    out = trs.maybe_persist_tool_result(payload, "search_files", "tc_small", config=_budget())
    assert out is payload, "a dict under the threshold must keep its type and identity"


def test_large_list_is_persisted(tmp_path, monkeypatch):
    monkeypatch.setattr(trs, "_resolve_storage_dir", lambda env=None: str(tmp_path))
    payload = [{"path": f"tools/f_{i}.py", "line": i, "text": "def x(): pass"} for i in range(500)]
    out = trs.maybe_persist_tool_result(payload, "search_files", "tc_list", config=_budget())
    assert isinstance(out, str)
    assert "<persisted-output>" in out


def test_string_result_behaviour_is_unchanged():
    short = "x" * 100
    assert trs.maybe_persist_tool_result(short, "terminal", "tc_str", config=_budget()) == short
