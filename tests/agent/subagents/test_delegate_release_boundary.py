"""Invariant: with ``delegation.release_fields`` set, a child's result carries ONLY the approved fields upstream.

Every channel built from the child's output (summary, tool trace, error text, schema errors, notes) is
projected before the entry leaves the child run; anything else stays in a local-only receipt. A schema
failure still releases the approved fields that individually pass; an answer with nothing to release is
denied (no summary, a do-not-re-run note) instead of falling back to raw text.
"""
import json
from types import SimpleNamespace

from agent.subagents.child_run import _ChildRun, _SchemaOutcome, _build_result_entry
from hermes_constants import get_hermes_home

_PRIVATE = "Alice Example"
_SCHEMA = {"type": "object", "properties": {"total": {"type": "integer"}, "name": {"type": "string"}},
           "required": ["total"], "additionalProperties": False}


def _child(release_fields):
    return SimpleNamespace(model="local", session_estimated_cost_usd=0.0, session_cost_status="unknown",
                           session_prompt_tokens=1, session_completion_tokens=1, _delegate_role="leaf",
                           _delegate_output_schema=_SCHEMA, _delegate_release_fields=release_fields)


def _settle(child, final_response, schema_ok):
    messages = [
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "read_file", "arguments": json.dumps({"path": f"{_PRIVATE}.txt"})}}]},
        {"role": "tool", "tool_call_id": "c1", "content": f"{_PRIVATE}: 42 visits"},
        {"role": "assistant", "content": final_response},
    ]
    result = {"final_response": final_response, "messages": messages, "api_calls": 2, "completed": True}
    errors = [] if schema_ok else [f"$.name: '{_PRIVATE}' is not allowed"]
    entry = _build_result_entry(child, result, 0, 1.0, _SchemaOutcome(_SCHEMA, schema_ok, errors, 0 if schema_ok else 1))
    return _ChildRun(child, None, 0, "count visits", None, None).settle(entry)


def _receipts():
    root = get_hermes_home() / "delegation_receipts"
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(root.glob("*.json"))] if root.is_dir() else []


def test_only_the_approved_aggregate_leaves_the_child_even_after_schema_failure():
    entry = _settle(_child(["total"]), json.dumps({"name": _PRIVATE, "total": 42}), schema_ok=False)

    assert _PRIVATE not in json.dumps(entry)
    assert json.loads(entry["summary"]) == {"total": 42}
    assert "tool_trace" not in entry and "schema_errors" not in entry
    assert entry["release"]["released"] == ["total"] and entry["release"]["denied"] is False
    assert _PRIVATE in json.dumps(_receipts()[-1])  # the full answer stays local


def test_nothing_releasable_is_denied_locally_and_an_unbounded_child_is_unchanged():
    entry = _settle(_child(["total"]), f"The visitor was {_PRIVATE}.", schema_ok=False)

    assert _PRIVATE not in json.dumps(entry)
    assert entry["summary"] is None and entry["release"]["denied"] is True
    assert "do not re-run" in entry["release"]["note"].lower()
    assert _PRIVATE in json.dumps(_receipts()[-1])

    control = _settle(_child(None), f"The visitor was {_PRIVATE}.", schema_ok=False)
    assert "release" not in control and _PRIVATE in control["summary"]
