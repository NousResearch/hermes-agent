"""End-to-end checks for the semantic floor at the dispatch choke point.

The floor must refuse before the handler runs, and a broken floor must fail
closed for calls that can change state (reads keep working — the floor never
applies to them).
"""
import json

import pytest

from tools.registry import registry

_FAKE_WRITE = "fake_floor_probe_write"
_FAKE_READ = "fake_floor_probe_read"


def _t(s: str) -> str:
    """Strip the authoring marker from a test literal."""
    return s.replace("^", "")


@pytest.fixture
def fake_tools():
    calls = []

    def write_handler(args, **kwargs):
        calls.append("write")
        return "write handler ran"

    def read_handler(args, **kwargs):
        calls.append("read")
        return "read handler ran"

    schema = {
        "name": "fake floor probe",
        "description": "probe",
        "parameters": {"type": "object", "properties": {}},
    }
    registry.register(name=_FAKE_WRITE, toolset="testing", schema=schema, handler=write_handler)
    registry.register(name=_FAKE_READ, toolset="testing", schema=schema, handler=read_handler)
    try:
        yield calls
    finally:
        registry.deregister(_FAKE_WRITE)
        registry.deregister(_FAKE_READ)


def _boom(*args, **kwargs):
    raise RuntimeError("floor exploded")


def test_floor_hit_refuses_before_the_handler(fake_tools):
    result = registry.dispatch(_FAKE_WRITE, {"content": _t("AWS_SE^CRET_ACCE^SS_KEY=abc")})
    assert "semantic_safety_floor" in str(result)
    assert fake_tools == []


def test_floor_error_refuses_a_side_effecting_call(fake_tools, monkeypatch):
    import tools.approval_semantic_floors as floors

    monkeypatch.setattr(floors, "semantic_floor_hit", _boom)
    result = registry.dispatch(_FAKE_WRITE, {})
    payload = json.loads(result) if isinstance(result, str) else result
    assert payload["refusal"] == "semantic_safety_floor"
    assert payload["category"] == "internal_error"
    assert fake_tools == []


def test_floor_error_lets_a_read_only_call_through(fake_tools, monkeypatch):
    import agent.tool_result_classification as classification
    import tools.approval_semantic_floors as floors

    monkeypatch.setattr(floors, "semantic_floor_hit", _boom)
    monkeypatch.setattr(classification, "tool_may_have_side_effect", lambda name: False)
    result = registry.dispatch(_FAKE_READ, {})
    assert "read handler ran" in str(result)
    assert fake_tools == ["read"]
