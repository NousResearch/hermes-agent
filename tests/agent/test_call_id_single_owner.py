"""One deterministic tool-call id owner (D4).

An id-less tool call must get the same fallback id no matter which path builds the row:
turn intake repair (``turn_tool_validation``), assistant-row serialization
(``_assistant_tool_call_dict``) and ``build_assistant_message`` (the shared builder all
turn modules call). Every no-argument spelling hashes as ``"{}"``.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from agent.chat_completion_helpers import _assistant_tool_call_dict, build_assistant_message
from agent.codex_responses_adapter import _replay_tool_call_items, _response_tool_call
from agent.message_sanitization import deterministic_call_id
from agent.turn_tool_validation import _fill_missing_call_ids, repair_turn_tool_ids
from run_agent import AIAgent

NO_ARG_SPELLINGS = [None, "", "null", "{}"]
# Pinned owner output for ``read_file`` with no arguments at index 0 (prompt-cache key).
CANONICAL_READ_FILE_0 = "call_d24f0efbdf6f"


def _calls(arguments, n=2):
    return [
        SimpleNamespace(id=None, type="function",
                        function=SimpleNamespace(name="read_file", arguments=arguments))
        for _ in range(n)
    ]


def _agent():
    agent = AIAgent.__new__(AIAgent)
    agent.provider, agent.model, agent.session_id, agent.tools = "nous", "m", "s1", []
    agent._base_url = ""
    agent.valid_tool_names = {"read_file"}
    agent.log_prefix = ""
    agent.verbose_logging = False
    agent.reasoning_callback = agent.stream_delta_callback = agent._stream_callback = None
    return agent


def _expected(n=2):
    return [deterministic_call_id("read_file", "{}", i) for i in range(n)]


@pytest.fixture(autouse=True)
def _no_metrics(monkeypatch):
    import hermes_cli.observability.shared_metrics_model as metrics

    monkeypatch.setattr(metrics, "record_tool_call_quality", lambda *a, **k: None)


def test_pinned_canonical_id():
    assert _expected(1) == [CANONICAL_READ_FILE_0]


@pytest.mark.parametrize("arguments", NO_ARG_SPELLINGS, ids=repr)
def test_owner_fill(arguments):
    calls = _calls(arguments)
    _fill_missing_call_ids(calls)
    assert [tc.id for tc in calls] == _expected()


@pytest.mark.parametrize("arguments", NO_ARG_SPELLINGS, ids=repr)
def test_owner_repair_entrypoint(arguments):
    calls = _calls(arguments)
    repair_turn_tool_ids(_agent(), SimpleNamespace(content="", tool_calls=calls), [], initial=True)
    assert [tc.id for tc in calls] == _expected()


@pytest.mark.parametrize("arguments", NO_ARG_SPELLINGS, ids=repr)
def test_assistant_tool_call_dict(arguments):
    agent = _agent()
    rows = [_assistant_tool_call_dict(agent, tc, i) for i, tc in enumerate(_calls(arguments))]
    assert [r["id"] for r in rows] == [r["call_id"] for r in rows] == _expected()
    # Arguments are stored verbatim; only the id derivation normalizes them.
    assert [r["function"]["arguments"] for r in rows] == [arguments, arguments]


@pytest.mark.parametrize("arguments", NO_ARG_SPELLINGS, ids=repr)
def test_build_assistant_message(arguments):
    msg = build_assistant_message(
        _agent(), SimpleNamespace(content="", tool_calls=_calls(arguments), reasoning_content=None),
        "tool_calls",
    )
    assert [tc["id"] for tc in msg["tool_calls"]] == _expected()


@pytest.mark.parametrize("arguments", NO_ARG_SPELLINGS, ids=repr)
def test_repaired_then_serialized_agree(arguments):
    """Repair first (turn intake), then serialize: the stored id is the repaired id."""
    calls = _calls(arguments)
    unrepaired = copy.deepcopy(calls)
    _fill_missing_call_ids(calls)
    agent = _agent()
    assert [_assistant_tool_call_dict(agent, tc, i)["id"] for i, tc in enumerate(calls)] == \
        [_assistant_tool_call_dict(agent, tc, i)["id"] for i, tc in enumerate(unrepaired)] == _expected()


def test_forwarder_removed():
    assert not hasattr(AIAgent, "_deterministic_call_id")

@pytest.mark.parametrize("arguments", NO_ARG_SPELLINGS, ids=repr)
def test_codex_response_item_without_call_id(arguments):
    item = SimpleNamespace(name="read_file", arguments=arguments, call_id=None, id=None)
    assert _response_tool_call(item, "function_call", 0).id == CANONICAL_READ_FILE_0


@pytest.mark.parametrize("arguments", NO_ARG_SPELLINGS, ids=repr)
def test_codex_replay_without_call_id(arguments):
    msg = {"role": "assistant", "tool_calls": [
        {"type": "function", "function": {"name": "read_file", "arguments": arguments}},
    ]}
    (item,) = _replay_tool_call_items(msg, start_index=0)
    assert item.wire["call_id"] == CANONICAL_READ_FILE_0
