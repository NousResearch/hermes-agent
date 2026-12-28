"""Native carriers wrap the real tool commit, with profile-owned registration."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from agent.tool_result_carriers import ToolResultCarrierProvider
from hermes_cli.plugins import PluginContext, PluginManifest, get_plugin_manager


class RecordingCarrier(ToolResultCarrierProvider):
    delivery_modes = {"with_work": "Carry an already-ready result with ordinary work."}

    @property
    def name(self):
        return "ready-evidence"

    def __init__(self):
        self.calls = []

    def prepare(self, agent, messages, *, storage_env=None, budget_config=None):
        self.calls.append("prepare")
        before = deepcopy(messages[-1])
        messages[-1]["content"] += " [carrier evidence]"
        return before

    def settle(self, agent, messages, state, *, flush_result):
        self.calls.append(("settle", flush_result))
        if flush_result is not True:
            messages[-1].clear()
            messages[-1].update(state)

    def release(self, agent, messages, *, turn_id):
        self.calls.append(("release", turn_id))

    def row_fields(self, agent, message):
        return {}

    def prepare_reservation(self, agent, event):
        return None


def register(carrier):
    context = PluginContext(PluginManifest("test-ready-evidence"), get_plugin_manager())
    return context.register_tool_result_carrier(carrier)


def tool_batch():
    return [
        {"role": "user", "content": "continue"},
        {"role": "assistant", "tool_calls": [
            {"id": "work", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "work", "content": "work result"},
    ]


def agent_with_flush(flush):
    return SimpleNamespace(
        _flush_messages_to_session_db=flush, _active_turn_id="turn", session_id="parent",
    )


@pytest.mark.parametrize("outcome", [True, False])
def test_carrier_settles_the_exact_real_flush_outcome(outcome):
    from agent.tool_executor import _flush_session_db_after_tool_progress

    carrier = RecordingCarrier()
    handle = register(carrier)
    messages = tool_batch()
    original = deepcopy(messages)
    flushed = []

    def flush(rows):
        flushed.append(deepcopy(rows))
        if outcome:
            rows[-1]["_db_persisted"] = True
        return outcome

    agent = agent_with_flush(flush)
    try:
        assert _flush_session_db_after_tool_progress(agent, messages, stage="contract") is outcome
        assert flushed[-1][-1]["content"] == "work result [carrier evidence]"
        assert carrier.calls == ["prepare", ("settle", outcome)]
        if outcome:
            assert messages[-1]["_db_persisted"] is True
        else:
            assert messages == original
            assert agent._incremental_persistence_failed is True
    finally:
        handle.dispose()


def test_carrier_prepare_and_cleanup_errors_do_not_skip_the_real_flush():
    from agent.tool_executor import _flush_session_db_after_tool_progress

    class FailingCarrier(RecordingCarrier):
        def prepare(self, agent, messages, **kwargs):
            self.calls.append("prepare")
            raise RuntimeError("carrier preparation failed")

        def release(self, agent, messages, *, turn_id):
            self.calls.append(("release", turn_id))
            raise RuntimeError("carrier cleanup failed")

    carrier = FailingCarrier()
    handle = register(carrier)
    assert handle is not None
    messages = tool_batch()
    flushed = []

    def flush(rows):
        flushed.append(rows[-1]["content"])
        rows[-1]["_db_persisted"] = True
        return True

    agent = agent_with_flush(flush)
    try:
        assert _flush_session_db_after_tool_progress(agent, messages, stage="provider failure") is True
        assert flushed == ["work result"]
        assert messages[-1]["_db_persisted"] is True
        assert not getattr(agent, "_incremental_persistence_failed", False)
        assert carrier.calls == ["prepare", ("release", "turn")]
        assert carrier in agent._tool_result_carrier_owners
    finally:
        handle.dispose()


def test_unload_during_flush_still_settles_the_prepared_owner():
    from agent.tool_executor import _flush_session_db_after_tool_progress

    carrier = RecordingCarrier()
    handle = register(carrier)

    def flush(rows):
        handle.dispose()
        rows[-1]["_db_persisted"] = True
        return True

    agent = agent_with_flush(flush)
    assert _flush_session_db_after_tool_progress(agent, tool_batch(), stage="reload boundary") is True
    assert carrier.calls == ["prepare", ("settle", True)]
    assert not handle.active
    agent._active_turn_id = "next-turn"
    assert _flush_session_db_after_tool_progress(agent, tool_batch(), stage="after unload") is True
    assert carrier.calls == ["prepare", ("settle", True)]


def test_missing_call_id_does_not_make_a_partial_batch_complete():
    from agent.tool_result_carriers import completed_tool_batch_size

    rows = tool_batch()
    rows[1]["tool_calls"].append({"type": "function"})
    assert completed_tool_batch_size(rows) == 0


def test_plain_core_has_no_inject_mode_and_registration_is_profile_owned(tmp_path):
    from agent.runtime_scope import bind_profile_scope
    from tools.delegate_task_tool import _build_dynamic_schema_overrides, oneshot_delegate_function

    def modes():
        props = _build_dynamic_schema_overrides()["parameters"]["properties"]
        return props.get("result_delivery", {}).get("enum", ())

    assert "result_delivery" not in _build_dynamic_schema_overrides()["parameters"]["properties"]
    handle = register(RecordingCarrier())
    try:
        assert "with_work" in modes()
        inline = oneshot_delegate_function(_build_dynamic_schema_overrides())
        assert "result_delivery" not in inline["parameters"]["properties"]
        assert "result_delivery" not in inline["description"]
        with bind_profile_scope(tmp_path / "other-profile"):
            assert "with_work" not in modes()
            assert "inject" not in modes()
    finally:
        handle.dispose()
    assert "with_work" not in modes()
