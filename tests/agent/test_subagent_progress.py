"""
Tests for subagent progress relay (issue #169).

Verifies that:
- KawaiiSpinner.print_above() works with and without active spinner
- _build_child_progress_callback handles CLI/gateway/no-display paths
- Thinking events are relayed correctly
- Parallel callbacks don't share state
"""

import io
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.display import KawaiiSpinner
from agent.subagents.child_run import _register_child
from agent.subagents.registry import _active_subagents, _active_subagents_lock, _unregister_subagent
from agent.subagents.routes import delegate_profile_name
from agent.subagents.spawn import _build_child_progress_callback
from gateway.session_ancillary import _SUBAGENT_FIELDS as _GATEWAY_SUBAGENT_FIELDS
from tui_gateway.methods_subagents import _SUBAGENT_SNAPSHOT_FIELDS
from tui_gateway.tool_progress import _subagent_payload


# =========================================================================
# KawaiiSpinner.print_above tests
# =========================================================================

class TestPrintAbove:
    """Tests for KawaiiSpinner.print_above method."""


    def test_print_above_with_spinner_running(self):
        """print_above should clear spinner line and print text."""
        buf = io.StringIO()
        spinner = KawaiiSpinner("test")
        spinner._out = buf
        spinner.running = True  # Pretend spinner is running (don't start thread)
        
        spinner.print_above("tool line")
        output = buf.getvalue()
        assert "tool line" in output
        assert "\r" in output  # Should start with carriage return to clear spinner line

    def test_print_above_uses_captured_stdout(self):
        """print_above should use self._out, not sys.stdout.
        This ensures it works inside redirect_stdout(devnull)."""
        buf = io.StringIO()
        spinner = KawaiiSpinner("test")
        spinner._out = buf
        
        # Simulate redirect_stdout(devnull)
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            spinner.print_above("should go to buf")
        finally:
            sys.stdout = old_stdout
        
        assert "should go to buf" in buf.getvalue()


# =========================================================================
# _build_child_progress_callback tests
# =========================================================================

class TestBuildChildProgressCallback:
    """Tests for child progress callback builder."""




    def test_gateway_batched_progress(self):
        """Gateway path: each tool.started relays a subagent.tool event, and a
        subagent.progress summary fires once BATCH_SIZE tools accumulate."""
        parent = MagicMock()
        parent._delegate_spinner = None
        parent_cb = MagicMock()
        parent.tool_progress_callback = parent_cb

        cb = _build_child_progress_callback(0, "test goal", parent)

        # Each tool.started relays a subagent.tool event immediately (per-tool relay).
        for i in range(4):
            cb("tool.started", f"tool_{i}", f"arg_{i}", {})
        # 4 per-tool relays so far, no batch summary yet (BATCH_SIZE=5)
        events = [c.args[0] for c in parent_cb.call_args_list]
        assert events == ["subagent.tool"] * 4

        # 5th call triggers another per-tool relay PLUS the batch-size summary
        cb("tool.started", "tool_4", "arg_4", {})
        events = [c.args[0] for c in parent_cb.call_args_list]
        assert events == ["subagent.tool"] * 5 + ["subagent.progress"]
        summary_call = parent_cb.call_args_list[-1]
        summary_text = summary_call.kwargs.get("preview") or summary_call.args[2]
        assert "tool_0" in summary_text
        assert "tool_4" in summary_text


    def test_parallel_callbacks_independent(self):
        """Each child's callback batches tool names independently."""
        parent = MagicMock()
        parent._delegate_spinner = None
        parent_cb = MagicMock()
        parent.tool_progress_callback = parent_cb

        cb0 = _build_child_progress_callback(0, "goal a", parent)
        cb1 = _build_child_progress_callback(1, "goal b", parent)

        # 3 tool.started per child = 6 per-tool relays; neither should hit
        # the batch-size summary (batch size = 5, counted per-child).
        for i in range(3):
            cb0("tool.started", f"tool_{i}", f"a_{i}", {})
            cb1("tool.started", f"other_{i}", f"b_{i}", {})

        events = [c.args[0] for c in parent_cb.call_args_list]
        assert events.count("subagent.tool") == 6
        assert "subagent.progress" not in events

    def test_task_index_prefix_in_batch_mode(self):
        """Batch mode (task_count > 1) should show 1-indexed prefix for all tasks."""
        buf = io.StringIO()
        spinner = KawaiiSpinner("delegating")
        spinner._out = buf
        spinner.running = True
        
        parent = MagicMock()
        parent._delegate_spinner = spinner
        parent.tool_progress_callback = None
        
        # task_index=0 in a batch of 3 → prefix "[1/3]" (batch slot; a
        # delegation batch tag is prepended when the id is known)
        cb0 = _build_child_progress_callback(0, "test goal", parent, task_count=3)
        cb0("tool.started", "web_search", "test", {})
        output = buf.getvalue()
        assert "[1/3]" in output

        # task_index=2 in a batch of 3 → prefix "[3]"
        buf.truncate(0)
        buf.seek(0)
        cb2 = _build_child_progress_callback(2, "test goal", parent, task_count=3)
        cb2("tool.started", "web_search", "test", {})
        output = buf.getvalue()
        assert "[3/3]" in output



# =========================================================================
# Integration: thinking callback in run_agent.py
# =========================================================================







# =========================================================================
# Gateway batch flush tests
# =========================================================================

class TestBatchFlush:
    """Tests for gateway batch flush on subagent completion."""

    def test_flush_sends_remaining_batch(self):
        """_flush should send a final subagent.progress summary of any unsent
        tool names in the batch (less than BATCH_SIZE)."""
        parent = MagicMock()
        parent._delegate_spinner = None
        parent_cb = MagicMock()
        parent.tool_progress_callback = parent_cb

        cb = _build_child_progress_callback(0, "test goal", parent)

        # Send 3 tools (below batch size of 5) — each relays subagent.tool
        cb("tool.started", "web_search", "query1", {})
        cb("tool.started", "read_file", "file.txt", {})
        cb("tool.started", "write_file", "out.txt", {})
        events = [c.args[0] for c in parent_cb.call_args_list]
        assert events == ["subagent.tool"] * 3  # per-tool relays so far
        assert "subagent.progress" not in events  # no batch-size summary yet

        # Flush should send the remaining 3 as a summary
        cb._flush()
        events = [c.args[0] for c in parent_cb.call_args_list]
        assert events[-1] == "subagent.progress"
        summary_call = parent_cb.call_args_list[-1]
        summary_text = summary_call.kwargs.get("preview") or summary_call.args[2]
        assert "web_search" in summary_text
        assert "write_file" in summary_text

    def test_flush_noop_when_batch_empty(self):
        """_flush should not send anything when batch is empty."""
        parent = MagicMock()
        parent._delegate_spinner = None
        parent_cb = MagicMock()
        parent.tool_progress_callback = parent_cb

        cb = _build_child_progress_callback(0, "test goal", parent)
        cb._flush()
        parent_cb.assert_not_called()

    def test_flush_noop_when_no_parent_callback(self):
        """_flush should not crash when there's no parent callback."""
        buf = io.StringIO()
        spinner = KawaiiSpinner("test")
        spinner._out = buf
        spinner.running = True

        parent = MagicMock()
        parent._delegate_spinner = spinner
        parent.tool_progress_callback = None

        cb = _build_child_progress_callback(0, "test goal", parent)
        cb("tool.started", "web_search", "test", {})
        cb._flush()  # Should not crash


class TestDelegateRouteAndProfileSurfacing:
    """Behaviour contracts for route_label and delegate_profile across relay, wire events, and snapshots."""

    def test_delegate_profile_name_resolves_default_root_and_named_profile(self, monkeypatch, tmp_path):
        root = tmp_path / ".hermes"
        monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
        assert delegate_profile_name(root) == "default"
        assert delegate_profile_name(root / "profiles" / "deepseek") == "deepseek"
        assert delegate_profile_name(None) is None

    def test_progress_relay_and_wire_payload_emit_route_and_profile(self):
        wire_events = []

        def parent_cb(event_type, tool_name, preview, args, **kw):
            wire_events.append((event_type, _subagent_payload(event_type, tool_name, preview, kw, show_reasoning=False)))

        parent = SimpleNamespace(_delegate_spinner=None, tool_progress_callback=parent_cb)
        session_ref = {
            "session_id": "child-1",
            "delegation_id": "deleg_1",
            "route_label": "coder",
            "delegate_profile": "deepseek",
        }
        cb = _build_child_progress_callback(
            0, "Implement ticket", parent, 1,
            subagent_id="sa-0-wire", depth=0, model="deepseek-v4.1-flash", session_ref=session_ref,
        )
        assert cb is not None
        cb("subagent.spawn_requested", None, "Implement ticket")
        cb("subagent.start", None, "Implement ticket")

        assert len(wire_events) == 2
        for _ev, payload in wire_events:
            assert payload["route_label"] == "coder"
            assert payload["delegate_profile"] == "deepseek"

        plain_payload = _subagent_payload("subagent.start", None, "Plain", {"goal": "Plain"}, show_reasoning=False)
        assert "route_label" not in plain_payload
        assert "delegate_profile" not in plain_payload

    def test_register_child_records_and_projects_route_and_profile(self, monkeypatch, tmp_path):
        root = tmp_path / ".hermes"
        monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
        child = SimpleNamespace(
            _subagent_id="sa-0-reg-meta",
            _parent_subagent_id=None,
            _delegate_depth=1,
            _delegation_id="deleg_meta",
            model="deepseek-v4.1-flash",
            _parent_session_id="parent-1",
            _delegate_route={"backend": "cli_coder", "label": "coder"},
            _delegate_profile_home=root / "profiles" / "deepseek",
            _session_db=None,
        )
        parent = SimpleNamespace(session_id="parent-1", _gateway_session_id=None)
        sid = _register_child(child, parent, "Implement ticket", owner_session_id="ui-1", owner_transport=None, owner_session_record=None)
        try:
            with _active_subagents_lock:
                record = dict(_active_subagents[sid])
            gw_snap = {k: record.get(k) for k in _GATEWAY_SUBAGENT_FIELDS}
            tui_snap = {k: record.get(k) for k in _SUBAGENT_SNAPSHOT_FIELDS}
            assert gw_snap["route_label"] == "coder"
            assert gw_snap["delegate_profile"] == "deepseek"
            assert tui_snap["route_label"] == "coder"
            assert tui_snap["delegate_profile"] == "deepseek"
        finally:
            _unregister_subagent(sid)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
