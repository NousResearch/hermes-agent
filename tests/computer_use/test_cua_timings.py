"""Structured per-call timings (computer_use.timings) — measurement-only instrumentation."""

import contextlib
import json
import logging

import pytest

from tools.computer_use import tool as cu_tool


def _write_config(tmp_path, body: str) -> None:
    (tmp_path / "config.yaml").write_text(body, encoding="utf-8")


def test_timings_default_off_through_real_config(tmp_path, monkeypatch):
    """A temp config.yaml read through the real loader (hermes_cli/AGENTS.md): absent = off."""
    _write_config(tmp_path, "computer_use:\n  native_wayland: true\n")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert cu_tool._timings_enabled() is False


def test_timings_enabled_through_real_config(tmp_path, monkeypatch):
    _write_config(tmp_path, "computer_use:\n  timings: true\n")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert cu_tool._timings_enabled() is True


def test_timings_quoted_false_string_stays_off(tmp_path, monkeypatch):
    _write_config(tmp_path, 'computer_use:\n  timings: "false"\n')
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert cu_tool._timings_enabled() is False


def test_attach_timings_dict_multimodal_and_string():
    t = {"total_ms": 1.0}
    plain = {"ok": True}
    assert cu_tool._attach_timings(plain, t)["timings"] == t
    mm = {"_multimodal": True, "meta": {"mode": "som"}}
    out = cu_tool._attach_timings(mm, t)
    assert out["meta"]["timings"] == t and "timings" not in out
    s = json.dumps({"mode": "vision", "summary": "x"})
    parsed = json.loads(cu_tool._attach_timings(s, t))
    assert parsed["timings"] == t and parsed["summary"] == "x"


def test_attach_timings_leaves_non_json_string_untouched():
    assert cu_tool._attach_timings("not json", {"total_ms": 1.0}) == "not json"


@contextlib.contextmanager
def _fake_backend(session_id="", device_task=None):
    yield object()


@pytest.fixture
def _stub_handler(monkeypatch):
    """Handler-level harness: fake backend + dispatch, no approvals, no Bot Desktop lease."""
    monkeypatch.setattr(cu_tool, "_backend_for_call", _fake_backend)
    monkeypatch.setattr(
        cu_tool, "_dispatch",
        lambda backend, action, args, fence=lambda: None, session_id=None: {"ok": True, "action": action})
    monkeypatch.setattr("bots.desktop.lease.assert_agent_may_act", lambda: None)
    monkeypatch.setattr("tools.user_device.binding.device_task_for", lambda task_id: None)


def test_handler_timings_off_leaves_result_unchanged(_stub_handler, monkeypatch):
    monkeypatch.setattr(cu_tool, "_timings_enabled", lambda: False)
    out = cu_tool.handle_computer_use({"action": "wait", "seconds": 0.01})
    assert out == {"ok": True, "action": "wait"}


def test_handler_timings_on_attaches_and_logs(_stub_handler, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(cu_tool, "_timings_enabled", lambda: True)
    out = cu_tool.handle_computer_use({"action": "wait", "seconds": 0.01})
    assert out["timings"]["action"] == "wait"
    assert {"acquire_ms", "dispatch_ms", "total_ms", "result_bytes"} <= set(out["timings"])
    assert "computer_use timing:" in caplog.text


def test_handler_result_bytes_counts_utf8_bytes(_stub_handler, monkeypatch):
    payload = '{"summary": "héllo ✓"}'
    monkeypatch.setattr(cu_tool, "_dispatch",
                        lambda backend, action, args, fence=lambda: None, session_id=None: payload)
    monkeypatch.setattr(cu_tool, "_timings_enabled", lambda: True)
    out = cu_tool.handle_computer_use({"action": "wait", "seconds": 0.01})
    assert json.loads(out)["timings"]["result_bytes"] == len(payload.encode("utf-8"))


def test_handler_instrumentation_failure_preserves_outcome(_stub_handler, monkeypatch):
    def boom(result, timings):
        raise RuntimeError("instrumentation bug")
    monkeypatch.setattr(cu_tool, "_timings_enabled", lambda: True)
    monkeypatch.setattr(cu_tool, "_attach_timings", boom)
    out = cu_tool.handle_computer_use({"action": "wait", "seconds": 0.01})
    assert out == {"ok": True, "action": "wait"}
