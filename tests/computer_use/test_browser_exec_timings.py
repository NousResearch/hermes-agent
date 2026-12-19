"""Opt-in structured timings for browser_exec (browser.timings)."""

import json
import subprocess
from types import SimpleNamespace

import pytest

from tools import browser_use_cli as bu


def _completed(returncode=0, stdout="hi\n", stderr=""):
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


def _as_dict(result):
    return result if isinstance(result, dict) else json.loads(result)


class _Own:
    def cancel(self, wait=None):
        pass


@pytest.fixture
def stub_exec(monkeypatch):
    """Minimal browser_exec environment: no CLI, no routing, fake subprocess."""
    monkeypatch.setattr(bu, "_find_cli", lambda: ["python"])
    monkeypatch.setattr(bu, "_base_subprocess_env", lambda: {})
    monkeypatch.setattr(bu, "_route_exec_current", lambda *a, **k: (dict(a[0]), None, False, 0))
    monkeypatch.setattr(bu, "_workspace_dir", lambda task_id: None)
    monkeypatch.setattr(bu, "_code_url_verdict", lambda code: bu._CodeUrlVerdict(None, False))
    monkeypatch.setattr(bu, "harness_command", lambda cmd, activate=None: cmd)
    monkeypatch.setattr(bu, "_attach_vault_supervisor", lambda env, task_id: None)
    monkeypatch.setattr(bu, "_create_targets_log", lambda: None)
    monkeypatch.setattr(bu, "_consume_created_targets", lambda log: None)
    monkeypatch.setattr(bu, "_record_driven_tab", lambda env, task_id: None)
    monkeypatch.setattr(bu, "_reload_if_republished", lambda env, generation: None)
    monkeypatch.setattr(bu, "_own_harness_daemon", lambda env: None)
    monkeypatch.setattr(bu, "_read_browser_cfg", lambda: {})
    monkeypatch.setattr(bu, "_browser_timings_enabled", lambda: True)
    monkeypatch.setattr("tools.context.hosted_tool_refusal", lambda name: None)
    monkeypatch.setattr("agent.periodic_scheduler.schedule", lambda fn, interval: _Own())
    monkeypatch.setattr(bu, "_run_cli_killing_process_group",
                        lambda cmd, code, env, timeout: _completed())
    return bu


def test_browser_timings_default_off_through_real_config(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text("browser:\n  timings: false\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert bu._browser_timings_enabled() is False


def test_browser_timings_enabled_through_real_config(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text("browser:\n  timings: true\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert bu._browser_timings_enabled() is True


def test_browser_timings_quoted_false_string_stays_off(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text('browser:\n  timings: "false"\n', encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert bu._browser_timings_enabled() is False


def test_success_attaches_timings(stub_exec, monkeypatch):
    monkeypatch.setattr(bu, "_find_screenshot", lambda stdout, since: None)
    out = _as_dict(stub_exec.browser_exec("print(1)"))
    t = out["timings"]
    assert {"route_ms", "dispatch_ms", "post_ms", "total_ms", "code_bytes", "output_bytes"} <= set(t)
    assert t["code_bytes"] == len(b"print(1)")
    assert out["success"] is True


def test_disabled_leaves_result_unchanged(stub_exec, monkeypatch):
    monkeypatch.setattr(bu, "_browser_timings_enabled", lambda: False)
    monkeypatch.setattr(bu, "_find_screenshot", lambda stdout, since: None)
    out = _as_dict(stub_exec.browser_exec("print(1)"))
    assert "timings" not in out


def test_native_screenshot_gets_timings_in_meta(stub_exec, monkeypatch):
    monkeypatch.setattr(bu, "_find_screenshot", lambda stdout, since: "/tmp/x.png")
    monkeypatch.setattr(bu, "_native_screenshot_result",
                        lambda result, path: {"_multimodal": True, "content": [], "meta": {"mode": "som"}})
    out = stub_exec.browser_exec("print(1)")
    assert out["meta"]["timings"]["total_ms"] >= 0
    assert "timings" not in out


def test_timeout_error_result_still_carries_timings(stub_exec, monkeypatch):
    def _timeout(cmd, code, env, timeout):
        raise subprocess.TimeoutExpired(cmd=["python"], timeout=timeout)
    monkeypatch.setattr(bu, "_run_cli_killing_process_group", _timeout)
    out = _as_dict(stub_exec.browser_exec("print(1)"))
    assert "timings" in out


def test_instrumentation_failure_preserves_outcome(stub_exec, monkeypatch):
    monkeypatch.setattr(bu, "_find_screenshot", lambda stdout, since: None)
    monkeypatch.setattr(bu, "_browser_timings_attach",
                        lambda result, timings: (_ for _ in ()).throw(RuntimeError("boom")))
    out = _as_dict(stub_exec.browser_exec("print(1)"))
    assert out["success"] is True and "timings" not in out
