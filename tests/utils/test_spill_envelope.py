"""Unit and surface-contract tests for utils.spill_envelope and remediated silent-slice sites."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from utils.spill_envelope import SpillOutcome, spill_and_preview, spill_json_value

_PATH_RE = re.compile(r"full(?: output)?:\s*(\S+)")


def _extract_spill_path(text: str) -> Path:
    match = _PATH_RE.search(text)
    assert match is not None, f"expected spill path in: {text!r}"
    return Path(match.group(1).rstrip("]"))


class TestSpillEnvelope:
    def test_under_cap_returns_unchanged_without_writing(self, tmp_path: Path):
        spill_dir = tmp_path / "spills"
        out = spill_and_preview("hello world", label="demo", max_chars=50, spill_dir=spill_dir)
        assert out == SpillOutcome(
            text="hello world",
            spilled=False,
            spill_path=None,
            original_chars=11,
            shown_chars=11,
            omitted_chars=0,
        )
        assert not spill_dir.exists()

    def test_over_cap_spills_deterministically_and_preserves_head_and_tail(self, tmp_path: Path):
        lines = [f"line-{i:04d} " + ("x" * 40) for i in range(200)]
        payload = "\n".join(lines)
        out1 = spill_and_preview(payload, label="demo/surface", max_chars=800, spill_dir=tmp_path)
        out2 = spill_and_preview(payload, label="demo/surface", max_chars=800, spill_dir=tmp_path)

        assert out1.spilled is True
        assert out1.spill_path == out2.spill_path
        assert out1.text == out2.text
        assert len(out1.text) <= 800
        assert "line-0000" in out1.text
        assert "line-0199" in out1.text
        assert "[truncated:" in out1.text
        assert out1.spill_path is not None
        assert Path(out1.spill_path).read_text(encoding="utf-8") == payload + "\n"

    def test_tiny_cap_uses_compact_notice_and_stays_bounded(self, tmp_path: Path):
        payload = "HEADER_FAIL: " + ("detail " * 500)
        out = spill_and_preview(payload, label="hook-block-stderr", max_chars=400, spill_dir=tmp_path)
        assert out.spilled is True
        assert len(out.text) <= 400
        assert "[truncated:" in out.text
        assert "HEADER_FAIL:" in out.text
        assert out.spill_path is not None
        assert Path(out.spill_path).read_text(encoding="utf-8") == payload + "\n"

        deep_dir = tmp_path / ("a" * 60) / ("b" * 60) / ("c" * 60)
        out_deep = spill_and_preview(payload, label="x\ny", max_chars=200, spill_dir=deep_dir, ext="..json")
        assert out_deep.spilled is True
        assert len(out_deep.text) <= 200
        assert out_deep.spill_path is not None
        assert out_deep.spill_path.endswith(".json") and not out_deep.spill_path.endswith("..json")

        out_micro = spill_and_preview(payload, label="demo", max_chars=30, spill_dir=None)
        assert out_micro.spilled is True
        assert len(out_micro.text) <= 30

    def test_concurrent_identical_spills_are_race_free(self, tmp_path: Path):
        from concurrent.futures import ThreadPoolExecutor

        payload = "concurrent-line\n" * 400
        with ThreadPoolExecutor(max_workers=16) as pool:
            outcomes = list(
                pool.map(
                    lambda _: spill_and_preview(payload, label="race-test", max_chars=600, spill_dir=tmp_path),
                    range(32),
                )
            )
        paths = {o.spill_path for o in outcomes}
        assert len(paths) == 1
        sole_path = next(iter(paths))
        assert sole_path is not None
        assert Path(sole_path).read_text(encoding="utf-8") == payload

    def test_symlink_spill_dir_fails_open_with_explicit_notice(self, tmp_path: Path):
        real_dir = tmp_path / "real"
        real_dir.mkdir()
        link_dir = tmp_path / "link"
        link_dir.symlink_to(real_dir)

        payload = "a" * 2000
        out = spill_and_preview(payload, label="demo", max_chars=500, spill_dir=link_dir)
        assert out.spilled is True
        assert out.spill_path is None
        assert "[truncated:" in out.text
        assert "full output not saved" in out.text
        assert len(out.text) <= 500

    def test_spill_json_value_writes_complete_valid_json(self, tmp_path: Path):
        data = {"event": "updated", "items": [{"id": i, "blob": "z" * 100} for i in range(80)]}
        out = spill_json_value(data, label="msgraph-notification", max_chars=1200, spill_dir=tmp_path)
        assert out.spilled is True
        assert len(out.text) <= 1200
        assert "[truncated:" in out.text
        assert out.spill_path is not None and out.spill_path.endswith(".json")
        assert json.loads(Path(out.spill_path).read_text(encoding="utf-8")) == data


class TestRemediatedSurfaces:
    def test_plugin_mcp_envelope_parses_json_before_spilling(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        from hermes_cli.plugins_context import PluginContext

        big_error = json.dumps({"error": {"code": -32001, "detail": "E" * 70_000}})
        env_err = PluginContext._mcp_envelope(big_error)
        assert env_err["ok"] is False
        assert env_err["truncated"] is True
        assert env_err["original_chars"] == len(big_error)
        assert "[truncated:" in env_err["error"]
        assert json.loads(Path(env_err["spill_path"]).read_text(encoding="utf-8")) == json.loads(big_error)

        big_result = json.dumps({"result": {"rows": ["R" * 200 for _ in range(400)]}})
        env_ok = PluginContext._mcp_envelope(big_result)
        assert env_ok["ok"] is True
        assert env_ok["truncated"] is True
        assert "[truncated:" in env_ok["result"]
        assert json.loads(Path(env_ok["spill_path"]).read_text(encoding="utf-8")) == json.loads(big_result)

    def test_plugin_idle_task_summary_spills_instead_of_silent_slice(self, tmp_path: Path):
        from datetime import UTC, datetime
        from types import SimpleNamespace
        from hermes_cli.plugins_idle_tasks import (
            IdleTaskRun,
            IdleTaskSpec,
            _SUMMARY_MAX_CHARS,
            _execute,
            load_state,
        )

        big = "TOP_FINDING\n" + ("middle line\n" * 400) + "BOTTOM_FINDING"
        spec = IdleTaskSpec(
            ctx=SimpleNamespace(plugin_id="demo-plugin"),
            name="sweep",
            fn=lambda _run: big,
            interval_hours=1.0,
            min_idle_hours=0.0,
            first_run="immediate",
        )
        state_path = tmp_path / "sweep.json"
        lock_path = tmp_path / "sweep.lock"
        run = IdleTaskRun(name="sweep", idle_for_seconds=10.0, last_run_at=None, run_count=0)
        _execute(spec, run, state_path, lock_path, datetime.now(UTC))

        state = load_state(state_path, "demo-plugin", "sweep")
        summary = state["last_summary"]
        assert isinstance(summary, str)
        assert len(summary) <= _SUMMARY_MAX_CHARS
        assert "[truncated:" in summary
        assert "TOP_FINDING" in summary and "BOTTOM_FINDING" in summary
        assert _extract_spill_path(summary).read_text(encoding="utf-8") == big + "\n"

    def test_shell_hook_rewake_output_preserves_head_tail_and_spills(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        from agent.shell_hooks.rewake import WAKE_OUTPUT_LIMIT, wake_output

        big = "FIRST_ERROR_HEADER\n" + ("log line\n" * 800) + "FINAL_EXIT_LINE"
        out = wake_output({"stderr": big, "stdout": ""})
        assert len(out) <= WAKE_OUTPUT_LIMIT
        assert "FIRST_ERROR_HEADER" in out
        assert "FINAL_EXIT_LINE" in out
        assert "[truncated:" in out
        assert _extract_spill_path(out).read_text(encoding="utf-8") == big + "\n"

    def test_shell_hook_blocking_stderr_spills_instead_of_silent_slice(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        from agent.shell_hooks.runner import BLOCK_EXIT_CODE, _evaluate_result
        from agent.shell_hooks.spec import ShellHookSpec

        big_stderr = "POLICY_VIOLATION: " + ("reason " * 200)
        spec = ShellHookSpec(event="pre_tool_call", command="/bin/false")
        res = _evaluate_result(
            spec,
            {
                "error": None,
                "timed_out": False,
                "elapsed_seconds": 0.1,
                "returncode": BLOCK_EXIT_CODE,
                "stdout": "",
                "stderr": big_stderr,
            },
        )
        assert res is not None and res["action"] == "block"
        assert "[truncated:" in res["message"]
        assert "POLICY_VIOLATION:" in res["message"]
        assert _extract_spill_path(res["message"]).read_text(encoding="utf-8") == big_stderr.strip() + "\n"

    def test_msgraph_webhook_render_prompt_and_template_spill_valid_json(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        from gateway.config import PlatformConfig
        from gateway.platforms.msgraph_webhook import MSGraphWebhookAdapter

        adapter = MSGraphWebhookAdapter(PlatformConfig(enabled=True, extra={}))
        big_notif = {
            "resource": "teams/123",
            "changeType": "created",
            "subscriptionId": "sub-1",
            "clientState": "super-secret-graph-token",
            "records": [{"idx": i, "text": "M" * 120} for i in range(60)],
        }
        expected_safe = {k: v for k, v in big_notif.items() if k != "clientState"}
        rendered = adapter._render_prompt(big_notif)
        assert "[truncated:" in rendered
        assert "super-secret-graph-token" not in rendered
        spilled_notif = json.loads(_extract_spill_path(rendered).read_text(encoding="utf-8"))
        assert spilled_notif == expected_safe
        assert "clientState" not in spilled_notif

        adapter_tpl = MSGraphWebhookAdapter(
            PlatformConfig(enabled=True, extra={"prompt": "Got: {notification.records}"})
        )
        rendered_tpl = adapter_tpl._render_prompt(big_notif)
        assert "[truncated:" in rendered_tpl
        assert json.loads(_extract_spill_path(rendered_tpl).read_text(encoding="utf-8")) == big_notif["records"]

    def test_api_server_cap_text_spills_instead_of_silent_slice(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        from gateway.platforms.api_server import MAX_NORMALIZED_TEXT_LENGTH, _cap_text, _normalize_chat_content

        big = "BEGIN_MARKER\n" + ("payload line\n" * 6000) + "END_MARKER"
        assert len(big) > MAX_NORMALIZED_TEXT_LENGTH
        out = _cap_text(big)
        assert len(out) <= MAX_NORMALIZED_TEXT_LENGTH
        assert "BEGIN_MARKER" in out and "END_MARKER" in out
        assert "[truncated:" in out
        assert _extract_spill_path(out).read_text(encoding="utf-8") == big + "\n"

        # Multi-part list exceeding cap must spill once (no nested truncation notices).
        multi = _normalize_chat_content([{"type": "text", "text": "A\n" * 35_000}, {"type": "text", "text": "B\n" * 5_000}])
        assert len(multi) <= MAX_NORMALIZED_TEXT_LENGTH
        assert multi.count("[truncated:") == 1

        # Lone UTF-16 surrogates must never raise UnicodeEncodeError or leak .tmp files.
        surrogates = "\ud800" * (MAX_NORMALIZED_TEXT_LENGTH + 500)
        out_sur = _cap_text(surrogates)
        assert len(out_sur) <= MAX_NORMALIZED_TEXT_LENGTH
        assert "[truncated:" in out_sur
        spill_dir = tmp_path / "cache" / "spillover"
        assert not list(spill_dir.glob("*.tmp"))

    def test_execute_code_stderr_buffer_and_settle_spill_tracebacks(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        from tools.code_execution_tool import MAX_STDERR_BYTES
        from tools.code_kernel import SessionKernel, _STDERR_SPILL_CAPTURE_BYTES, _BoundedBuffer, _cell_result

        buf = _BoundedBuffer()
        buf.append(b"abc", 4)
        buf.append(b"defg", 4)
        text, dropped = buf.drain_with_dropped()
        assert text == "abcd"
        assert dropped == 3

        kernel = SessionKernel(("owner", "cwd", "py"))
        big_stderr = "FIRST_WARNING\n" + ("noisy warning line\n" * 1000) + "FINAL_TRACEBACK_LINE\n"
        assert len(big_stderr) > MAX_STDERR_BYTES
        kernel.stderr.append(big_stderr.encode("utf-8"), _STDERR_SPILL_CAPTURE_BYTES)
        res = _cell_result(
            kernel,
            kernel.key,
            "ok",
            {"stdout": "", "stderr": "", "status": "ok", "execution_count": 1},
            timeout=10,
            sandbox_tools=frozenset(),
            reused=False,
            state_reset=False,
            exec_start=0.0,
        )
        assert "FIRST_WARNING" in res["output"]
        assert "FINAL_TRACEBACK_LINE" in res["output"]
        assert "[truncated:" in res["output"]
        assert res.get("stderr_spill_path")
        assert Path(res["stderr_spill_path"]).read_text(encoding="utf-8") == big_stderr

        # Kernel-crash error path must also use sanitized/bounded cell_stderr, never raw 5 MiB stderr.
        kernel_err = SessionKernel(("owner", "cwd", "py"))
        kernel_err.stderr.append(big_stderr.encode("utf-8"), _STDERR_SPILL_CAPTURE_BYTES)
        res_err = _cell_result(
            kernel_err,
            kernel_err.key,
            "error",
            {"stdout": "", "stderr": "", "status": "", "execution_count": 1},
            timeout=10,
            sandbox_tools=frozenset(),
            reused=False,
            state_reset=False,
            exec_start=0.0,
        )
        assert len(res_err["error"]) <= MAX_STDERR_BYTES + 100
        assert "[truncated:" in res_err["error"]

        # Hosted scope must never spill tenant stderr onto host cache/spillover.
        monkeypatch.setattr("tools.code_kernel.current_sandbox_key", lambda: "tenant-sandbox-1")
        kernel_hosted = SessionKernel(("owner", "cwd", "py"))
        kernel_hosted.stderr.append(big_stderr.encode("utf-8"), _STDERR_SPILL_CAPTURE_BYTES)
        res_hosted = _cell_result(
            kernel_hosted,
            kernel_hosted.key,
            "ok",
            {"stdout": "", "stderr": "", "status": "ok", "execution_count": 1},
            timeout=10,
            sandbox_tools=frozenset(),
            reused=False,
            state_reset=False,
            exec_start=0.0,
        )
        assert "stderr_spill_path" not in res_hosted
        assert "full output not saved" in res_hosted["output"]
