"""The optional cron post-send hook sees each settled queued delivery exactly once."""
import json
import sys

import pytest

from cron import delivery_hook, executions, jobs, scheduler
from cron import delivery_outcome
from gateway.config import GatewayConfig, Platform, PlatformConfig


def _hook_config(monkeypatch, hook_command):
    import hermes_cli.config as hconfig

    real_load = hconfig.load_config

    def fake_load():
        cfg = dict(real_load() or {})
        cfg["cron"] = {**(cfg.get("cron") or {}), "delivery_hook": hook_command}
        return cfg

    monkeypatch.setattr(hconfig, "load_config", fake_load)


@pytest.mark.parametrize("transport_ok", [True, False], ids=["sent", "refused"])
@pytest.mark.live_system_guard_bypass  # runs the configured hook as a real subprocess
def test_post_send_hook_fires_once_with_terminal_outcome(tmp_path, monkeypatch, transport_ok):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    config = GatewayConfig()
    config.platforms[Platform.TELEGRAM] = PlatformConfig(enabled=True)
    monkeypatch.setattr("gateway.config.load_gateway_config", lambda: config)

    async def send(platform, pconfig, chat_id, text, **kwargs):
        return {"success": transport_ok, "message_id": "r",
                "error": None if transport_ok else "transport refused"}

    monkeypatch.setattr("gateway.outbound.send._send_to_platform", send)
    monkeypatch.setattr(scheduler, "run_job", lambda job, **kw: (True, "raw", "the result", None))

    out = tmp_path / "hook.jsonl"
    script = tmp_path / "record_hook.py"
    script.write_text(
        "import sys\n"
        "with open(sys.argv[1], 'a', encoding='utf-8') as fh:\n"
        "    fh.write(sys.stdin.read().strip() + '\\n')\n",
        encoding="utf-8",
    )
    _hook_config(monkeypatch, {"command": [sys.executable, str(script), str(out)],
                               "timeout_seconds": 10})

    job = jobs.create_job(prompt="p", schedule="every 1h", deliver="telegram:fixture")
    scheduler.run_one_job(job)
    assert scheduler.drain_delivery_queue({}, None) == 1

    # A duplicate settlement of the same execution must not run the hook again.
    row = executions.latest_execution(job["id"])
    delivery_outcome.settle_quietly(job["id"], row["id"])

    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["event"] == "cron_delivery"
    assert payload["job_id"] == job["id"]
    assert payload["job_name"] == job["name"]
    assert payload["execution_id"] == row["id"]
    assert payload["outcome"] == ("delivered" if transport_ok else "failed")
    assert payload["finished_at"]
    assert payload["execution_started_at"] is None or payload["execution_started_at"].endswith(
        ("Z", "+00:00", "-07:00")) or "T" in payload["execution_started_at"]

    saved = jobs.get_job(job["id"])
    saved_row = executions.latest_execution(job["id"])
    if transport_ok:
        assert saved["last_status"] == "ok"
        assert saved_row["delivery_outcome"] == "delivered"
    else:
        assert saved["last_status"] == "delivery_failed"
        assert saved_row["delivery_outcome"] == "failed"


def test_failing_hook_does_not_change_recorded_outcome(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    config = GatewayConfig()
    config.platforms[Platform.TELEGRAM] = PlatformConfig(enabled=True)
    monkeypatch.setattr("gateway.config.load_gateway_config", lambda: config)

    async def send(platform, pconfig, chat_id, text, **kwargs):
        return {"success": True, "message_id": "r", "error": None}

    monkeypatch.setattr("gateway.outbound.send._send_to_platform", send)
    monkeypatch.setattr(scheduler, "run_job", lambda job, **kw: (True, "raw", "the result", None))

    _hook_config(monkeypatch, [sys.executable, "-c", "import sys; sys.exit(7)"])
    job = jobs.create_job(prompt="p", schedule="every 1h", deliver="telegram:fixture")
    scheduler.run_one_job(job)
    assert scheduler.drain_delivery_queue({}, None) == 1

    saved = jobs.get_job(job["id"])
    row = executions.latest_execution(job["id"])
    assert saved["last_status"] == "ok"
    assert row["delivery_outcome"] == "delivered"


def test_hook_is_off_by_default(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert delivery_hook.notify_delivery("j", "e", "delivered") is False


@pytest.mark.live_system_guard_bypass  # runs the configured hook as a real subprocess
def test_unknown_queue_status_survives_ledger_mapping(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    out = tmp_path / "hook.json"
    script = tmp_path / "record_hook.py"
    script.write_text(
        "import sys\n"
        "with open(sys.argv[1], 'w', encoding='utf-8') as fh:\n"
        "    fh.write(sys.stdin.read())\n",
        encoding="utf-8",
    )
    _hook_config(monkeypatch, [sys.executable, str(script), str(out)])
    monkeypatch.setattr("cron.delivery_queue.get_status", lambda execution_id: {
        "execution_id": execution_id, "status": "unknown",
        "finished_at": "2026-12-25T12:00:00+00:00", "error": "gateway died",
    })
    assert delivery_hook.notify_delivery("j", "e", "failed") is True
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["outcome"] == "unknown"
    assert payload["finished_at"] == "2026-12-25T12:00:00+00:00"


def test_suppressed_delivery_does_not_run_hook(tmp_path, monkeypatch):
    out = tmp_path / "hook.json"
    _hook_config(monkeypatch, [sys.executable, "-c",
                               f"open({str(out)!r}, 'w').write('x')"])
    assert delivery_hook.notify_delivery("j", "e", "suppressed") is False
    assert not out.exists()


def test_config_parsing(monkeypatch):
    _hook_config(monkeypatch, "/bin/true --flag")
    assert delivery_hook.delivery_hook_config() == (["/bin/true", "--flag"], 10.0)

    _hook_config(monkeypatch, {"command": ["/bin/true", "--flag"], "timeout_seconds": 999})
    assert delivery_hook.delivery_hook_config() == (["/bin/true", "--flag"], 60.0)

    _hook_config(monkeypatch, {"command": "", "timeout_seconds": 5})
    assert delivery_hook.delivery_hook_config() is None

    _hook_config(monkeypatch, {"command": ["/bin/true"], "timeout_seconds": "slow"})
    assert delivery_hook.delivery_hook_config() == (["/bin/true"], 10.0)

    _hook_config(monkeypatch, None)
    assert delivery_hook.delivery_hook_config() is None
