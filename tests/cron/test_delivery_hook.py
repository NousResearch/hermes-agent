"""The optional cron post-send hook sees each settled queued delivery exactly once."""
import json
import sys
import threading
import time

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


def _wait_lines(path, count=1, timeout=5.0):
    """Wait for the hook's daemon thread to write *count* lines, then return them all."""
    deadline = time.monotonic() + timeout
    while True:
        if path.exists():
            lines = path.read_text(encoding="utf-8").strip().splitlines()
            if len(lines) >= count or time.monotonic() >= deadline:
                return lines
        elif time.monotonic() >= deadline:
            return []
        time.sleep(0.05)


def _record_script(tmp_path, name="record_hook.py", mode="a"):
    script = tmp_path / name
    script.write_text(
        "import sys\n"
        f"with open(sys.argv[1], {mode!r}, encoding='utf-8') as fh:\n"
        f"    fh.write(sys.stdin.read().strip() + '\\n')\n",
        encoding="utf-8",
    )
    return script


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
    script = _record_script(tmp_path)
    _hook_config(monkeypatch, {"command": [sys.executable, str(script), str(out)],
                               "timeout_seconds": 10})

    job = jobs.create_job(prompt="p", schedule="every 1h", deliver="telegram:fixture")
    scheduler.run_one_job(job)
    assert scheduler.drain_delivery_queue({}, None) == 1

    # The hook runs on its own daemon thread; wait for the line it writes.
    assert len(_wait_lines(out, 1)) == 1

    # A duplicate settlement of the same execution must not run the hook again.
    row = executions.latest_execution(job["id"])
    spawns = []
    real_fire = delivery_outcome._fire_delivery_hook
    monkeypatch.setattr(delivery_outcome, "_fire_delivery_hook",
                        lambda *args: (spawns.append(args), real_fire(*args)))
    delivery_outcome.settle_quietly(job["id"], row["id"])
    assert spawns == []

    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["event"] == "cron_delivery"
    assert payload["job_id"] == job["id"]
    assert payload["job_name"] == job["name"]
    assert payload["execution_id"] == row["id"]
    assert payload["outcome"] == ("delivered" if transport_ok else "failed")
    assert payload["finished_at"]
    assert "T" in payload["execution_started_at"]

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
    script = _record_script(tmp_path, mode="w")
    _hook_config(monkeypatch, [sys.executable, str(script), str(out)])
    monkeypatch.setattr("cron.delivery_queue.get_status", lambda execution_id: {
        "execution_id": execution_id, "status": "unknown",
        "finished_at": "2026-12-25T12:00:00+00:00", "error": "gateway died",
    })
    assert delivery_hook.notify_delivery("j", "e", "failed") is True
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["outcome"] == "unknown"
    assert payload["finished_at"] == "2026-12-25T12:00:00+00:00"


@pytest.mark.live_system_guard_bypass  # runs the configured hook as a real subprocess
def test_settled_outcome_wins_over_the_queue_row_status(tmp_path, monkeypatch):
    """A Bot Chat parked failure settles the ledger to ``failed`` while the queue row
    still says ``delivered``; the hook reports the outcome that was settled."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    out = tmp_path / "hook.json"
    script = _record_script(tmp_path, mode="w")
    _hook_config(monkeypatch, [sys.executable, str(script), str(out)])
    monkeypatch.setattr("cron.delivery_queue.get_status", lambda execution_id: {
        "execution_id": execution_id, "status": "delivered",
        "finished_at": "2026-12-25T12:00:00+00:00", "error": None,
    })
    assert delivery_hook.notify_delivery("j", "e", "failed") is True
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["outcome"] == "failed"


def test_suppressed_delivery_does_not_run_hook(tmp_path, monkeypatch):
    out = tmp_path / "hook.json"
    _hook_config(monkeypatch, [sys.executable, "-c",
                               f"open({str(out)!r}, 'w').write('x')"])
    assert delivery_hook.notify_delivery("j", "e", "suppressed") is False
    assert not out.exists()


def test_suppressed_settlement_reaches_notify_without_running_command(tmp_path, monkeypatch):
    out = tmp_path / "hook.json"
    _hook_config(monkeypatch, [sys.executable, "-c",
                               f"open({str(out)!r}, 'w').write('x')"])
    called = threading.Event()
    real_notify = delivery_hook.notify_delivery
    results = []

    def spy(*args):
        try:
            return real_notify(*args)
        finally:
            results.append(args)
            called.set()

    monkeypatch.setattr(delivery_hook, "notify_delivery", spy)
    monkeypatch.setattr(delivery_outcome, "_terminal",
                        lambda execution_id: ("suppressed", None))
    monkeypatch.setattr("cron.executions.settle_delivery_outcome",
                        lambda execution_id, outcome: True)
    monkeypatch.setattr(delivery_outcome, "_settle_job_record", lambda *args: True)

    assert delivery_outcome.settle_queued_delivery("job", "exec") is True
    assert called.wait(5), "the hook thread did not run"
    assert results == [("job", "exec", "suppressed")]
    assert not out.exists()


def test_timeout_is_a_bounded_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    argv = [sys.executable, "-c", "import time; time.sleep(30)"]
    monkeypatch.setattr(delivery_hook, "delivery_hook_config", lambda: (argv, 0.5))
    started = time.monotonic()
    assert delivery_hook.notify_delivery("j", "e", "delivered") is False
    assert time.monotonic() - started < 5


def test_unstartable_hook_is_a_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    missing = [str(tmp_path / "no-such-hook-binary")]
    monkeypatch.setattr(delivery_hook, "delivery_hook_config", lambda: (missing, 1.0))
    assert delivery_hook.notify_delivery("j", "e", "delivered") is False


def test_settlement_does_not_wait_for_the_hook(monkeypatch):
    release = threading.Event()
    seen = []

    def slow_hook(*args):
        seen.append((threading.current_thread().name, args))
        release.wait(15)
        return True

    monkeypatch.setattr(delivery_hook, "notify_delivery", slow_hook)
    monkeypatch.setattr(delivery_outcome, "_terminal",
                        lambda execution_id: ("delivered", None))
    monkeypatch.setattr("cron.executions.settle_delivery_outcome",
                        lambda execution_id, outcome: True)
    monkeypatch.setattr(delivery_outcome, "_settle_job_record", lambda *args: True)

    started = time.monotonic()
    assert delivery_outcome.settle_queued_delivery("job", "exec") is True
    elapsed = time.monotonic() - started
    release.set()
    assert elapsed < 2.0  # a synchronous hook would block for the full 15s wait
    deadline = time.monotonic() + 2
    while not seen and time.monotonic() < deadline:
        time.sleep(0.01)
    assert seen == [("cron-delivery-hook", ("job", "exec", "delivered"))]


def test_hook_thread_runs_in_the_callers_context(monkeypatch):
    """The profile/config scope is a ContextVar; the hook thread must see the caller's value."""
    import contextvars

    scope = contextvars.ContextVar("delivery_hook_scope", default="missing")
    seen = []
    done = threading.Event()

    def capture(*args):
        seen.append(scope.get())
        done.set()
        return True

    monkeypatch.setattr(delivery_hook, "notify_delivery", capture)
    monkeypatch.setattr(delivery_outcome, "_terminal",
                        lambda execution_id: ("delivered", None))
    monkeypatch.setattr("cron.executions.settle_delivery_outcome",
                        lambda execution_id, outcome: True)
    monkeypatch.setattr(delivery_outcome, "_settle_job_record", lambda *args: True)

    token = scope.set("profile-a")
    try:
        assert delivery_outcome.settle_queued_delivery("job", "exec") is True
    finally:
        scope.reset(token)
    assert done.wait(5), "the hook thread did not run"
    assert seen == ["profile-a"]


def test_hook_fires_when_the_job_record_write_fails(monkeypatch):
    seen = []
    monkeypatch.setattr(delivery_hook, "notify_delivery", lambda *args: seen.append(args) or True)
    monkeypatch.setattr(delivery_outcome, "_terminal",
                        lambda execution_id: ("delivered", None))
    monkeypatch.setattr("cron.executions.settle_delivery_outcome",
                        lambda execution_id, outcome: True)

    def boom(*args):
        raise OSError("jobs.json unwritable")

    monkeypatch.setattr(delivery_outcome, "_settle_job_record", boom)
    with pytest.raises(OSError):
        delivery_outcome.settle_queued_delivery("job", "exec")
    deadline = time.monotonic() + 2
    while not seen and time.monotonic() < deadline:
        time.sleep(0.01)
    assert seen == [("job", "exec", "delivered")]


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
