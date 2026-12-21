"""Scheduled OpenAI Responses requests, through the real cron owner and SDK."""

import argparse
import contextvars
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import httpx
import pytest

from cron import executions, jobs, scheduler
from hermes_cli import cron as cli
from hermes_cli.subcommands.cron import build_cron_parser
from hermes_time import now
from tools.cronjob_tools import CRONJOB_SCHEMA, _cronjob_handler


MODEL = "gpt-6.2-astra"
SLOT = "2026-10-04T00:00:00+00:00"


def test_tool_and_cli_round_trip(monkeypatch, capsys):
    from cron.job_definition import JOB_DEFINITION_FIELDS

    assert "openai_background" in JOB_DEFINITION_FIELDS
    option = CRONJOB_SCHEMA["parameters"]["properties"]["openai_background"]
    assert set(option["enum"]) == {"2h", "8h", "off"}
    parser = argparse.ArgumentParser()
    build_cron_parser(parser.add_subparsers(), cmd_cron=cli.cron_command)
    monkeypatch.setattr(cli, "_warn_if_gateway_not_running", lambda: None)
    assert cli.cron_create(parser.parse_args(["cron", "create", "every 1d", "digest",
                                               "--openai-background", "2h"])) == 0
    job, = jobs.load_jobs()
    assert job["openai_background"] == "2h"
    assert cli.cron_edit(parser.parse_args(["cron", "edit", job["id"], "--openai-background", "8h"])) == 0
    capsys.readouterr()
    cli.cron_list()
    assert "OpenAI background: 8h" in capsys.readouterr().out
    result = json.loads(_cronjob_handler({"action": "update", "job_id": job["id"], "openai_background": "off"}))
    assert result["success"] and "openai_background" not in (jobs.get_job(job["id"]) or {})
    created = json.loads(_cronjob_handler({"action": "create", "schedule": "1h", "prompt": "brief",
                                           "openai_background": "2h"}))
    assert (jobs.get_job(created["job_id"]) or {})["openai_background"] == "2h"


def test_invalid_window_does_not_change_job():
    job = jobs.create_job(prompt="digest", schedule="1h")
    assert "openai_background" not in job
    with pytest.raises(ValueError, match="openai_background"):
        jobs.update_job(job["id"], {"openai_background": "24h"})
    assert "openai_background" not in (jobs.get_job(job["id"]) or {})


@pytest.fixture
def fire(monkeypatch, cron_owner):
    from run_agent import AIAgent

    def run(handler, *, window="8h", slot=SLOT, model=MODEL, provider="openai-api",
            url="https://api.openai.com/v1", mode="codex_responses", job_id="digest"):
        job = {"id": job_id, "prompt": "Report", "model": model, "provider": provider, "enabled_toolsets": ["file"]}
        if window:
            job["openai_background"] = window
        execution = executions.create_execution(job["id"], source="builtin", scheduled_instant=slot)
        monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", lambda **kw: {
            "provider": provider, "api_mode": mode, "base_url": url, "api_key": "test",
            "request_overrides": {"service_tier": "priority"},
        })
        monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda self, request: handler(request))
        return scheduler.run_job(job, execution_id=execution["id"])

    monkeypatch.setattr(AIAgent, "_save_trajectory", lambda *a, **k: None)
    return run


def _response(status, output=None, response_id="resp_digest"):
    return {"id": response_id, "object": "response", "status": status, "model": MODEL,
            "output": output or [], "usage": {"input_tokens": 30, "output_tokens": 5, "total_tokens": 35}}


_TEXT = {"type": "message", "role": "assistant", "status": "completed",
         "content": [{"type": "output_text", "text": "Reported", "annotations": []}]}


def _foreground():
    events = [{"type": "response.output_item.done", "output_index": 0, "item": _TEXT},
              {"type": "response.completed", "response": _response("completed", [_TEXT])}]
    return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                          content="".join(f"data: {json.dumps(e)}\n\n" for e in events))


@pytest.mark.parametrize("window", ["2h", "8h"])
def test_scheduled_tool_loop_polls_each_response(fire, monkeypatch, tmp_path, window):
    audit, bodies, paths = [], [], []
    monkeypatch.setattr(scheduler, "_write_usage_audit", audit.append)
    note = tmp_path / "note.txt"
    note.write_text("digest data")
    tool = {"type": "function_call", "name": "read_file", "call_id": "call_digest",
            "arguments": json.dumps({"path": str(note)})}
    statuses = iter(["in_progress", "completed", "completed"])

    def handle(request):
        paths.append((request.method, request.url.path))
        if request.method == "POST":
            body = json.loads(request.content)
            bodies.append(body)
            if body.get("stream"):
                return _foreground()
            return httpx.Response(200, json=_response("queued", response_id=f"resp_{len(bodies)}"))
        status = next(statuses)
        output = [_TEXT] if len(bodies) > 1 else [tool]
        return httpx.Response(200, json=_response(status, output if status == "completed" else [], f"resp_{len(bodies)}"))

    success, _, final, error = fire(handle, window=window)
    assert success and final == "Reported", error
    post, get = ("POST", "/v1/responses"), ("GET", "/v1/responses/resp_1")
    assert paths == [post, get, get, post, ("GET", "/v1/responses/resp_2")]
    for body in bodies:
        assert body["background"] is True and body["stream"] is False and body["store"] is False
        assert body["service_tier"] == "default"
        assert body["background_options"]["completion_window"] == window
    assert bodies[0]["background_options"]["continuation_id"] == bodies[1]["background_options"]["continuation_id"]
    assert any(i.get("type") == "function_call_output" and "digest data" in i["output"] for i in bodies[1]["input"])
    assert audit[0]["total_tokens"] == 70
    assert audit[0]["openai_background"] == window


@pytest.fixture
def watchdogs(monkeypatch):
    """Observe both real watchdogs and shorten only their sampling intervals."""
    from agent.turn_facade_lease import DurableTurnLease

    cron_limits, turn_limits, leases = [], [], []
    loop, start = scheduler._inactivity_watchdog_loop, DurableTurnLease.start

    def watch(**kwargs):
        cron_limits.append(kwargs["limit_s"])
        kwargs["poll_s"] = 0.05
        return loop(**kwargs)

    def start_turn(lease):
        leases.append(lease)
        if lease.watchdog:
            turn_limits.append(lease.watchdog._timeout_s)
            lease.watchdog._poll_s = 0.05
        start(lease)

    monkeypatch.setattr(scheduler, "_inactivity_watchdog_loop", watch)
    monkeypatch.setattr(DurableTurnLease, "start", start_turn)
    monkeypatch.delenv("HERMES_CRON_TIMEOUT", raising=False)
    return cron_limits, turn_limits, leases


@pytest.mark.parametrize("window, budget", [("2h", 7800), ("8h", 29400)])
@pytest.mark.parametrize("cron, turn, outcome", [
    (None, None, "within"), (None, None, "expired"),
    (600, None, "cron_override"), (None, 600, "turn_override"),
    (0, None, "within"), (None, 0, "within"),
])
def test_scheduled_idle_budget(fire, watchdogs, monkeypatch, window, budget, cron, turn, outcome):
    from hermes_cli.config import get_config_path

    cron_limits, turn_limits, leases = watchdogs
    if cron is not None:
        monkeypatch.setenv("HERMES_CRON_TIMEOUT", str(cron))
    if turn is not None:
        get_config_path().write_text(f"agent:\n  turn_liveness:\n    timeout_s: {turn}\n")
    # Accelerate the monitor's existing progress cadence, not the idle clock.
    wait = scheduler.concurrent.futures.wait
    monkeypatch.setattr(scheduler.concurrent.futures, "wait", lambda fs, timeout: wait(fs, timeout=0.05))
    monkeypatch.setattr(scheduler, "_RUN_CLAIM_HEARTBEAT_SECONDS", 0.1)
    idle = {"within": budget - 60, "expired": budget + 1}.get(outcome, 601)
    cancelled = threading.Event()
    paths, progress, activity = [], [], []

    def handle(request):
        paths.append(request.url.path)
        if request.url.path.endswith("/cancel"):
            cancelled.set()
            return httpx.Response(200, json=_response("cancelled"))
        agent = leases[0].agent
        if request.method == "POST":
            # Age the shared clock once. Neither GET may refresh it.
            with agent._liveness_activity_lock():
                agent._last_activity_ts -= idle
        activity.append(agent._last_activity_ts)
        if request.method == "GET":
            row = executions.get_execution(agent._cron_background.continuation_id)
            assert row
            progress.append(row["progress_at"])
        if len(paths) >= 3:
            return httpx.Response(200, json=_response("completed", [_TEXT]))
        return httpx.Response(200, json=_response("queued"))

    success, _, final, error = fire(handle, window=window)
    if outcome == "within":
        assert success and final == "Reported", error
        assert paths == ["/v1/responses", "/v1/responses/resp_digest", "/v1/responses/resp_digest"]
        assert len(set(activity)) == 1
        # A separate worker's stale-run sweep reclaims two hours of ledger silence.
        assert progress[0] and progress[1] != progress[0]
    else:
        assert not success and error
        assert cancelled.wait(5)
        assert paths.count("/v1/responses/resp_digest/cancel") == 1
        if outcome == "cron_override":
            assert "limit 600s" in error
        if outcome == "turn_override":
            assert "no progress" in (leases[0].interrupt_message or "")
    assert cron_limits == ([] if cron == 0 else [cron or budget])
    assert turn_limits == ([] if turn == 0 else [turn or budget])


def test_manual_fire_matches_unconfigured_request(fire, monkeypatch, watchdogs):
    monkeypatch.setattr("cron.scheduler_prompt._run_time_line", lambda job: SLOT)
    bodies = []

    def handle(request):
        bodies.append(request.content)
        return _foreground()

    assert fire(handle, window=None)[0]
    assert fire(handle, slot=None)[0]
    assert len(bodies) == 2 and bodies[0] == bodies[1]
    body = json.loads(bodies[0])
    assert body["stream"] and not body["store"] and body["service_tier"] == "priority"
    assert "background" not in body and "background_options" not in body
    assert watchdogs[:2] == ([600, 600], [600, 600])


@pytest.mark.parametrize("route", [{"model": "gpt-5.4"}, {"url": "https://api.openai.com.example/v1"},
                                   {"provider": "custom", "mode": "chat_completions", "url": "https://example.org/v1"}])
def test_unsupported_route_uses_normal_request(fire, route, caplog, monkeypatch, watchdogs):
    seen, audit = [], []
    monkeypatch.setattr(scheduler, "_write_usage_audit", audit.append)

    def handle(request):
        if not request.url.path.endswith(("/responses", "/chat/completions")):
            return httpx.Response(404)
        seen.append(json.loads(request.content))
        if request.url.path.endswith("/chat/completions"):
            chunk = {"id": "chatcmpl_test", "choices": [{"index": 0, "delta": {"content": "Reported"}, "finish_reason": "stop"}]}
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                                  content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")
        return _foreground()

    with caplog.at_level(logging.INFO):
        success, _, final, error = fire(handle, **route)
    assert success and final == "Reported", error
    assert len(seen) == 1 and "background" not in seen[0] and "background_options" not in seen[0]
    assert caplog.text.count("openai_background not applied") == 1
    assert audit[0]["openai_background"] == "not applied"
    assert watchdogs[:2] == ([600], [600])


def test_background_wait_does_not_extend_concurrent_ordinary_job(fire, watchdogs):
    waiting, release = threading.Event(), threading.Event()

    def handle(request):
        if request.method == "GET":
            waiting.set()
            assert release.wait(15)
            return httpx.Response(200, json=_response("completed", [_TEXT]))
        if json.loads(request.content).get("background"):
            return httpx.Response(200, json=_response("queued"))
        return _foreground()

    with ThreadPoolExecutor(max_workers=1) as pool:
        background = pool.submit(contextvars.copy_context().run, fire, handle, model=MODEL + "-900k")
        try:
            assert waiting.wait(15)
            assert fire(handle, job_id="ordinary", window=None)[0]
            assert watchdogs[:2] == ([29400, 600], [29400, 600])
        finally:
            release.set()
        assert background.result()[0]


def test_cli_run_then_tick_same_stored_job(monkeypatch, cron_owner, watchdogs):
    from hermes_cli import runtime_provider

    seen = []

    def respond(self, request):
        if "/responses" not in request.url.path:
            return httpx.Response(404)
        body = json.loads(request.content or b"{}")
        window = body.get("background_options", {}).get("completion_window")
        seen.append((request.method, request.url.path, body.get("stream"), body.get("background"), window))
        if request.method == "GET":
            return httpx.Response(200, json=_response("completed", [_TEXT]))
        if body.get("background"):
            return httpx.Response(200, json=_response("queued"))
        return _foreground()

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    resolve = runtime_provider.resolve_runtime_provider
    monkeypatch.setattr(runtime_provider, "resolve_runtime_provider", lambda **kw: resolve(**dict(kw, explicit_api_key="test")))
    monkeypatch.setattr(cli, "_warn_if_gateway_not_running", lambda: None)
    parser = argparse.ArgumentParser()
    build_cron_parser(parser.add_subparsers(), cmd_cron=cli.cron_command)

    def cron(*args):
        return cli.cron_command(parser.parse_args(["cron", *args]))

    assert cron("create", "every 1d", "Review", "--provider", "openai-api", "--model", MODEL,
                "--openai-background", "8h", "--deliver", "local") == 0
    job, = jobs.load_jobs()
    assert cron("run", job["id"]) == 0
    manual = executions.latest_execution(job["id"])
    assert manual and not manual["scheduled_instant"] and manual["status"] == "completed"
    assert seen == [("POST", "/v1/responses", True, None, None)]
    job, = jobs.load_jobs()
    job["next_run_at"] = (now() - timedelta(seconds=5)).isoformat()
    jobs.save_jobs([job])
    scheduler.tick(verbose=False, sync=True)
    scheduled = executions.latest_execution(job["id"])
    assert scheduled and scheduled["scheduled_instant"] and scheduled["status"] == "completed"
    assert seen[1:] == [("POST", "/v1/responses", False, True, "8h"),
                        ("GET", "/v1/responses/resp_digest", None, None, None)]
    assert watchdogs[:2] == ([600, 29400], [600, 29400])


@pytest.mark.parametrize("blocked_read", [False, True])
def test_cron_timeout_cancels_pending_response(fire, monkeypatch, blocked_read):
    pending, cancelled, aborted = threading.Event(), threading.Event(), threading.Event()
    paths = []

    def handle(request):
        paths.append((request.method, request.url.path))
        if request.url.path.endswith("/cancel"):
            cancelled.set()
            return httpx.Response(503, json={"error": {"message": "cancel failed"}})
        if request.method == "POST" and json.loads(request.content).get("stream"):
            return _foreground()
        if not blocked_read:
            pending.set()
        elif request.method == "GET":
            pending.set()
            if aborted.wait(12):
                raise httpx.ReadError("socket interrupted")
            return httpx.Response(200, json=_response("completed", [_TEXT]))
        return httpx.Response(200, json=_response("queued"))

    monkeypatch.setattr("run_agent.AIAgent._abort_request_openai_client", lambda *a, **k: aborted.set())
    monkeypatch.setattr(scheduler, "_inactivity_watchdog_loop", lambda **kw: pending.wait(10))
    success, _, _, error = fire(handle)
    assert not success and "idle for" in error
    assert cancelled.wait(5)
    assert paths.count(("POST", "/v1/responses/resp_digest/cancel")) == 1
    assert paths.count(("POST", "/v1/responses")) == 1
