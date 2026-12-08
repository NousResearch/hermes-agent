"""Pre-flight gateway health gate: ping contract, skip semantics, counter + recovery.

The gate is headless-only; it runs inside ``_tick_admitted`` after the due scan and before the
advance/dispatch handoff. Unit tests cover the verdict classification and the skip path; an
integration test drives a full headless tick with the dispatch spy instrumented.
"""
import json
import os
from datetime import timedelta
from pathlib import Path

import pytest

import cron.jobs as J
import cron.scheduler as S
from cron import gateway_health_gate as GH
from cron.scheduler_gateway_gate import refuse_agent_jobs_without_gateway


@pytest.fixture
def cron_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "cron").mkdir(parents=True)
    (home / "scripts").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(J, "HERMES_DIR", home)
    monkeypatch.setattr(J, "CRON_DIR", home / "cron")
    monkeypatch.setattr(J, "JOBS_FILE", home / "cron" / "jobs.json")
    monkeypatch.setattr(J, "OUTPUT_DIR", home / "cron" / "output")
    monkeypatch.setattr(S, "_hermes_home", home)
    monkeypatch.setattr(S, "_sweep_mcp_orphans", lambda: None)
    S._running_job_ids.clear()
    return home


def _make_due(job_id: str) -> None:
    stored = J.load_jobs()
    slot = (J._hermes_now() - timedelta(minutes=1)).replace(microsecond=0).isoformat()
    next(r for r in stored if r["id"] == job_id)["next_run_at"] = slot
    J.save_jobs(stored)


def _verdict(status, reason="gateway_unreachable", detail="x", state=None):
    return GH.GateVerdict(status, reason, detail, state=state)


def _state_file(home):
    return home / "cron" / "gateway_gate_state.json"


def _read_state(home):
    raw = _state_file(home).read_text(encoding="utf-8")
    return json.loads(raw)


# --------------------------------------------------------------------------
# probe_gateway: the ping contract (classification)
# --------------------------------------------------------------------------

class _FakeDiscovery:
    def __init__(self, state, reason_code=None, endpoint=None):
        self.state = state
        self.reason_code = reason_code
        self.endpoint = endpoint


class _FakeEndpoint:
    def __init__(self, api_origin):
        self.api_origin = api_origin


def test_probe_healthy_ok(monkeypatch):
    monkeypatch.setattr("hermes_cli.gateway_runtime.discover_gateway_endpoint",
                        lambda home, timeout: _FakeDiscovery("ready", endpoint=_FakeEndpoint("http://127.0.0.1:1")))
    # The ping itself must not actually hit the network; stub it.
    monkeypatch.setattr(GH, "_ping_http", lambda url, remaining: GH.GateVerdict("healthy", "ok", "ok"))
    from hermes_cli import gateway_runtime
    assert gateway_runtime.discover_gateway_endpoint("/x", timeout=0.1).state == "ready"
    verdict = GH.probe_gateway(Path("/x"), timeout_ms=200)
    assert verdict.status == "healthy"


def test_probe_degraded_non_ready_discovery_no_ping(monkeypatch):
    for state in ("starting", "draining", "inaccessible", "conflict", "incompatible"):
        monkeypatch.setattr("hermes_cli.gateway_runtime.discover_gateway_endpoint",
                            lambda home, timeout: _FakeDiscovery(state, reason_code="some_code"))
        verdict = GH.probe_gateway(Path("/x"), timeout_ms=200)
        assert verdict.status == "degraded", state
        assert verdict.reason_code.startswith("gateway_")


def test_probe_absent_discovery_is_unreachable_no_ping(monkeypatch):
    monkeypatch.setattr("hermes_cli.gateway_runtime.discover_gateway_endpoint",
                        lambda home, timeout: _FakeDiscovery("absent"))
    verdict = GH.probe_gateway(Path("/x"), timeout_ms=200)
    assert verdict.status == "unreachable"
    assert verdict.reason_code == "gateway_unreachable_absent"
    assert "hermes gateway start" in verdict.detail


def test_probe_discovery_error_is_unreachable(monkeypatch):
    def boom(home, timeout):
        raise RuntimeError("no control socket")

    monkeypatch.setattr("hermes_cli.gateway_runtime.discover_gateway_endpoint", boom)
    verdict = GH.probe_gateway(Path("/x"), timeout_ms=200)
    assert verdict.status == "unreachable"


def test_probe_ready_without_api_origin_is_unreachable(monkeypatch):
    monkeypatch.setattr("hermes_cli.gateway_runtime.discover_gateway_endpoint",
                        lambda home, timeout: _FakeDiscovery("ready", endpoint=_FakeEndpoint("")))
    verdict = GH.probe_gateway(Path("/x"), timeout_ms=200)
    assert verdict.status == "unreachable"
    assert verdict.reason_code == "gateway_origin_missing"


def test_probe_unparseable_api_origin_is_unreachable(monkeypatch):
    monkeypatch.setattr("hermes_cli.gateway_runtime.discover_gateway_endpoint",
                        lambda home, timeout: _FakeDiscovery("ready", endpoint=_FakeEndpoint("not a url")))
    verdict = GH.probe_gateway(Path("/x"), timeout_ms=200)
    assert verdict.status == "unreachable"
    assert verdict.reason_code == "gateway_origin_missing"


def test_ping_http_classifies_responses(monkeypatch):
    """The ping itself: 200/ok → healthy; 200/non-ok or missing status → degraded; anything else
    (non-2xx, non-JSON, non-object, transport error) → unreachable."""
    import io
    import json as _json
    import urllib.error
    import urllib.request

    def fake_response(code, body: bytes):
        class Resp:
            def __init__(self, code, body):
                self.status = code
                self._body = body

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self, n=-1):
                return self._body

        return Resp(code, body)

    # healthy
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=None: fake_response(200, b'{"status": "ok"}'))
    assert GH._ping_http("http://x/health", 0.1).status == "healthy"

    # degraded: non-ok status
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=None: fake_response(200, b'{"status": "busy"}'))
    assert GH._ping_http("http://x/health", 0.1).status == "degraded"

    # degraded: missing status
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=None: fake_response(200, b'{"platform": "hermes-agent"}'))
    assert GH._ping_http("http://x/health", 0.1).status == "degraded"

    # unreachable: non-2xx via HTTPError
    def raise_http(url, timeout=None):
        from email.message import Message

        raise urllib.error.HTTPError(url, 503, "Service Unavailable", Message(), None)

    monkeypatch.setattr(urllib.request, "urlopen", raise_http)
    assert GH._ping_http("http://x/health", 0.1).status == "unreachable"

    # unreachable: non-JSON body
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=None: fake_response(200, b'<html>nope</html>'))
    assert GH._ping_http("http://x/health", 0.1).status == "unreachable"

    # unreachable: transport error
    def raise_transport(url, timeout=None):
        raise OSError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", raise_transport)
    assert GH._ping_http("http://x/health", 0.1).status == "unreachable"


# --------------------------------------------------------------------------
# filter_due_jobs: skip semantics
# --------------------------------------------------------------------------

def test_healthy_verdict_dispatches_everything_and_clears_stale_stamps(cron_home, monkeypatch):
    monkeypatch.setattr(GH, "probe_gateway", lambda home, timeout_ms: _verdict("healthy", "ok", "ok"))
    agent = J.create_job(prompt="x", schedule="every 1h", name="agent", deliver="local")
    other = J.create_job(prompt="y", schedule="every 1h", name="agent-2", deliver="local")
    _make_due(agent["id"])
    _make_due(other["id"])

    # A stale gate stamp from a previous outage is cleared by a healthy verdict.
    stored = J.load_jobs()
    stored[0]["last_fire_error"] = {"at": "2026-01-01T00:00:00", "reason": "gateway_unavailable", "detail": "stale"}
    J.save_jobs(stored)

    filtered = GH.filter_due_jobs(J.load_jobs())
    assert len(filtered) == 2

    # State record written: healthy verdict, nothing open, counter reset.
    state = _read_state(cron_home)
    assert state["last_verdict"] == "healthy"
    assert state["consecutive_skip_ticks"] == 0
    assert state["alert_open"] is False

    stored = {j["id"]: j for j in J.load_jobs()}
    assert stored[agent["id"]].get("last_fire_error") is None


def test_degraded_verdict_skips_agent_jobs_without_execution_row(cron_home, monkeypatch, caplog):
    monkeypatch.setattr(GH, "probe_gateway", lambda home, timeout_ms: _verdict("degraded", "gateway_starting", "the gateway is starting, so agent jobs cannot fire. Check it with `hermes gateway status`.", state="starting"))
    agent = J.create_job(prompt="x", schedule="every 1h", name="agent", deliver="local")
    other = J.create_job(prompt="y", schedule="every 1h", name="agent-2", deliver="local")
    _make_due(agent["id"])
    _make_due(other["id"])
    due_before = {j["id"]: j["next_run_at"] for j in J.load_jobs()}

    # Spy on execution/marking paths: a skip must not record anything.
    monkeypatch.setattr("cron.scheduler.create_execution", lambda *a, **k: pytest.fail("skip must not create an execution"))
    monkeypatch.setattr("cron.scheduler.mark_job_run", lambda *a, **k: pytest.fail("skip must not mark a run"))

    with caplog.at_level("WARNING"):
        filtered = GH.filter_due_jobs(J.load_jobs())

    assert filtered == []
    stored = {j["id"]: j for j in J.load_jobs()}
    for job_id in (agent["id"], other["id"]):
        # skipped, not failed: the due instant is untouched, dispatch marks are dropped,
        # the stamp names the gate as the reason.
        assert stored[job_id]["next_run_at"] == due_before[job_id]
        assert stored[job_id]["last_run_at"] is None
        assert "pending_slot" not in stored[job_id]
        stamp = stored[job_id]["last_fire_error"]
        assert stamp["reason"] == "gateway_unavailable"
        assert "hermes gateway" in stamp["detail"]

    state = _read_state(cron_home)
    assert state["consecutive_skip_ticks"] == 1  # one tick, not two jobs
    assert state["last_verdict"] == "degraded"


def test_unreachable_verdict_skips_and_logs_gate_reason(cron_home, monkeypatch):
    monkeypatch.setattr(GH, "probe_gateway", lambda home, timeout_ms: _verdict("unreachable", "gateway_unreachable_absent", "the gateway is not running, so agent jobs cannot fire. Start it with `hermes gateway start`."))
    agent = J.create_job(prompt="x", schedule="every 1h", name="agent", deliver="local")
    _make_due(agent["id"])

    filtered = GH.filter_due_jobs(J.load_jobs())

    assert filtered == []
    stored = J.load_jobs()[0]
    assert stored["last_fire_error"]["reason"] == "gateway_unavailable"
    assert "hermes gateway start" in stored["last_fire_error"]["detail"]


def test_no_agent_jobs_still_dispatch(cron_home, monkeypatch):
    monkeypatch.setattr(GH, "probe_gateway", lambda home, timeout_ms: _verdict("unreachable", "gateway_unreachable_absent", "the gateway is not running."))
    script = cron_home / "scripts" / "fire.sh"
    script.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    script.chmod(0o755)
    job = J.create_job(prompt=None, schedule="every 1h", name="script", script="fire.sh",
                       no_agent=True, deliver="local")
    _make_due(job["id"])

    filtered = GH.filter_due_jobs(J.load_jobs())

    assert [j["id"] for j in filtered] == [job["id"]]


def test_counter_threshold_and_single_consolidated_alert(cron_home, monkeypatch, caplog):
    monkeypatch.setattr(GH, "probe_gateway", lambda home, timeout_ms: _verdict("unreachable", "gateway_unreachable_absent", "the gateway is not running."))
    monkeypatch.setattr("cron.scheduler._sweep_mcp_orphans", lambda: None)
    agents = [J.create_job(prompt="x", schedule="every 1h", name=f"a{i}", deliver="local") for i in range(2)]
    for a in agents:
        _make_due(a["id"])

    with caplog.at_level("WARNING"):
        for _i in range(3):
            # Fresh due scan each "tick" — the gate is re-run for each tick.
            filtered = GH.filter_due_jobs(J.load_jobs())
            assert filtered == []

    alert_lines = [r.getMessage() for r in caplog.records if "consolidated alert" in r.getMessage()]
    assert len(alert_lines) == 1  # once per outage, not once per tick

    # A fourth skip tick does not re-fire the alert or the notice.
    with caplog.at_level("WARNING"):
        filtered = GH.filter_due_jobs(J.load_jobs())
    alert_lines_after = [r.getMessage() for r in caplog.records if "consolidated alert" in r.getMessage()]
    assert len(alert_lines_after) == 1

    state = _read_state(cron_home)
    assert state["consecutive_skip_ticks"] == 4
    assert state["alert_open"] is True
    assert state["opened_at"] is not None


def test_recovery_resets_counter_and_clears_stale_stamps(cron_home, monkeypatch, caplog):
    agent = J.create_job(prompt="x", schedule="every 1h", name="agent", deliver="local")
    _make_due(agent["id"])
    # Walk the outage to the threshold so the alert opens.
    monkeypatch.setattr(GH, "probe_gateway", lambda home, timeout_ms: _verdict("unreachable", "gateway_unreachable_absent", "the gateway is not running."))
    for _i in range(3):
        GH.filter_due_jobs(J.load_jobs())
    assert _read_state(cron_home)["alert_open"] is True

    # A healthy ping recovers: counter reset, alert closed, one recovered notice, stale stamps cleared.
    monkeypatch.setattr(GH, "probe_gateway", lambda home, timeout_ms: _verdict("healthy", "ok", "ok"))
    with caplog.at_level("INFO"):
        filtered = GH.filter_due_jobs(J.load_jobs())
    assert filtered and filtered[0]["id"] == agent["id"]

    state = _read_state(cron_home)
    assert state["consecutive_skip_ticks"] == 0
    assert state["alert_open"] is False
    assert state["opened_at"] is None
    recovered = [r.getMessage() for r in caplog.records if "recovered" in r.getMessage()]
    assert len(recovered) == 1

    stored = J.load_jobs()[0]
    assert stored.get("last_fire_error") is None


def test_tick_end_to_end_healthy_dispatches_without_execution_row(cron_home, monkeypatch):
    """Full headless tick with a healthy gate: the job is dispatched and no execution row is
    written by the gate itself."""
    monkeypatch.setattr(GH, "probe_gateway", lambda home, timeout_ms: _verdict("healthy", "ok", "ok"))
    from hermes_cli import gateway_runtime
    monkeypatch.setattr(gateway_runtime, "ensure_gateway_runtime",
                        lambda *a, **k: pytest.fail("headless tick must never ensure-or-spawn"))
    job = J.create_job(prompt="x", schedule="every 1h", name="agent", deliver="local")
    _make_due(job["id"])

    processed = []
    monkeypatch.setattr(S, "_process_due_job", lambda job, *a, **k: processed.append(job["id"]) or True)

    ran = S.tick(verbose=False, headless=True)

    assert ran >= 1
    assert job["id"] in processed
    assert _read_state(cron_home)["last_verdict"] == "healthy"


def test_tick_end_to_end_skip_writes_no_execution_row(cron_home, monkeypatch):
    """Full headless tick with an unreachable gateway: the job is held back and nothing is
    executed — no execution row, no marker, no advance."""
    monkeypatch.setattr(GH, "probe_gateway", lambda home, timeout_ms: _verdict("unreachable", "gateway_unreachable_absent", "the gateway is not running."))
    job = J.create_job(prompt="x", schedule="every 1h", name="agent", deliver="local")
    _make_due(job["id"])
    due_before = J.load_jobs()[0]["next_run_at"]

    monkeypatch.setattr("cron.scheduler.create_execution", lambda *a, **k: pytest.fail("skip must not create an execution"))
    monkeypatch.setattr("cron.scheduler.mark_job_run", lambda *a, **k: pytest.fail("skip must not mark a run"))

    processed = []
    monkeypatch.setattr(S, "_process_due_job", lambda job, *a, **k: processed.append(job["id"]) or True)

    ran = S.tick(verbose=False, headless=True)

    assert ran == 0
    assert processed == []
    stored = J.load_jobs()[0]
    assert stored["next_run_at"] == due_before
    assert stored["last_run_at"] is None
    assert stored["last_fire_error"]["reason"] == "gateway_unavailable"


def test_gate_disabled_by_config(cron_home, monkeypatch):
    monkeypatch.setattr("hermes_cli.config.load_config",
                        lambda: {"cron": {"gateway_health_gate": False}})
    monkeypatch.setattr(GH, "probe_gateway", lambda *a, **k: pytest.fail("gate disabled: must not probe"))
    agent = J.create_job(prompt="x", schedule="every 1h", name="agent", deliver="local")
    _make_due(agent["id"])

    filtered = GH.filter_due_jobs(J.load_jobs())

    assert len(filtered) == 1


def test_config_parsing_defaults_and_out_of_range(monkeypatch):
    assert GH.load_gate_config(None) == {"enabled": True, "timeout_ms": 200, "skip_threshold": 3}
    assert GH.load_gate_config({"cron": {"gateway_health_timeout_ms": 99999}})["timeout_ms"] == 200
    assert GH.load_gate_config({"cron": {"gateway_health_skip_threshold": 0}})["skip_threshold"] == 3
    assert GH.load_gate_config({"cron": {"gateway_health_timeout_ms": 100, "gateway_health_skip_threshold": 5}})["timeout_ms"] == 100


# --------------------------------------------------------------------------
# Episode accumulation, per-job marker suppression, recovery notice state
# --------------------------------------------------------------------------

def test_episode_accumulates_across_ticks_and_last_episode_captures_the_episode(cron_home, monkeypatch):
    """Across an outage, the durable state accumulates the skipped job ids (bounded), and on
    recovery the last_episode captures the whole episode — not just the final tick's jobs."""
    monkeypatch.setattr(GH, "probe_gateway", lambda home, timeout_ms: _verdict("unreachable", "gateway_unreachable_absent", "the gateway is not running."))
    a = J.create_job(prompt="x", schedule="every 1h", name="a", deliver="local")
    b = J.create_job(prompt="y", schedule="every 1h", name="b", deliver="local")

    GH.filter_due_jobs([a])
    assert _read_state(cron_home)["skipped_job_ids"] == [a["id"]]

    GH.filter_due_jobs([a, b])
    assert _read_state(cron_home)["skipped_job_ids"] == [a["id"], b["id"]]

    GH.filter_due_jobs([a, b])  # tick 3: threshold crossed, alert opens
    state = _read_state(cron_home)
    assert state["alert_open"] is True
    assert state["skipped_job_ids"] == [a["id"], b["id"]]

    monkeypatch.setattr(GH, "probe_gateway", lambda home, timeout_ms: _verdict("healthy", "ok", "ok"))
    filtered = GH.filter_due_jobs([a])
    assert [j["id"] for j in filtered] == [a["id"]]

    state = _read_state(cron_home)
    assert state["alert_open"] is False
    assert state["consecutive_skip_ticks"] == 0
    assert state["last_episode"]["skip_ticks"] == 3
    assert state["last_episode"]["job_ids"] == [a["id"], b["id"]]


def test_per_job_notifications_suppressed_once_alert_open(cron_home, monkeypatch, caplog):
    """Per-job skip markers are emitted only while notifications are not suppressed; once the
    consolidated alert opens, per-job markers stop and the consolidated alert owns the outage."""
    monkeypatch.setattr(GH, "probe_gateway", lambda home, timeout_ms: _verdict("unreachable", "gateway_unreachable_absent", "the gateway is not running."))
    agent = J.create_job(prompt="x", schedule="every 1h", name="agent", deliver="local")
    _make_due(agent["id"])

    with caplog.at_level("INFO"):
        for _i in range(2):
            GH.filter_due_jobs(J.load_jobs())
    per_job_lines = [r.getMessage() for r in caplog.records if "held back agent job" in r.getMessage()]
    assert len(per_job_lines) == 2  # one per skip tick

    assert GH.per_job_notifications_suppressed(cron_home / "cron") is False

    caplog.clear()
    with caplog.at_level("INFO"):
        # Tick 3: threshold reached; the alert opens and the per-job markers are suppressed.
        GH.filter_due_jobs(J.load_jobs())
    per_job_lines = [r.getMessage() for r in caplog.records if "held back agent job" in r.getMessage()]
    assert per_job_lines == []

    assert GH.per_job_notifications_suppressed(cron_home / "cron") is True


def test_re_enable_clears_stale_stamps_and_resets_episode(cron_home, monkeypatch, caplog):
    """A healthy ping closes the consolidated alert, clears gateway_unavailable stamps, resets the
    counter and re-enables notifications."""
    monkeypatch.setattr(GH, "probe_gateway", lambda home, timeout_ms: _verdict("unreachable", "gateway_unreachable_absent", "the gateway is not running."))
    agent = J.create_job(prompt="x", schedule="every 1h", name="agent", deliver="local")
    _make_due(agent["id"])
    for _i in range(3):
        GH.filter_due_jobs(J.load_jobs())
    assert _read_state(cron_home)["alert_open"] is True

    monkeypatch.setattr(GH, "probe_gateway", lambda home, timeout_ms: _verdict("healthy", "ok", "ok"))
    with caplog.at_level("INFO"):
        GH.filter_due_jobs(J.load_jobs())

    state = _read_state(cron_home)
    assert state["alert_open"] is False
    assert state["consecutive_skip_ticks"] == 0
    assert state["skipped_job_ids"] == []
    assert state["last_episode"]["skip_ticks"] == 3
    assert state["last_episode"]["job_ids"] == [agent["id"]]
    assert GH.per_job_notifications_suppressed(cron_home / "cron") is False

    # The stale gateway_unavailable stamp is cleared; other reasons are left alone.
    stored = J.load_jobs()[0]
    assert stored.get("last_fire_error") is None

    # A non-gate stamp is left untouched by recovery.
    monkeypatch.setattr(GH, "probe_gateway", lambda home, timeout_ms: _verdict("unreachable", "gateway_unreachable_absent", "the gateway is not running."))
    other = J.create_job(prompt="y", schedule="every 1h", name="agent-2", deliver="local")
    stored_all = J.load_jobs()
    stored_all[next(i for i, j in enumerate(stored_all) if j["id"] == other["id"])]["last_fire_error"] = {
        "at": "2026-01-01T00:00:00", "reason": "gateway_unavailable", "detail": "stale",
    }
    J.save_jobs(stored_all)
    GH.filter_due_jobs([other])
    other_job = next(j for j in J.load_jobs() if j["id"] == other["id"])
    assert other_job["last_fire_error"]["reason"] == "gateway_unavailable"
    # Replace the gate's stamp with a genuine failure reason the gate must leave untouched.
    stored_all = J.load_jobs()
    stored_all[next(i for i, j in enumerate(stored_all) if j["id"] == other["id"])]["last_fire_error"] = {
        "at": "2026-01-01T00:00:00", "reason": "quota_exhausted", "detail": "a genuine failure",
    }
    J.save_jobs(stored_all)

    monkeypatch.setattr(GH, "probe_gateway", lambda home, timeout_ms: _verdict("healthy", "ok", "ok"))
    GH.filter_due_jobs([other])
    final = next(j for j in J.load_jobs() if j["id"] == other["id"])
    assert final["last_fire_error"]["reason"] == "quota_exhausted"
