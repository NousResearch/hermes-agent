"""Durable cron failure incidents: signature dedup, lifecycle, ack, CLI."""

from __future__ import annotations

import argparse
import sys
from datetime import timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from cron import incidents
import cron.jobs as cron_jobs
import cron.scheduler as sched
from hermes_time import now as _hermes_now


def _point_db(monkeypatch, tmp_path):
    """Point the incident store at a throwaway executions.db (same file shape
    the scheduler uses). ``cron.executions.EXECUTIONS_FILE`` stays None so the
    incident store falls back to its own override."""
    monkeypatch.setattr(incidents, "EXECUTIONS_FILE", tmp_path / "cron" / "executions.db")
    return incidents


def _job(**overrides):
    job = {
        "id": "incident-gating-test",
        "name": "incident gating test",
        "prompt": "hello",
        "enabled": True,
        "state": "scheduled",
        "schedule": {"kind": "interval", "minutes": 5, "display": "every 5m"},
        "deliver": "slack:alerts",
        "model": "test-model",
        "provider": None,
        "provider_snapshot": "openrouter",
        "base_url": None,
    }
    job.update(overrides)
    return job


def _tick_failing(job, tmp_path, deliveries, error="boom unrelated", *, settle=False):
    """Run one run_one_job tick whose agent raises ``error`` (the failure
    path that composes the per-run failure ping). Mirrors the preflight alert-once
    harness so the incident gating is exercised through the real scheduler.
    ``settle=True`` emulates the durable queue's drain, which marks the incident
    alerted once the ping has left the process (``drain_delivery_queue.send``)."""

    (tmp_path / "config.yaml").write_text(
        "platforms:\n  slack:\n    enabled: true\n    token: xoxb-test\n"
    )

    def fake_deliver(execution_id, jb, content, **kwargs):
        deliveries.append(content)
        if settle and kwargs.get("for_failure"):
            sched._mark_incident_alerted(jb.get("_failure_incident_id"))
        return {"status": "pending"}

    with cron_jobs.use_cron_store(tmp_path), \
         patch("cron.scheduler._hermes_home", tmp_path), \
         patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
         patch("hermes_cli.env_loader.load_hermes_dotenv"), \
         patch("hermes_cli.env_loader.reset_secret_source_cache"), \
         patch("tools.mcp.manager.discover_mcp_tools", return_value=[]), \
         patch("hermes_cli.runtime_provider.resolve_runtime_provider",
               return_value={
                   "api_key": "test-key",
                   "base_url": "https://example.invalid/v1",
                   "provider": "openrouter",
                   "api_mode": "chat_completions",
               }), \
         patch("cron.delivery_queue.enqueue", side_effect=fake_deliver), \
         patch("run_agent.AIAgent") as mock_agent_cls:
        mock_agent = MagicMock()
        mock_agent.run_conversation.side_effect = (
            error if isinstance(error, BaseException) else RuntimeError(error))
        mock_agent_cls.return_value = mock_agent
        sched.run_one_job(dict(job))
        assert mock_agent.run_conversation.called
    return mock_agent_cls.called


# ── Store + dedup ──────────────────────────────────────────────────────────


def test_new_failure_creates_incident_and_is_new(monkeypatch, tmp_path):
    inc = _point_db(monkeypatch, tmp_path)

    inc_id, is_new = inc.upsert_incident("job-1", "Provider timeout: read timed out")

    assert is_new is True
    assert inc_id.startswith("job-1_")
    row = inc.get_incident(inc_id)
    assert row is not None
    assert row["job_id"] == "job-1"
    assert row["state"] == "detected"
    assert row["failure_type"] == "timeout"
    assert row["first_seen_at"] == row["last_seen_at"]
    assert inc.count_incidents() == 1


def test_incidents_list_newest_instant_first_across_dst_fall_back(monkeypatch, tmp_path):
    """01:10-05:00 is 20 minutes after 01:50-04:00 but sorts first as text."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    inc = _point_db(monkeypatch, tmp_path)
    new_york = ZoneInfo("America/New_York")
    monkeypatch.setattr(
        inc, "_hermes_now", lambda: datetime(2026, 11, 1, 1, 50, tzinfo=new_york, fold=0)
    )
    earlier, _ = inc.upsert_incident("job-1", "first failure")
    monkeypatch.setattr(
        inc, "_hermes_now", lambda: datetime(2026, 11, 1, 1, 10, tzinfo=new_york, fold=1)
    )
    later, _ = inc.upsert_incident("job-2", "second failure")

    assert [row["id"] for row in inc.list_incidents()] == [later, earlier]


def test_same_signature_dedups_same_incident(monkeypatch, tmp_path):
    inc = _point_db(monkeypatch, tmp_path)

    id1, new1 = inc.upsert_incident("job-1", "Provider timeout: read timed out")
    id2, new2 = inc.upsert_incident("job-1", "PROVIDER TIMEOUT: read timed out   ")

    assert id1 == id2, "normalized (case/whitespace) signature must dedup"
    assert new1 is True
    assert new2 is False
    assert inc.count_incidents() == 1
    # Refresh updates last_seen but never resets an open state.
    assert inc.get_incident(id1)["state"] == "detected"


# ── Redaction / classification ─────────────────────────────────────────────


def test_redaction_applied_to_incident_error(monkeypatch, tmp_path):
    # agent.redact snapshots _REDACT_ENABLED from HERMES_REDACT_SECRETS at
    # module-import time. When another collected test module imports the
    # gateway/scheduler chain (e.g. test_codex_execution_paths.py), that
    # import happens at COLLECTION time — before the conftest env scrub —
    # so a developer shell exporting HERMES_REDACT_SECRETS=false freezes
    # redaction off and this test fails only in full-directory runs.
    # Pin the flag explicitly, matching the repo-wide pattern.
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True, raising=False)
    inc = _point_db(monkeypatch, tmp_path)
    secret = "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghij"

    inc_id, _ = inc.upsert_incident("job-1", f"failed: {secret} boom")

    row = inc.get_incident(inc_id)
    assert secret not in row["error"]
    assert "boom" in row["error"]


def test_error_truncated_to_bounded_length(monkeypatch, tmp_path):
    inc = _point_db(monkeypatch, tmp_path)
    long_error = "x" * 2000

    inc_id, _ = inc.upsert_incident("job-1", long_error)

    assert len(inc.get_incident(inc_id)["error"]) <= 500


def test_failure_type_classification(monkeypatch, tmp_path):
    inc = _point_db(monkeypatch, tmp_path)
    cases = [
        ("delivery failed for telegram chat", "delivery"),
        ("Provider read timed out after 60s", "timeout"),
        ("authentication failed: invalid API key", "auth"),
        ("HTTP 429: rate limit exceeded", "rate_limit"),
        ("configuration validation blocked the run", "config"),
        ("script exited with code 1", "script"),
        ("agent crashed mid-conversation", "agent"),
        ("something completely unexpected happened", "unknown"),
    ]
    for error, expected in cases:
        assert inc._classify_failure_type(error) == expected, (error, expected)


# ── Lifecycle / ack ────────────────────────────────────────────────────────


def test_lifecycle_transitions(monkeypatch, tmp_path):
    inc = _point_db(monkeypatch, tmp_path)
    inc_id, _ = inc.upsert_incident("job-1", "boom")

    assert inc.get_incident(inc_id)["state"] == "detected"
    assert inc.set_incident_state(inc_id, "alerted") is True
    assert inc.set_incident_state(inc_id, "closed") is True
    row = inc.get_incident(inc_id)
    assert row["state"] == "closed"
    assert row["acked_at"] and row["closed_at"]

    # Closed is terminal for that signature: no re-open, no re-transition.
    assert inc.set_incident_state(inc_id, "alerted") is False
    assert inc.set_incident_state(inc_id, "closed") is False
    assert inc.ack_incident(inc_id) is False
    assert inc.get_incident(inc_id)["state"] == "closed"

    # Invalid states are rejected, not raised.
    assert inc.set_incident_state(inc_id, "bogus") is False
    assert inc.list_incidents(state="bogus") == []
    assert inc.count_incidents(state="bogus") == 0


def test_acked_signature_stays_closed_on_refresh(monkeypatch, tmp_path):
    """Ack is per-signature: upserting the same error after ack must NOT
    resurrect the incident — a changed error is what mints a new one."""
    inc = _point_db(monkeypatch, tmp_path)
    inc_id, _ = inc.upsert_incident("job-1", "same failure text")
    inc.ack_incident(inc_id)

    same_id, is_new = inc.upsert_incident("job-1", "SAME FAILURE TEXT")

    assert same_id == inc_id
    assert is_new is False
    assert inc.get_incident(inc_id)["state"] == "closed"


# ── Missing DB / lazy schema ───────────────────────────────────────────────


# ── Scheduler gating ───────────────────────────────────────────────────────


def test_repeat_failure_alerts_once_then_reminds_after_cooldown(monkeypatch, tmp_path, cron_owner):
    """Same job + same error: the first failing run delivers, the repeat is withheld (but still
    recorded as a run), one reminder goes out once ``cron.failure_repeat_alert_hours`` has
    elapsed, and a green run re-arms the signature so the same error alerts again."""
    inc = _point_db(monkeypatch, tmp_path)
    deliveries = []
    # A real (non-local) lane: the ping leaves the process, so the incident is marked alerted.
    job = _job()
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        _tick_failing(job, tmp_path, deliveries, error="repeat boom", settle=True)
        _tick_failing(job, tmp_path, deliveries, error="repeat boom", settle=True)
        assert len(deliveries) == 1, "an alerted signature must not re-ping on every run"
        rows = inc.list_incidents()
        assert len(rows) == 1 and rows[0]["state"] == "alerted" and rows[0]["alerted_at"]
        stored = next(j for j in cron_jobs.load_jobs() if j["id"] == job["id"])
        assert stored["last_status"] == "error", "the withheld run is still recorded"

        # Cooldown elapsed: exactly one reminder, then silent again.
        stale = (_hermes_now() - timedelta(hours=7)).isoformat()
        with inc._transaction() as conn:
            conn.execute("UPDATE cron_incidents SET alerted_at=?", (stale,))
        _tick_failing(job, tmp_path, deliveries, error="repeat boom", settle=True)
        _tick_failing(job, tmp_path, deliveries, error="repeat boom", settle=True)
        assert len(deliveries) == 2, "one reminder after the cooldown, not one per run"

        # Recovery re-arms: the same error after a green run alerts immediately.
        sched._resolve_incidents_for_recovered_job(job)
        _tick_failing(job, tmp_path, deliveries, error="repeat boom", settle=True)
        assert len(deliveries) == 3
        assert inc.count_incidents() == 1


def test_ack_suppresses_alert_until_signature_changes(monkeypatch, tmp_path, cron_owner):
    inc = _point_db(monkeypatch, tmp_path)
    deliveries = []
    job = _job()
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        # First failure: alert delivered, incident minted.
        _tick_failing(job, tmp_path, deliveries, error="boom signature A")
        assert len(deliveries) == 1
        rows = inc.list_incidents()
        assert len(rows) == 1 and rows[0]["state"] == "detected"
        inc_id = rows[0]["id"]

        # Acknowledge it.
        assert inc.ack_incident(inc_id) is True

        # Same signature: alert suppressed, incident stays closed.
        _tick_failing(job, tmp_path, deliveries, error="boom signature A")
        assert len(deliveries) == 1, "acked signature must not re-ping"
        assert inc.get_incident(inc_id)["state"] == "closed"

        # Changed signature: new incident, alert again.
        _tick_failing(job, tmp_path, deliveries, error="boom signature B")
        assert len(deliveries) == 2, "changed signature must re-alert"
        assert inc.count_incidents() == 2


def test_ack_holds_when_only_a_measured_duration_differs(monkeypatch, tmp_path, cron_owner):
    """The inactivity watchdog polls every few seconds, so the same stall reports a slightly
    different idle time each run. That is the same failure: the ack must keep it silent."""
    inc = _point_db(monkeypatch, tmp_path)
    deliveries = []
    job = _job()
    stall = "Cron job 'x' idle for {}s (limit 600s) — last activity: waiting for tool"
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        _tick_failing(job, tmp_path, deliveries, error=stall.format(601))
        assert len(deliveries) == 1
        (first,) = inc.list_incidents()
        assert inc.ack_incident(first["id"]) is True

        _tick_failing(job, tmp_path, deliveries, error=stall.format(604))

        assert len(deliveries) == 1, "acked stall must not re-ping on a new idle reading"
        assert [row["id"] for row in inc.list_incidents()] == [first["id"]]


def test_mark_incident_alerted_sets_state_never_resurrects(monkeypatch, tmp_path):
    """The post-delivery 'alerted' transition records that a ping went out,
    and is a no-op on a closed (acked) incident — it can never resurrect one."""
    inc = _point_db(monkeypatch, tmp_path)

    inc_id, _ = inc.upsert_incident("job-1", "boom")
    sched._mark_incident_alerted(inc_id)
    assert inc.get_incident(inc_id)["state"] == "alerted"

    inc.ack_incident(inc_id)
    sched._mark_incident_alerted(inc_id)
    assert inc.get_incident(inc_id)["state"] == "closed"

    # Best-effort: bad/missing ids never raise.
    sched._mark_incident_alerted(None)
    sched._mark_incident_alerted("nonexistent")


def test_best_effort_incident_store_failure_returns_false(monkeypatch, tmp_path):
    """An incident-store error must never break the cron delivery path."""
    _point_db(monkeypatch, tmp_path)
    with patch("cron.incidents.upsert_incident",
               side_effect=RuntimeError("db locked")):
        assert sched._upsert_incident_for_failure(_job(), "boom") == (False, None)


# ── CLI ────────────────────────────────────────────────────────────────────


def test_cli_list_and_ack(monkeypatch, tmp_path, capsys):
    from hermes_cli.cron import cron_incidents

    inc = _point_db(monkeypatch, tmp_path)
    inc_id, _ = inc.upsert_incident("job-1", "provider timeout boom")

    # List.
    list_args = argparse.Namespace(
        incident_action="list", state=None, incident_id=None
    )
    assert cron_incidents(list_args) == 0
    out = capsys.readouterr().out
    assert inc_id in out
    assert "job-1" in out

    # State filter.
    filter_args = argparse.Namespace(
        incident_action="list", state="closed", incident_id=None
    )
    assert cron_incidents(filter_args) == 0
    out = capsys.readouterr().out
    assert "No cron failure incidents recorded." in out

    # Ack.
    ack_args = argparse.Namespace(
        incident_action="ack", state=None, incident_id=inc_id
    )
    assert cron_incidents(ack_args) == 0
    assert inc.get_incident(inc_id)["state"] == "closed"
    out = capsys.readouterr().out
    assert "acknowledged" in out.lower()

    # Ack again: already closed, still a clean exit.
    assert cron_incidents(ack_args) == 0
    out = capsys.readouterr().out
    assert "already closed" in out.lower()

    # Ack with a missing id is a usage error.
    missing_args = argparse.Namespace(
        incident_action="ack", state=None, incident_id=None
    )
    assert cron_incidents(missing_args) == 1
def test_alerted_gate_honours_cooldown_opt_out_and_legacy_rows(monkeypatch, tmp_path):
    """Unit level: ``alerted`` withholds only inside the cooldown; ``0`` restores per-run
    alerts; a pre-migration row (state alerted, no ``alerted_at``) delivers rather than
    swallowing the alert; ``closed`` still wins regardless of the cooldown."""
    inc = _point_db(monkeypatch, tmp_path)
    monkeypatch.setattr(sched, "_failure_repeat_alert_hours", lambda: 6.0)
    job = _job()
    withheld, inc_id = sched._upsert_incident_for_failure(job, "repeat boom")
    assert withheld is False and inc_id is not None
    sched._mark_incident_alerted(inc_id)
    assert inc.get_incident(inc_id)["state"] == "alerted"
    assert sched._upsert_incident_for_failure(job, "repeat boom") == (True, inc_id)

    monkeypatch.setattr(sched, "_failure_repeat_alert_hours", lambda: 0)
    assert sched._upsert_incident_for_failure(job, "repeat boom") == (False, inc_id)

    monkeypatch.setattr(sched, "_failure_repeat_alert_hours", lambda: 6.0)
    with inc._transaction() as conn:
        conn.execute("UPDATE cron_incidents SET alerted_at=NULL WHERE id=?", (inc_id,))
    assert sched._upsert_incident_for_failure(job, "repeat boom") == (False, inc_id)

    # Re-alerting restarts the window (the reminder stamps alerted_at again).
    sched._mark_incident_alerted(inc_id)
    assert inc.get_incident(inc_id)["alerted_at"]
    assert sched._upsert_incident_for_failure(job, "repeat boom") == (True, inc_id)

    assert inc.ack_incident(inc_id) is True
    monkeypatch.setattr(sched, "_failure_repeat_alert_hours", lambda: 0)
    assert sched._upsert_incident_for_failure(job, "repeat boom") == (True, inc_id)


# ── Gateway restart noise ──────────────────────────────────────────────────

_DRAINING = "GatewayUnavailableError: Gateway draining: update_paused"


@pytest.fixture
def store(monkeypatch, tmp_path):
    """Throwaway job store and incident ledger: the hold reads the stored job's schedule."""
    _point_db(monkeypatch, tmp_path)
    with cron_jobs.use_cron_store(tmp_path):
        yield tmp_path


def _stored(schedule="every 5m", **overrides):
    job = cron_jobs.create_job(prompt="report", schedule=schedule, deliver="local")
    if overrides:
        rows = cron_jobs.load_jobs()
        next(row for row in rows if row["id"] == job["id"]).update(overrides)
        cron_jobs.save_jobs(rows)
    return job


def _held(job, *, streak=0, cause="gateway_unavailable", error=_DRAINING):
    """Whether *job*'s notice is withheld when the refusing code stamped it with *cause*."""
    from cron.restart_noise import NOT_ADMITTED

    return sched._upsert_incident_for_failure(
        {**job, NOT_ADMITTED: cause, "failure_streak": streak}, error)[0]


def _age_holds(minutes):
    with incidents._transaction() as conn:
        conn.execute("UPDATE cron_restart_holds SET started_at=started_at-?, "
                     "gateway_refused_at=gateway_refused_at-?", (minutes * 60, minutes * 60))


def test_fire_refused_before_admission_is_held(monkeypatch, tmp_path):
    """The firer cannot dial the gateway, so no submit is sent and nothing runs: the refusing
    code stamps the job, the incident is recorded and the notice is held."""
    from cron import scheduler_authority
    from cron.restart_noise import GATEWAY_UNAVAILABLE, NOT_ADMITTED
    from hermes_cli import gateway_client

    inc = _point_db(monkeypatch, tmp_path)

    def unavailable():
        raise gateway_client.GatewayUnavailableError(
            "Gateway draining: update_paused", "draining", "update_paused")

    monkeypatch.setattr(gateway_client, "connect_gateway", unavailable)
    with cron_jobs.use_cron_store(tmp_path / "cron"):
        job = cron_jobs.create_job(prompt="report", schedule="every 5m", deliver="local")
        success, _output, _answer, error = scheduler_authority.run_canonical_job(
            job, execution_id="exec-refused")

        assert success is False and error == _DRAINING
        assert job[NOT_ADMITTED] == GATEWAY_UNAVAILABLE
        assert sched._upsert_incident_for_failure(job, error)[0] is True
        assert [row["state"] for row in inc.list_incidents()] == ["detected"]


def test_same_gateway_error_after_the_agent_started_alerts_at_once(
    monkeypatch, tmp_path, cron_owner
):
    """The error text is not evidence of the stage. A run whose agent was already working when a
    gateway call failed may be half done, so it alerts even though it reads like a refusal."""
    from hermes_cli.gateway_client import GatewayUnavailableError

    _point_db(monkeypatch, tmp_path)
    deliveries = []
    with cron_jobs.use_cron_store(tmp_path):
        _tick_failing(
            _job(), tmp_path, deliveries,
            error=GatewayUnavailableError("Gateway draining: update_paused", "draining", "update_paused"))

    assert len(deliveries) == 1 and "Gateway draining" in deliveries[0]


def test_unknown_stage_alerts_whatever_the_text_says(monkeypatch, tmp_path):
    """No stamp means nobody vouched that the fire was never admitted: deliver."""
    _point_db(monkeypatch, tmp_path)
    for text in (
        _DRAINING,
        "GatewayClientError: Gateway connection failed; no local fallback",
        "Cron admission missing: the owner never admitted this fire",
        "Restart-safe cron worker dispatch failed: exited before ownership acknowledgement",
    ):
        assert sched._upsert_incident_for_failure(_job(id=text[:12]), text)[0] is False, text


def test_grace_window_ends_and_a_green_run_reopens_it(store):
    """A job still refused once no further run fits in the window alerts (the gateway is not coming
    back); after a successful run the next refusal opens a new window."""
    job = _stored()
    assert _held(job) is True
    assert _held(job, streak=1) is True
    _age_holds(26)  # the next run, 5 minutes out, would land past the 30-minute window
    assert _held(job, streak=2) is False
    assert _held(job, streak=0) is True


@pytest.mark.parametrize("schedule, overrides", [
    ("30m", {}),  # one-shot
    ("every 5m", {"repeat": {"times": 3, "completed": 2}}),  # last run of a finite job
    ("every 6h", {}),  # next slot is past the window
    ("every 5m", {"state": "paused", "enabled": False}),
])
def test_refusal_with_no_retry_inside_the_window_alerts_at_once(store, schedule, overrides):
    """Nothing delivers a held notice later, so it is held only when another run will decide."""
    assert _held(_stored(schedule, **overrides)) is False


def test_finite_job_with_runs_left_is_held(store):
    assert _held(_stored(repeat={"times": 3, "completed": 1})) is True


def test_deleted_job_alerts(store):
    assert _held(_job()) is False


@pytest.mark.parametrize("minutes, held", [("30", True), ("0", False)])
def test_grace_is_read_from_config_yaml(store, monkeypatch, minutes, held):
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    assert DEFAULT_CONFIG["cron"]["restart_failure_grace_minutes"] == 30
    monkeypatch.setenv("HERMES_HOME", str(store))
    (store / "config.yaml").write_text(
        f"cron:\n  restart_failure_grace_minutes: {minutes}\n", encoding="utf-8")
    assert _held(_stored()) is held


def test_worker_death_does_not_extend_the_gateway_evidence(store):
    """Refusal at minute 0, that job's worker dies at minute 29: at minute 31 another job's worker
    death has no gateway refusal inside the window and alerts."""
    first, other = _stored("every 1m"), _stored("every 1m")
    assert _held(first) is True
    _age_holds(28)
    assert _held(first, streak=1, cause="worker_exit") is True
    _age_holds(3)
    assert _held(other, cause="worker_exit") is False


def _dial_error(name):
    from hermes_cli import gateway_client as gc

    return {
        "connect": lambda: gc.GatewayConnectError("Gateway connection failed; no local fallback"),
        "starting": lambda: gc.GatewayUnavailableError("Gateway starting: deadline", "starting", "deadline"),
        "url": lambda: gc.GatewayClientError("Invalid explicit gateway WebSocket URL; no local fallback"),
        "protocol": lambda: gc.GatewayClientError("Gateway protocol mismatch; update/restart required"),
        "incompatible": lambda: gc.GatewayUnavailableError(
            "Gateway incompatible: runtime_protocol", "incompatible", "runtime_protocol"),
        "inaccessible": lambda: gc.GatewayUnavailableError(
            "Gateway inaccessible: authorization", "inaccessible", "authorization"),
    }[name]()


@pytest.mark.parametrize("name, stamped", [
    ("connect", True), ("starting", True),
    ("url", False), ("protocol", False), ("incompatible", False), ("inaccessible", False),
])
def test_only_transient_dial_failures_are_stamped(store, monkeypatch, name, stamped):
    from cron import scheduler_authority
    from cron.restart_noise import NOT_ADMITTED
    from hermes_cli import gateway_client

    def dial():
        raise _dial_error(name)

    monkeypatch.setattr(gateway_client, "connect_gateway", dial)
    job = _stored()
    assert scheduler_authority.run_canonical_job(job, execution_id="exec-dial")[0] is False
    assert (NOT_ADMITTED in job) is stamped


@pytest.mark.parametrize("url, handshake, expected", [
    ("not-a-url", None, False),
    ("ws://127.0.0.1:9/api/ws?token=x", ConnectionRefusedError(), True),
])
def test_real_client_errors_are_classified(monkeypatch, url, handshake, expected):
    """The real ``connect_gateway`` raises the types the allowlist reads."""
    import asyncio

    import websockets.asyncio.client as ws_client

    from cron.restart_noise import is_restart_refusal
    from hermes_cli import gateway_client

    monkeypatch.setenv("HERMES_TUI_GATEWAY_URL", url)
    if handshake is not None:
        def refuse(*_a, **_k):
            raise handshake
        monkeypatch.setattr(ws_client, "connect", refuse)

    async def dial():
        async with gateway_client.connect_gateway():
            pass

    with pytest.raises(gateway_client.GatewayClientError) as caught:
        asyncio.run(dial())
    assert is_restart_refusal(caught.value) is expected


def test_connection_lost_after_the_firer_ran_its_script_is_not_stamped(store, monkeypatch):
    """The gates run before the submit: a dial-type error from there on is no proof nothing ran."""
    from contextlib import asynccontextmanager

    from cron import scheduler_authority
    from cron.restart_noise import NOT_ADMITTED
    from hermes_cli import gateway_client

    class Peer:
        async def rpc(self, method, **params):
            marker = scheduler_authority.journal_path(
                params["job_id"], params["request_id"]).with_suffix(".pregate")
            return {"status": "missing", "consumes_prepared": marker.read_text(encoding="utf-8")}

    @asynccontextmanager
    async def connected():
        yield Peer()

    ran = []

    def pregate():
        ran.append(True)
        raise _dial_error("connect")

    monkeypatch.setattr(gateway_client, "connect_gateway", connected)
    job = _stored()
    result = scheduler_authority.run_canonical_job(job, execution_id="exec-gated", pregate=pregate)
    assert ran and result[0] is False and NOT_ADMITTED not in job


def test_worker_death_is_held_only_beside_a_gateway_refusal(monkeypatch, tmp_path, store):
    """A worker that dies before adopting its execution also happens with no restart involved, so
    on its own it alerts; it is held only while some job was refused by the gateway."""
    from cron import executions
    from cron.restart_noise import NOT_ADMITTED, WORKER_EXIT

    monkeypatch.setattr(executions, "EXECUTIONS_FILE", tmp_path / "cron" / "executions.db")
    worker_job = _stored()

    def worker_died(_job):
        raise RuntimeError("cron external worker exited before ownership acknowledgement (exit 1)")

    monkeypatch.setattr(sched, "_launch_external_cron_worker", worker_died)
    monkeypatch.setattr(sched, "mark_job_run", lambda *_a, **_k: True)
    delivered = []
    monkeypatch.setattr(
        sched, "_deliver_result", lambda job, content, **_kw: delivered.append(content) or None)

    def fire():
        job = {**worker_job, "deliver": "telegram:123",
               "execution_id": executions.create_execution(worker_job["id"], source="builtin")["id"]}
        assert sched.run_one_job(job, adapters=None) is True
        return job

    assert fire()[NOT_ADMITTED] == WORKER_EXIT
    assert len(delivered) == 1, "a lone worker death alerts"

    assert _held(_stored()) is True
    sched._resolve_incidents_for_recovered_job(worker_job)  # past the alert-once gate
    fire()
    assert len(delivered) == 1, "held while the gateway is refusing other jobs"


@pytest.mark.parametrize("evidence, held", [
    ({}, True),
    ({"prepared": {"prerun_script": [True, "sent the invoice"]}}, False),
    ({"receipt": {"session_id": "s", "admission_id": "a"}}, False),
], ids=["untouched", "script-ran", "was-admitted"])
def test_fire_the_owner_never_admitted_is_held_on_recovery(monkeypatch, tmp_path, evidence, held):
    """A firer that died between journalling and submitting leaves a receipt the next owner has
    no admission for. Recovery books the failed run and stamps it, so its notice is held too,
    unless the journal shows a script already ran or the owner once admitted it."""
    import json
    from contextlib import asynccontextmanager

    from cron import executions, restart_noise, scheduler_authority
    from hermes_cli import gateway_client

    _point_db(monkeypatch, tmp_path)

    class Peer:
        async def rpc(self, method, **params):
            assert method == "cron.recover"
            return {"status": "missing", "result": None}

    @asynccontextmanager
    async def connected():
        yield Peer()

    monkeypatch.setattr(gateway_client, "connect_gateway", connected)
    seen = []
    withhold = restart_noise.withhold_notice
    monkeypatch.setattr(
        restart_noise, "withhold_notice", lambda job: seen.append(withhold(job)) or seen[-1])

    with cron_jobs.use_cron_store(tmp_path / "cron"):
        job = cron_jobs.create_job(prompt="report", schedule="every 5m", deliver="local")
        execution = executions.create_execution(job["id"], source="test")
        with executions._transaction() as conn:
            conn.execute("UPDATE executions SET process_id=?,pid=? WHERE id=?",
                         ("old-owner", 999999, execution["id"]))
        journal = scheduler_authority.journal_path(job["id"], execution["id"])
        journal.parent.mkdir(parents=True, exist_ok=True)
        journal.write_text(json.dumps({
            "params": {"job_id": job["id"], "request_id": execution["id"], "extra_prompt": None},
            "receipt": None, **evidence}))

        scheduler_authority.reconcile_pending()

        assert seen == [held]
        assert executions.get_execution(execution["id"])["status"] == "failed"
        assert "admission missing" in cron_jobs.get_job(job["id"])["last_error"]
