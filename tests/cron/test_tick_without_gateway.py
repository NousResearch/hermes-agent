"""A gateway update holds agent jobs. A headless tick with no live gateway never spawns one.

The external-scheduler mode (system crontab calling ``hermes cron tick``) used to reach
``run_canonical_job`` -> ``connect_gateway`` -> ``ensure_gateway_runtime``, which spawns an
unmanaged daemon when nothing owns the profile. Headless surfaces refuse rather than spawn:
the agent job is skipped (not failed), keeps its due instant, and one warning names the fix.
"""
from contextlib import asynccontextmanager
from datetime import timedelta
import os
import time

import pytest

import cron.jobs as J
import cron.scheduler as S
from cron import executions, scheduler_authority
from hermes_cli import gateway_client, update_lock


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


def _due_script(home):
    counter = home / "fires.txt"
    (home / "scripts" / "fire.py").write_text(
        f"with open({str(counter)!r}, 'a') as f:\n    f.write('fired\\n')\nprint('fired')\n", encoding="utf-8")
    job = J.create_job(prompt=None, schedule="every 1h", script="fire.py", no_agent=True, deliver="local")
    _make_due(job["id"])
    return counter


def test_update_fence_holds_agent_slot_but_not_script_until_next_tick(cron_home, monkeypatch):
    """A live updater can own the install before the gateway starts draining (#164655)."""
    agent = J.create_job(prompt="daily report", schedule="every 24h", deliver="local")
    _make_due(agent["id"])
    counter = _due_script(cron_home)
    slot = J.get_job(agent["id"])["next_run_at"]
    marker = cron_home / update_lock.MARKER_NAME
    marker.write_text(f"{os.getpid()}\n{int(time.time())}\nct:{update_lock.process_create_time():.3f}\n",
                      encoding="utf-8")
    ran = []

    def run(job, **kwargs):
        ran.append(job["id"])
        return True, "report", "done", None

    monkeypatch.setattr(scheduler_authority, "run_canonical_job", run)
    assert S.tick(verbose=False) == 1
    assert counter.read_text(encoding="utf-8").splitlines() == ["fired"]
    assert executions.latest_execution(agent["id"]) is None
    held = J.get_job(agent["id"])
    assert held["next_run_at"] == slot and not held.get("pending_slot")
    marker.unlink()
    assert S.tick(verbose=False) == 1
    assert S.tick(verbose=False) == 0
    assert ran == [agent["id"]]


@pytest.mark.parametrize("refusal", ["update_paused", "runtime_draining", "already_admitted"])
def test_drain_between_scan_and_admission_restores_only_the_refused_slot(cron_home, monkeypatch, refusal):
    """The worker can still meet a drain after the due scan. Only a proven non-admission is safe."""
    job_id = J.create_job(prompt="daily report", schedule="every 24h", deliver="local")["id"]
    _make_due(job_id)
    before = J.get_job(job_id)
    draining = True
    admitted = []
    receipt = {"session_id": "session", "admission_id": "admission"}

    class Owner:
        async def rpc(self, method, **params):
            if method == "cron.submit":
                if not draining or refusal == "already_admitted":
                    admitted.append(params["request_id"])
                if draining:
                    raise gateway_client.GatewayRPCError("runtime_draining")
                return receipt
            if method == "cron.recover":
                return {"status": "started", **receipt} if admitted else {"status": "missing"}
            assert method == "cron.status"
            return {"status": "terminal", "result": [True, "report", "done", None]}

    @asynccontextmanager
    async def connect():
        if draining and refusal == "update_paused":
            raise gateway_client.GatewayUnavailableError("updating", "draining", "update_paused")
        yield Owner()

    monkeypatch.setattr(gateway_client, "connect_gateway", connect)
    S.tick(verbose=False)
    draining = False
    if refusal != "already_admitted":
        held = J.get_job(job_id)
        assert held["next_run_at"] == before["next_run_at"]
        assert held["last_run_at"] is None and not held.get("failure_streak")
        assert held["repeat"] == before["repeat"] and not held.get("fire_claim")
        missed = executions.latest_execution(job_id)
        assert missed["status"] == "missed"
        assert S.tick(verbose=False) == 1
        assert executions.latest_execution(job_id)["scheduled_instant"] == missed["scheduled_instant"]
    assert S.tick(verbose=False) == 0
    assert len(admitted) == 1
    assert J.get_job(job_id)["last_status"] == "ok"
    assert executions.latest_execution(job_id)["status"] == "completed"


def test_tick_without_gateway_skips_agent_jobs_without_spawning_or_drift(cron_home, monkeypatch, caplog):
    from hermes_cli import gateway_runtime, gateway_runtime_start

    spawned = []
    monkeypatch.setattr(gateway_runtime_start, "spawn_unmanaged_gateway",
                        lambda *a, **k: spawned.append(a))
    monkeypatch.setattr(gateway_runtime, "ensure_gateway_runtime",
                        lambda *a, **k: pytest.fail("a headless tick must never ensure-or-spawn"))

    agent = J.create_job(prompt="summarise inbox", schedule="every 1h", name="agent", deliver="local")
    other = J.create_job(prompt="digest", schedule="every 1h", name="agent-2", deliver="local")
    _make_due(agent["id"])
    _make_due(other["id"])
    due_before = {j["id"]: j["next_run_at"] for j in J.load_jobs()}

    with caplog.at_level("WARNING", logger="cron.scheduler_authority"):
        ran = S.tick(verbose=False, headless=True)

    assert ran == 0 and spawned == []
    stored = {j["id"]: j for j in J.load_jobs()}
    for job_id in (agent["id"], other["id"]):
        # Skipped, not failed: no run recorded, the due instant is untouched (no drift), no
        # orphaned dispatch stamp for the next tick to "restore", and the reason is visible.
        assert stored[job_id]["last_run_at"] is None
        assert stored[job_id]["next_run_at"] == due_before[job_id]
        assert "pending_slot" not in stored[job_id]
        assert "hermes gateway start" in stored[job_id]["last_fire_error"]["detail"]
    refusals = [r for r in caplog.records if "not running" in r.getMessage()]
    assert len(refusals) == 1, "one log line per tick, not one per job"
    assert agent["id"] in refusals[0].getMessage() and "hermes gateway start" in refusals[0].getMessage()


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("stand_in", ["starting_lock", "silent_socket"])
def test_tick_holds_agent_jobs_while_gateway_is_starting_or_silent(cron_home, monkeypatch, caplog, stand_in):
    """A gateway mid-restart (lock held, no socket) or one whose control socket accepts but never
    answers is 'not ready', not 'failed': the tick must hold the slot exactly like ``absent`` —
    no run row, next_run_at kept — and decide well inside the crontab minute."""
    import fcntl
    import socket
    import threading

    from hermes_cli import gateway_runtime_start

    os.chmod(cron_home, 0o700)
    spawned = []
    monkeypatch.setattr(gateway_runtime_start, "spawn_unmanaged_gateway", lambda *a, **k: spawned.append(a))
    keep = []
    if stand_in == "starting_lock":
        lock = open(cron_home / "gateway.lock", "w")
        os.chmod(cron_home / "gateway.lock", 0o600)
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        keep.append(lock)
    else:
        from gateway.control_socket import resolve_server_socket_path
        bind_path, pointer = resolve_server_socket_path(cron_home)  # same sun_path fallback as the daemon
        bind_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(bind_path))
        os.chmod(bind_path, 0o600)
        if pointer is not None:
            pointer.write_text(str(bind_path), encoding="utf-8")
            os.chmod(pointer, 0o600)
        server.listen(4)
        keep.append(server)

        def hold():  # accept and hold every peer open: an owner that never answers identify
            while True:
                try:
                    keep.append(server.accept()[0])
                except OSError:
                    return
        threading.Thread(target=hold, daemon=True).start()

    agent = J.create_job(prompt="summarise inbox", schedule="every 1h", name="agent", deliver="local")
    _make_due(agent["id"])
    due_before = J.load_jobs()[0]["next_run_at"]
    started = time.monotonic()
    with caplog.at_level("WARNING", logger="cron.scheduler_gateway_gate"):
        ran = S.tick(verbose=False, headless=True)
    elapsed = time.monotonic() - started
    for handle in keep:
        handle.close()

    assert ran == 0 and spawned == []
    assert elapsed < 20, f"headless probe must decide inside the crontab minute, took {elapsed:.1f}s"
    stored = J.load_jobs()[0]
    assert stored["last_run_at"] is None and stored["last_status"] is None
    assert stored["next_run_at"] == due_before, "the slot is held, not consumed"
    assert "pending_slot" not in stored
    assert "hermes gateway status" in stored["last_fire_error"]["detail"]
    assert len([r for r in caplog.records if "skipped" in r.getMessage()]) == 1


def test_headless_receipt_recovery_never_connects_or_spawns(cron_home, monkeypatch):
    import json

    job = J.create_job(prompt="summarise inbox", schedule="every 1h", name="agent", deliver="local")
    request_id = "prepared-fire"
    journal = scheduler_authority.journal_path(job["id"], request_id)
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text(json.dumps({
        "params": {"job_id": job["id"], "request_id": request_id, "extra_prompt": None},
        "receipt": None,
    }), encoding="utf-8")

    monkeypatch.setattr("gateway.session_cron.owner_for_home", lambda home: None)
    monkeypatch.setattr(
        gateway_client, "connect_gateway",
        lambda *a, **k: pytest.fail("headless recovery must not connect/ensure a gateway"))

    scheduler_authority.reconcile_pending(allow_connect=False)

    assert journal.exists(), "deferred evidence stays durable for the next live owner"


def test_no_agent_jobs_still_fire_without_a_gateway(cron_home, monkeypatch):
    counter = _due_script(cron_home)
    monkeypatch.setattr(
        scheduler_authority, "reconcile_pending",
        lambda *, allow_connect=True: None)
    assert S.tick(verbose=False, headless=True) == 1
    assert counter.read_text(encoding="utf-8").count("fired") == 1
