"""``hermes cron tick`` with no live gateway refuses agent jobs instead of spawning one.

The external-scheduler mode (system crontab calling ``hermes cron tick``) used to reach
``run_canonical_job`` -> ``connect_gateway`` -> ``ensure_gateway_runtime``, which spawns an
unmanaged daemon when nothing owns the profile. Headless surfaces refuse rather than spawn:
the agent job is skipped (not failed), keeps its due instant, and one warning names the fix.
"""
from datetime import timedelta
import os

import pytest

import cron.jobs as J
import cron.scheduler as S
from cron import scheduler_authority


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
    import time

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


@pytest.mark.parametrize("schedule", ["every 1h", "30m"], ids=["recurring", "one_shot"])
def test_fire_refused_during_an_update_pause_is_held_not_failed(cron_home, schedule):
    """The in-process ticker dispatches an agent fire while ``hermes update`` holds the install, so
    the connect is refused before anything is submitted. The slot waits for a later tick: no failed
    run, no output, and a one-shot survives a pause longer than its grace window."""
    import time

    from cron.executions import list_executions
    from hermes_cli import update_lock

    marker = cron_home / update_lock.MARKER_NAME
    marker.write_text(f"{os.getpid()}\n{int(time.time())}\nct:{update_lock.process_create_time():.3f}\n",
                      encoding="utf-8")
    job = J.create_job(prompt="summarise inbox", schedule=schedule, name="agent", deliver="local")
    _make_due(job["id"])
    before = J.get_job(job["id"])

    for _still_paused_a_minute_later in range(2):
        S.tick(verbose=False)
        stored = J.get_job(job["id"])
        assert stored["last_status"] is None, stored["last_error"]
        assert stored["last_run_at"] is None and not stored.get("failure_streak")
        assert stored["next_run_at"] == before["next_run_at"]
        assert stored["repeat"] == before["repeat"]
        assert stored["fire_claim"] is None
        assert "update_paused" in stored["last_fire_error"]["detail"]

    assert {row["status"] for row in list_executions(job_id=job["id"])} == {"cancelled"}
    assert not list((cron_home / "cron" / "output").rglob("*.md"))

    marker.unlink()
    stored = J.load_jobs()
    stored[0]["next_run_at"] = (J._hermes_now() - timedelta(minutes=10)).replace(microsecond=0).isoformat()
    J.save_jobs(stored)
    assert [due["id"] for due in J.get_due_jobs()] == [job["id"]]


def _draining_peer(monkeypatch, admitted, *, draining):
    """A gateway that accepts the connection and refuses ``cron.submit`` while ``draining`` is non-empty."""
    from contextlib import asynccontextmanager

    from hermes_cli import gateway_client

    class Peer:
        async def rpc(self, method, **params):
            if method == "cron.submit":
                if draining:
                    raise gateway_client.GatewayRPCError("runtime_draining")
                admitted.append(params["request_id"])
                return {"session_id": "s", "admission_id": params["request_id"]}
            if method == "cron.recover":
                assert params["request_id"] not in admitted
                marker = scheduler_authority.journal_path(
                    params["job_id"], params["request_id"]).with_suffix(".pregate")
                nonce = {"consumes_prepared": marker.read_text(encoding="utf-8")} if marker.exists() else {}
                return {"status": "missing", "result": None, **nonce}
            assert method == "cron.status"
            return {"status": "terminal", "result": [True, "doc", "answer", None]}

    @asynccontextmanager
    async def connected():
        yield Peer()

    monkeypatch.setattr(gateway_client, "connect_gateway", connected)


@pytest.mark.parametrize("schedule", ["every 1h", "30m"], ids=["recurring", "one_shot"])
def test_submit_refused_by_a_drain_is_held_and_fires_once(cron_home, monkeypatch, schedule):
    """The drain can begin between the connect and ``cron.submit``. The owner's refusal plus a
    ``missing`` admission prove nothing was accepted, so the slot waits and is admitted once."""
    from cron.executions import list_executions

    admitted, draining = [], [True]
    _draining_peer(monkeypatch, admitted, draining=draining)
    job = J.create_job(prompt="summarise inbox", schedule=schedule, name="agent", deliver="local")
    _make_due(job["id"])
    before = J.get_job(job["id"])

    for _still_draining_a_minute_later in range(2):
        S.tick(verbose=False)
        stored = J.get_job(job["id"])
        assert stored["last_status"] is None, stored["last_error"]
        assert stored["last_run_at"] is None and not stored.get("failure_streak")
        assert stored["next_run_at"] == before["next_run_at"]
        assert stored["repeat"] == before["repeat"]
        assert stored["fire_claim"] is None
        assert "runtime_draining" in stored["last_fire_error"]["detail"]
        assert not list((cron_home / "cron" / "admissions").glob("*.json"))
    assert {row["status"] for row in list_executions(job_id=job["id"])} == {"cancelled"}
    assert admitted == []

    draining.clear()
    S.tick(verbose=False)
    S.tick(verbose=False)
    assert len(admitted) == 1
    assert sorted(row["status"] for row in list_executions(job_id=job["id"])) == [
        "cancelled", "cancelled", "completed"]


def test_submit_refused_after_the_job_script_ran_is_not_fired_again(cron_home, monkeypatch):
    """The pre-run script runs before the submit and may consume its trigger, so a later fire would
    run it twice: that refusal stays a failed run."""
    _draining_peer(monkeypatch, [], draining=[True])
    runs = cron_home / "runs.txt"
    script = cron_home / "scripts" / "collect.sh"
    script.write_text(f"#!/bin/sh\necho ran >> {runs}\necho data\n", encoding="utf-8")
    job = J.create_job(prompt="summarise", schedule="every 1h", name="agent", script="collect.sh", deliver="local")
    _make_due(job["id"])

    S.tick(verbose=False)
    S.tick(verbose=False)

    assert runs.read_text(encoding="utf-8").count("ran") == 1
    stored = J.get_job(job["id"])
    assert stored["last_status"] == "error" and "runtime_draining" in stored["last_error"]


def test_refused_fire_that_cannot_give_its_slot_back_is_booked_failed(cron_home, monkeypatch):
    """Without the fire fence the slot is not restored, so the attempt must not read as held."""
    from contextlib import nullcontext

    from cron.executions import list_executions
    from hermes_cli import gateway_client

    def refused():
        raise gateway_client.GatewayUnavailableError("Gateway draining: update_paused", "draining", "update_paused")

    monkeypatch.setattr(gateway_client, "connect_gateway", refused)
    job = J.create_job(prompt="summarise inbox", schedule="every 1h", name="agent", deliver="local")
    _make_due(job["id"])
    real_settle = scheduler_authority.settle_without_result

    def settle_without_the_fence(*args):
        with monkeypatch.context() as patch:
            patch.setattr(J, "_fire_job_lock", lambda _job_id: nullcontext(False))
            return real_settle(*args)

    monkeypatch.setattr(scheduler_authority, "settle_without_result", settle_without_the_fence)
    S.tick(verbose=False)

    assert [row["status"] for row in list_executions(job_id=job["id"])] == ["failed"]
    stored = J.get_job(job["id"])
    assert stored["last_status"] == "error" and stored["fire_claim"] is None


def test_headless_receipt_recovery_never_connects_or_spawns(cron_home, monkeypatch):
    import json
    from hermes_cli import gateway_client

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
    counter = cron_home / "fires.txt"
    script = cron_home / "scripts" / "fire.sh"
    script.write_text(f"#!/bin/sh\necho fired >> {counter}\necho fired\n", encoding="utf-8")
    script.chmod(0o755)
    monkeypatch.setattr(
        scheduler_authority, "reconcile_pending",
        lambda *, allow_connect=True: None)
    job = J.create_job(prompt=None, schedule="every 1h", name="script", script="fire.sh",
                       no_agent=True, deliver="local")
    _make_due(job["id"])

    assert S.tick(verbose=False, headless=True) == 1
    assert counter.read_text(encoding="utf-8").count("fired") == 1
