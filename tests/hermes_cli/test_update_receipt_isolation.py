"""Behavior contracts for PMF-01 (plan C1.8): update receipts vs PM sync receipts.

PM operations (lazy installs, plugin enables, plugin checks, ``pm update``) write
``latest.json`` only; ``hermes update`` writes ``latest-update.json`` (and updates
``latest.json``) through ``pm/receipt.py`` under the shared ``.pm-write.lock``.
"""

from __future__ import annotations

import contextvars
import json
from pathlib import Path
import subprocess
import sys
import threading

import pytest

from hermes_cli import process_identity, update_cmd_fleet, update_receipt as ur
from hermes_cli import web_server_gateway
from pm import receipt as pm_receipt
from tests.waiting import wait_until

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("hermes_constants._default_hermes_root_memo", None)
    monkeypatch.setattr(
        ur,
        "_code_identity",
        lambda refresh=False: {
            "sha": "b" * 40 if refresh else "a" * 40,
            "short_sha": "bbbbbbbb" if refresh else "aaaaaaaa",
            "version": "0.24.0" if refresh else "0.23.9",
            "source": "git",
        },
    )
    pm_tokens = (
        pm_receipt._current.set(None),
        pm_receipt._completed_by_update.set(None),
        pm_receipt._last_completed.set(None),
    )
    with ur.update_receipt_scope():
        yield home
    pm_receipt._last_completed.reset(pm_tokens[2])
    pm_receipt._completed_by_update.reset(pm_tokens[1])
    pm_receipt._current.reset(pm_tokens[0])


def _run_pm_sync(kind: str = "sync", *, extras: list[str] | None = None, outcome: str = "ok") -> Path:
    token = pm_receipt.begin(kind)
    if extras is not None:
        pm_receipt.record_feature_list(extras)
    pm_receipt.record_venv_rebuild(False, "already in sync")
    path = pm_receipt.finalize(outcome, 0 if outcome == "ok" else 1, token=token)
    assert path is not None and path.is_file()
    return path


def _receipts_dir(home: Path) -> Path:
    return home / "logs" / "update_receipts"


def _spawn_lock_holder(lock_path: Path) -> subprocess.Popen:
    code = (
        "import sys; from pathlib import Path; "
        "sys.path.insert(0, sys.argv[1]); "
        "from pm.filesystem import lock_fd, unlock_fd; "
        "p = Path(sys.argv[2]); p.parent.mkdir(parents=True, exist_ok=True); "
        "fh = p.open('a+b'); lock_fd(fh.fileno(), wait=True); "
        "print('LOCKED', flush=True); sys.stdin.read(); "
        "unlock_fd(fh.fileno()); fh.close()"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code, str(REPO_ROOT), str(lock_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    ready = proc.stdout.readline().strip() if proc.stdout else ""
    if ready != "LOCKED":
        err = proc.stderr.read() if proc.stderr else ""
        proc.kill()
        proc.wait(timeout=5)
        raise AssertionError(f"lock holder did not acquire lock: {ready!r} {err}")
    return proc


def _thread_waiting_on_lock_fd(thread: threading.Thread) -> bool:
    if not thread.is_alive() or thread.ident is None:
        return True
    frame = sys._current_frames().get(thread.ident)
    while frame is not None:
        if frame.f_code.co_name == "lock_fd":
            return True
        frame = frame.f_back
    return False


def test_pm_operations_after_update_leave_latest_update_receipt_unchanged(isolated_home):
    ur.begin_update_receipt()
    update_id = ur.current_correlation_id()
    ur.record_step("git_pull", True, "fast-forwarded")
    ur.finalize_update_receipt(
        "success",
        fleet=[{"profile": "default", "pid": 42, "code_sha": "b" * 40, "state": "current"}],
    )

    directory = _receipts_dir(isolated_home)
    update_pointer = directory / "latest-update.json"
    assert update_pointer.is_file()
    snapshot_bytes = update_pointer.read_bytes()
    snapshot = json.loads(snapshot_bytes)
    assert snapshot["kind"] == "update"
    assert snapshot["update_id"] == update_id
    assert json.loads((directory / "latest.json").read_text(encoding="utf-8")) == snapshot

    _run_pm_sync("sync", extras=["tts"])
    assert update_pointer.read_bytes() == snapshot_bytes
    assert (ur.read_latest_receipt() or {}).get("update_id") == update_id
    assert (pm_receipt.latest() or {}).get("kind") == "sync"

    _run_pm_sync("plugin-check", outcome="updates-available")
    assert update_pointer.read_bytes() == snapshot_bytes
    assert (ur.read_latest_receipt() or {}).get("update_id") == update_id
    assert (pm_receipt.latest() or {}).get("kind") == "plugin-check"

    _run_pm_sync("update", outcome="failed")
    assert update_pointer.read_bytes() == snapshot_bytes
    assert (ur.read_latest_receipt() or {}).get("update_id") == update_id
    assert (ur.read_latest_receipt() or {}).get("outcome") == "success"
    assert (pm_receipt.latest() or {}).get("kind") == "update"
    assert (pm_receipt.latest() or {}).get("outcome") == "failed"


def test_dashboard_still_shows_real_last_update_after_pm_sync(isolated_home, monkeypatch):
    try:
        from starlette.testclient import TestClient
    except ImportError:
        pytest.skip("fastapi/starlette not installed")
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN

    _run_pm_sync("sync", extras=["tts"])
    assert client.get("/api/hermes/update/receipt").status_code == 404

    action_id = "e" * 32
    monkeypatch.setenv("HERMES_ACTION_ID", action_id)
    ur.begin_update_receipt()
    update_id = ur.current_correlation_id()
    ur.finalize_update_receipt(
        "success",
        fleet=[{"profile": "default", "pid": 7, "code_sha": "b" * 40, "state": "current"}],
    )

    _run_pm_sync("sync", extras=["tts"])
    _run_pm_sync("plugin-check", outcome="updates-available")

    resp = client.get("/api/hermes/update/receipt")
    assert resp.status_code == 200
    body = resp.json()
    assert body["receipt"]["update_id"] == update_id
    assert body["receipt"]["kind"] == "update"
    assert body["receipt"]["outcome"] == "success"
    assert body["summary"]["pre_sha"] == "a" * 40
    assert body["summary"]["post_sha"] == "b" * 40
    assert body["summary"]["fleet_states"] == ["current"]

    action_dir = isolated_home / "actions"
    action_dir.mkdir(exist_ok=True)
    (action_dir / "hermes-update.log").write_text(
        f"=== hermes-update started 2026-12-06 10:00:00 {action_id} ===\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(web_server_gateway, "_ACTION_LOG_DIR", action_dir)
    monkeypatch.setattr(web_server_gateway, "_ACTION_PROCS", {})
    monkeypatch.setattr(web_server_gateway, "_ACTION_RESULTS", {})
    monkeypatch.setattr(web_server_gateway, "_ACTION_COMMANDS", {})
    monkeypatch.setattr(web_server_gateway, "_ACTION_IDS", {})

    status_resp = client.get("/api/actions/hermes-update/status")
    assert status_resp.status_code == 200
    status_body = status_resp.json()
    assert status_body["exit_code"] == 0
    assert status_body["receipt"]["outcome"] == "success"
    assert status_body["receipt"]["post_sha"] == "b" * 40


def test_fleet_and_manual_serve_obligations_survive_intervening_pm_sync(isolated_home, monkeypatch):
    manual_serve = {
        "kind": "serve",
        "profile": "work",
        "pid": 9001,
        "supervisor": "manual-serve",
        "restart_via": "respawn-argv",
        "detail": {},
    }
    monkeypatch.setattr(process_identity, "_pid_alive_matches", lambda *a: True)

    ur.begin_update_receipt()
    ur.record_fact("plan", {"runtimes": [manual_serve]})
    ur.finalize_update_receipt(
        "partial",
        fleet=[{"profile": "default", "pid": 100, "code_sha": "a" * 40, "state": "stale"}],
    )

    _run_pm_sync("sync", extras=["voice"])

    latest = ur.read_latest_receipt()
    assert latest is not None
    assert update_cmd_fleet._receipt_reports_stale_runtime(latest, expected_sha="b" * 40)

    ur.begin_update_receipt()
    running = ur._current.get()
    assert running is not None
    assert running.data.get("carried_manual_serves") == [manual_serve]
    ur.finalize_update_receipt("success", fleet=[])
    assert (ur.read_latest_receipt() or {}).get("pending_manual_serves") == [manual_serve]


def test_followup_amend_and_fleet_settle_preserve_newer_pm_latest_json(isolated_home):
    ur.begin_update_receipt()
    update_id = ur.current_correlation_id()
    assert update_id is not None
    ur.record_gateway_restart(incomplete=True, phase_error="unit failed")
    ur.finalize_update_receipt(
        "success",
        fleet=[{"profile": "default", "pid": 10, "code_sha": "a" * 40, "state": "stale"}],
    )

    _run_pm_sync("sync", extras=["tts"])
    directory = _receipts_dir(isolated_home)
    pm_latest_bytes = (directory / "latest.json").read_bytes()

    ur.amend_terminal_followup(update_id, "windows_resume", "service refused")
    assert (directory / "latest.json").read_bytes() == pm_latest_bytes
    assert [f["step"] for f in (ur.read_latest_receipt() or {}).get("followups") or []] == ["windows_resume"]

    settled = ur.settle_latest_receipt_fleet(
        [{"profile": "default", "pid": 11, "code_sha": "b" * 40, "state": "current"}],
        discharges=lambda r: all(row["state"] == "current" for row in r["fleet"]),
    )
    assert settled is True
    assert (directory / "latest.json").read_bytes() == pm_latest_bytes
    after = ur.read_latest_receipt()
    assert after is not None
    assert after["update_id"] == update_id
    assert after["fleet"][0]["state"] == "current"
    assert after["gateway_restart"]["incomplete"] is False
    assert after["gateway_restart"]["settled_from_live_fleet_at"]


def test_settle_refuses_pm_only_store_without_mutating_latest_json(isolated_home):
    _run_pm_sync("sync", extras=["tts"])
    directory = _receipts_dir(isolated_home)
    before = (directory / "latest.json").read_bytes()

    settled = ur.settle_latest_receipt_fleet(
        [{"profile": "default", "pid": 11, "code_sha": "b" * 40, "state": "current"}],
        discharges=lambda _r: True,
    )
    assert settled is False
    assert (directory / "latest.json").read_bytes() == before
    assert not (directory / "latest-update.json").exists()


def test_update_finalize_and_settle_serialize_on_shared_pm_write_lock(isolated_home):
    directory = _receipts_dir(isolated_home)
    lock_path = directory / ".pm-write.lock"

    ur.begin_update_receipt()
    update_id = ur.current_correlation_id()
    ur.record_gateway_restart(incomplete=True, phase_error="retry")
    ur.finalize_update_receipt("success", fleet=[{"profile": "default", "pid": 1, "state": "stale"}])

    holder = _spawn_lock_holder(lock_path)
    try:
        done: list[bool] = []
        worker = threading.Thread(
            target=lambda: done.append(
                ur.settle_latest_receipt_fleet(
                    [{"profile": "default", "pid": 2, "state": "current"}],
                    discharges=lambda _r: True,
                )
            )
        )
        worker.start()
        wait_until(
            lambda: _thread_waiting_on_lock_fd(worker),
            timeout=5.0,
            what="settle_latest_receipt_fleet to block on .pm-write.lock",
        )
        assert worker.is_alive(), "settle_latest_receipt_fleet bypassed .pm-write.lock"
        assert done == []
    finally:
        if holder.stdin:
            holder.stdin.close()
        holder.wait(timeout=5)
    worker.join(timeout=5)
    assert done == [True]
    assert (ur.read_latest_receipt() or {}).get("update_id") == update_id
    assert (ur.read_latest_receipt() or {})["fleet"][0]["state"] == "current"

    ur.begin_update_receipt()
    second_id = ur.current_correlation_id()
    finish_ctx = contextvars.copy_context()
    holder = _spawn_lock_holder(lock_path)
    try:
        written: list[Path | None] = []
        finisher = threading.Thread(
            target=lambda: finish_ctx.run(lambda: written.append(ur.finalize_update_receipt("success")))
        )
        finisher.start()
        wait_until(
            lambda: _thread_waiting_on_lock_fd(finisher),
            timeout=5.0,
            what="finalize_update_receipt to block on .pm-write.lock",
        )
        assert finisher.is_alive(), "finalize_update_receipt bypassed .pm-write.lock"
        assert written == []
    finally:
        if holder.stdin:
            holder.stdin.close()
        holder.wait(timeout=5)
    finisher.join(timeout=5)
    assert len(written) == 1 and written[0] is not None
    assert (ur.read_latest_receipt() or {}).get("update_id") == second_id


def test_reconcile_interrupted_updates_latest_update_without_clobbering_newer_pm_latest(isolated_home):
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait(timeout=10)
    ur.begin_update_receipt()
    killed_id = ur.current_correlation_id()
    directory = _receipts_dir(isolated_home)
    for path in directory.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        data.update(pid=dead.pid, writer_pid=dead.pid, pid_create_time=None, writer_create_time=None)
        path.write_text(json.dumps(data), encoding="utf-8")
    ur._current.set(None)

    _run_pm_sync("sync", extras=["tts"])
    pm_latest_bytes = (directory / "latest.json").read_bytes()

    interrupted = ur.reconcile_interrupted_runs()
    assert [r["update_id"] for r in interrupted] == [killed_id]
    assert (directory / "latest.json").read_bytes() == pm_latest_bytes
    after = ur.read_latest_receipt()
    assert after is not None
    assert after["update_id"] == killed_id
    assert after["outcome"] == "interrupted"


def _close_like_pre_pmf01_parent(directory: Path, update_id: str) -> None:
    """What a pre-PMF-01 parent's ``finalize_interrupted_update_receipt`` leaves on disk: the run's
    archive and ``latest.json`` turn terminal; its writer has never heard of ``latest-update.json``."""
    (archive,) = directory.glob(f"update_*_{update_id}.json")
    record = json.loads(archive.read_text(encoding="utf-8"))
    record.update(
        outcome="interrupted",
        exit_code=130,
        finished_at="2026-12-06T13:00:00+00:00",
        stop_reason="KeyboardInterrupt: interrupted after the code was updated",
    )
    payload = json.dumps(record, indent=2) + "\n"
    archive.write_text(payload, encoding="utf-8")
    (directory / "latest.json").write_text(payload, encoding="utf-8")


def test_run_closed_by_pre_pmf01_parent_is_not_reported_running(isolated_home):
    """Updating FROM a pre-PMF-01 release: the new completion child persists the open run (both
    pointers say running), then the old parent is interrupted and closes the run through its
    already-loaded writer, leaving ``latest-update.json`` on the open copy."""
    ur.begin_update_receipt()
    update_id = ur.current_correlation_id()
    assert update_id is not None
    ur.persist_running_receipt()  # the completion child re-asserting the run it resumed
    assert (ur.read_latest_receipt() or {}).get("outcome") == "running"

    directory = _receipts_dir(isolated_home)
    _close_like_pre_pmf01_parent(directory, update_id)
    ur._current.set(None)
    assert json.loads((directory / "latest-update.json").read_text(encoding="utf-8"))["outcome"] == "running"

    closed = ur.read_latest_receipt() or {}
    assert (closed.get("update_id"), closed.get("outcome")) == (update_id, "interrupted")

    _run_pm_sync("sync", extras=["tts"])  # latest.json moves on; the run's own archive still closes it
    closed = ur.read_latest_receipt() or {}
    assert (closed.get("update_id"), closed.get("outcome")) == (update_id, "interrupted")


def test_a_latest_update_write_that_fails_still_publishes_latest_json(isolated_home):
    """Each pointer is replaced on its own: when ``latest-update.json`` cannot be replaced (on
    Windows, a reader holding it open), ``latest.json`` still names the run."""
    directory = _receipts_dir(isolated_home)
    (directory / "latest-update.json").mkdir(parents=True)  # os.replace onto a directory fails

    ur.begin_update_receipt()
    update_id = ur.current_correlation_id()
    latest = json.loads((directory / "latest.json").read_text(encoding="utf-8"))
    assert (latest["update_id"], latest["outcome"]) == (update_id, "running")

    ur.finalize_update_receipt("success", fleet=[])
    latest = json.loads((directory / "latest.json").read_text(encoding="utf-8"))
    assert (latest["update_id"], latest["outcome"]) == (update_id, "success")


def test_reconcile_refreshes_latest_json_when_latest_update_write_fails(isolated_home):
    """The post-facto writers replace each pointer on their own too: a killed run is still
    reported and closed in ``latest.json`` when ``latest-update.json`` cannot be replaced."""
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait(timeout=10)
    directory = _receipts_dir(isolated_home)
    (directory / "latest-update.json").mkdir(parents=True)  # os.replace onto a directory fails
    ur.begin_update_receipt()
    killed_id = ur.current_correlation_id()
    for path in (p for p in directory.glob("*.json") if p.is_file()):
        data = json.loads(path.read_text(encoding="utf-8"))
        data.update(pid=dead.pid, writer_pid=dead.pid, pid_create_time=None, writer_create_time=None)
        path.write_text(json.dumps(data), encoding="utf-8")
    ur._current.set(None)

    interrupted = ur.reconcile_interrupted_runs()
    assert [r["update_id"] for r in interrupted] == [killed_id]
    latest = json.loads((directory / "latest.json").read_text(encoding="utf-8"))
    assert (latest["update_id"], latest["outcome"]) == (killed_id, "interrupted")


def test_legacy_store_recovery_when_pm_clobbered_latest_before_upgrade(isolated_home):
    directory = _receipts_dir(isolated_home)
    directory.mkdir(parents=True)
    archive = {
        "schema": 1,
        "update_id": "legacy-upd-1",
        "outcome": "success",
        "started_at": "2026-11-17T06:30:00+00:00",
        "finished_at": "2026-11-17T06:30:31+00:00",
        "pre_update": {"sha": "a" * 40},
        "post_update": {"sha": "b" * 40},
        "fleet": [{"profile": "default", "state": "stale", "code_sha": "a" * 40}],
    }
    (directory / "update_20261117_063000_1_legacy-upd-1.json").write_text(
        json.dumps(archive), encoding="utf-8"
    )
    (directory / "latest.json").write_text(
        json.dumps({"schema": 1, "kind": "sync", "outcome": "ok", "update_id": None}),
        encoding="utf-8",
    )

    recovered = ur.read_latest_receipt()
    assert recovered is not None
    assert recovered["update_id"] == "legacy-upd-1"
    assert recovered["outcome"] == "success"
