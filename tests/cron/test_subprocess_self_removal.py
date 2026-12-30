"""A cron subprocess must not destroy the claim needed for its final delivery."""

import contextlib
import contextvars
import json
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.fixture(autouse=True)
def _clean_parent(monkeypatch):
    # Only the scheduler should supply an execution identity in the launch tests.
    monkeypatch.delenv("_HERMES_CRON_EXTERNAL_WORKER", raising=False)
    monkeypatch.delenv("HERMES_SESSION_CRON_EXECUTION_ID", raising=False)


@pytest.mark.parametrize("own_run", [True, False], ids=["agent-terminal", "external-cancel"])
def test_subprocess_removal_preserves_delivery_or_external_cancellation(
    tmp_path, monkeypatch, own_run,
):
    from cron import delivery_queue, executions, jobs, scheduler
    from terminal_backends.local import _make_run_env

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", None)
    monkeypatch.setattr(delivery_queue, "DELIVERY_DB", tmp_path / "cron" / "deliveries.db")
    monkeypatch.setattr(scheduler, "_launch_external_cron_worker", lambda job: False)
    delivered = []
    final = "Final report"
    children = []

    def run_agent(job, **kwargs):
        # An independent caller can run in the same process, outside this fire's context.
        env = _make_run_env({}) if own_run else contextvars.Context().run(_make_run_env, {})
        env.update(
            HOME=str(tmp_path), USERPROFILE=str(tmp_path), HERMES_HOME=str(tmp_path),
            HERMES_RUNTIME_DIR=str(tmp_path / "runtime"), HERMES_DISABLE_LAZY_INSTALLS="1",
            TMPDIR=str(tmp_path), TMP=str(tmp_path), TEMP=str(tmp_path),
        )
        child = subprocess.run(
            [sys.executable, "-c",
             "import sys; from cron.jobs import remove_job; assert remove_job(sys.argv[1])",
             job["id"]],
            cwd=str(Path(jobs.__file__).resolve().parent.parent),
            env=env, text=True, capture_output=True, timeout=30, check=False,
        )
        children.append(child)
        if own_run and child.returncode != 0:
            retained = jobs.get_job(job["id"])
            assert retained is not None
            assert retained["fire_claim"]["by"] == job["fire_claim"]["by"]
            assert output.read_text(encoding="utf-8") == "Earlier output"
            assert jobs.pause_job(job["id"])
        return True, "Run archive", final, None

    def deliver(job, content, for_failure):
        assert not for_failure
        delivered.append(content)

    monkeypatch.setattr(scheduler, "run_job", run_agent)
    with jobs.use_cron_store(tmp_path):
        job = jobs.create_job(prompt="Produce a report", schedule="every 5m", deliver="telegram")
        assert jobs.claim_job_for_fire(job["id"])
        job = jobs.get_job(job["id"])
        assert job is not None
        output = jobs.save_job_output(job["id"], "Earlier output")
        assert scheduler.run_one_job(job)
        assert len(children) == 1
        child = children[0]
        execution = executions.get_execution(job["execution_id"])
        assert execution is not None
        if own_run:
            assert child.returncode != 0, "terminal child silently deleted its live delivery claim"
            assert "Pause" in child.stderr
            assert execution["status"] == "completed"
            assert execution["delivery_outcome"] == "queued"
            queued = delivery_queue.get_status(job["execution_id"])
            assert queued is not None and queued["content"] == final
            assert delivery_queue.drain(deliver) == 1
            assert delivery_queue.drain(deliver) == 0
            assert delivered == [final]
            settled = executions.get_execution(job["execution_id"])
            assert settled is not None and settled["delivery_outcome"] == "delivered"
            stored = jobs.get_job(job["id"])
            assert stored is not None
            assert stored["state"] == "paused"
            assert stored["last_status"] == "ok"
            assert stored["fire_claim"] is None
        else:
            assert child.returncode == 0, child.stderr
            assert jobs.get_job(job["id"]) is None
            assert execution["status"] == "cancelled"
            assert execution["error"] == "job removed while running"
            assert delivery_queue.get_status(job["execution_id"]) is None
            assert delivery_queue.drain(deliver) == 0
            assert delivered == []


@pytest.mark.parametrize("external", [False, True], ids=["in-process", "external-worker"])
def test_script_only_job_can_pause_after_cli_removal_refusal(tmp_path, monkeypatch, external):
    """The no-agent script runs the real CLI and handles refusal before returning its report."""
    from cron import delivery_queue, executions, jobs, scheduler
    from gateway.config import GatewayConfig, Platform, PlatformConfig

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", None)
    monkeypatch.setattr(delivery_queue, "DELIVERY_DB", tmp_path / "cron" / "deliveries.db")
    sent = []

    def send(target, content, *args):
        sent.append(content)
        return True

    config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True)})
    monkeypatch.setattr("gateway.config.load_gateway_config", lambda: config)
    monkeypatch.setattr("cron.scheduler_delivery._deliver_standalone", send)
    # No live gateway in the fixture: external worker delivery stays queued.
    monkeypatch.setattr(delivery_queue, "DEFAULT_DELIVERY_WAIT_TIMEOUT_SECONDS", 0)
    scripts = tmp_path / "scripts"
    scripts.mkdir(exist_ok=True)
    script = scripts / "report.py"
    script.write_text(
        "import subprocess, sys\n"
        "cli = [sys.executable, '-m', 'hermes_cli.main', 'cron']\n"
        "remove = subprocess.run([*cli, 'remove', 'report-job'], capture_output=True, text=True, timeout=30)\n"
        "if remove.returncode:\n"
        "    assert 'Pause' in remove.stdout, remove.stdout + remove.stderr\n"
        "    subprocess.run([*cli, 'pause', 'report-job'], capture_output=True, check=True, timeout=30)\n"
        "print('Final report', flush=True)\n",
        encoding="utf-8",
    )
    with jobs.use_cron_store(tmp_path):
        created = jobs.create_job(name="report-job", prompt="", schedule="every 5m", no_agent=True,
                                  script=script.name, workdir=str(Path(jobs.__file__).resolve().parents[1]),
                                  deliver="telegram:12345", wrap_response=False)
        assert jobs.claim_job_for_fire(created["id"])
        job = jobs.get_job(created["id"])
        assert job is not None
        execution_id = executions.create_execution(job["id"], source="builtin")["id"]
        job["execution_id"] = execution_id
        if external:
            assert executions.mark_execution_handoff_pending(execution_id)
            payload = tmp_path / "fire.json"
            payload.write_text(json.dumps({"job": job, "profile_home": str(tmp_path)}), encoding="utf-8")
            assert scheduler._run_external_worker_payload(payload, tmp_path / "fire.ready")
        else:
            assert scheduler.run_one_job(job)
        row = executions.get_execution(execution_id)
        assert row is not None and row["status"] == "completed", row
        stored = jobs.get_job(job["id"])
        assert stored is not None and stored["state"] == "paused"
        queued = delivery_queue.get_status(execution_id)
        if external:
            assert queued is not None and queued["status"] == "pending"
            assert queued["content"] == "Final report"
            assert not sent
        else:
            assert row["delivery_outcome"] == "delivered"
            assert queued is None
            assert sent == ["Final report"]


@pytest.mark.parametrize("identity", [
    "missing-ledger", "missing-row", "empty-marker", "corrupt-ledger",
    "wrong-home", "wrong-ledger", "wrong-store", "same-context", "other-job", "finished", "active",
])
def test_worker_removal_requires_verifiable_profile_local_identity(tmp_path, monkeypatch, identity):
    from cron import executions, jobs

    home = tmp_path / "profile"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", None)
    with jobs.use_cron_store(home):
        job = jobs.create_job(prompt="Produce a report", schedule="every 5m")
        assert jobs.claim_job_for_fire(job["id"])
        before = jobs.get_job(job["id"])
        output = jobs.save_job_output(job["id"], "Earlier output")
        execution_id = "missing-execution"
        ledger = home / "cron" / "executions.db"
        if identity == "corrupt-ledger":
            ledger.write_text("not a database", encoding="utf-8")
        elif identity in {"other-job", "active", "finished", "missing-row"}:
            execution = executions.create_execution(
                job["id"] if identity in {"active", "finished"} else "other-job", source="test")
            assert executions.mark_execution_running(execution["id"])
            if identity != "missing-row":
                execution_id = execution["id"]
            if identity == "finished":
                assert executions.finish_execution(execution_id, success=True)
        elif identity in {"wrong-home", "wrong-ledger", "wrong-store"}:
            origin = tmp_path / "other-profile"
            with monkeypatch.context() as scoped:
                scoped.setenv("HERMES_HOME", str(origin))
                execution = executions.create_execution("other-job", source="test")
                execution_id = execution["id"]
                assert executions.mark_execution_running(execution_id)
            if identity == "wrong-ledger":
                monkeypatch.setattr(executions, "EXECUTIONS_FILE", origin / "cron" / "executions.db")
            elif identity == "wrong-store":
                # Valid ledger and execution, but the job store is still pinned to home.
                monkeypatch.setenv("HERMES_HOME", str(origin))
            else:
                # The active profile has a valid ledger, but not the inherited execution.
                executions.create_execution("local-job", source="test")
        # Exercise the worker-only fallback independently of the scheduler launch tests.
        monkeypatch.setenv("_HERMES_CRON_EXTERNAL_WORKER", "" if identity == "empty-marker" else execution_id)
        scope = (jobs.self_removal_delivery_scope(job["id"])
                 if identity == "same-context" else contextlib.nullcontext())
        with scope:
            if identity in {"same-context", "other-job", "finished"}:
                assert jobs.remove_job(job["id"])
                assert jobs.get_job(job["id"]) is None
                assert not output.exists()
                assert jobs.self_removal_delivery_allowed(job["id"]) == (identity == "same-context")
            else:
                reason = "Pause" if identity == "active" else "Cannot .*verif"
                with pytest.raises(ValueError, match=reason):
                    jobs.remove_job(job["id"])
                assert jobs.get_job(job["id"]) == before
                assert output.read_text(encoding="utf-8") == "Earlier output"
