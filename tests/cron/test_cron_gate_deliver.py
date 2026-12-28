"""A wake gate may route THIS run's delivery: ``{"wakeAgent": true, "deliver": "<target>"}``.

The gate script owns the routing decision (e.g. a ledger whose entries each name the thread they
belong to), so the agent never has to deliver anything itself — its final answer goes where the
gate said, in the same ``deliver`` grammar. The stored job keeps its own ``deliver``; a run whose
gate names no target delivers to it as before. ``failure_deliver`` still wins for failures.
"""

import pytest

import cron.scheduler as s
from cron.scheduler import _resolve_delivery_targets
from cron.scheduler_prompt import _wake_gate_deliver


class TestWakeGateDeliverParse:
    def test_deliver_is_read_from_the_gate_line(self):
        out = 'ledger text\n{"wakeAgent": true, "deliver": "slack:D0THREAD"}'
        assert _wake_gate_deliver(out) == "slack:D0THREAD"

    @pytest.mark.parametrize("out", [
        "",
        "plain text only",
        '{"wakeAgent": true}',
        '{"wakeAgent": true, "deliver": ""}',
        '{"wakeAgent": true, "deliver": 5}',
        '{"wakeAgent": true, "deliver": "slack:D0X"}\ntrailing text',
    ])
    def test_no_override_without_a_gate_deliver(self, out):
        assert _wake_gate_deliver(out) is None


class TestRunDeliverResolution:
    def test_run_deliver_replaces_the_job_target_for_this_run(self):
        job = {"deliver": "slack:D0MAIN", "_run_deliver": "slack:D0THREAD"}
        assert [t["chat_id"] for t in _resolve_delivery_targets(job)] == ["D0THREAD"]

    def test_failures_follow_the_run_target_unless_failure_deliver_is_set(self):
        job = {"deliver": "slack:D0MAIN", "_run_deliver": "slack:D0THREAD"}
        assert [t["chat_id"] for t in _resolve_delivery_targets(job, for_failure=True)] == ["D0THREAD"]
        job["failure_deliver"] = "slack:D0ALERTS"
        assert [t["chat_id"] for t in _resolve_delivery_targets(job, for_failure=True)] == ["D0ALERTS"]


class TestPrepareStampsRunDeliver:
    def _prepare(self, monkeypatch, job, gate_output):
        monkeypatch.setattr(s, "_run_job_script_with_claim_heartbeat",
                            lambda *_a, **_kw: (True, gate_output))
        monkeypatch.setattr(s, "_build_job_prompt", lambda *_a, **_kw: "prompt")
        monkeypatch.setattr(s, "_apply_monitor_gate", lambda job, _id, _name, extra, *_staged: (None, extra, None))
        monkeypatch.setattr("hermes_cli.config.require_parseable_user_config", lambda: None)
        return s._prepare_job_prompt(job, job["id"], job["name"], None, None)

    def _job(self):
        return {"id": "j1", "name": "gate", "prompt": "p", "script": "gate.py", "deliver": "slack:D0MAIN"}

    def test_gate_target_is_stamped_on_the_run_job(self, monkeypatch):
        job = self._job()
        early, prompt = self._prepare(monkeypatch, job, '{"wakeAgent": true, "deliver": "slack:D0THREAD"}')
        assert early is None and prompt == "prompt"
        assert job["_run_deliver"] == "slack:D0THREAD"
        assert job["deliver"] == "slack:D0MAIN"

    def test_a_previous_runs_target_never_leaks_into_the_next(self, monkeypatch):
        job = dict(self._job(), _run_deliver="slack:D0OLD")
        self._prepare(monkeypatch, job, '{"wakeAgent": true}')
        assert "_run_deliver" not in job

    def test_run_deliver_crosses_the_authority_boundary(self):
        from gateway.session_cron import RUN_JOB_FLAGS
        assert "_run_deliver" in RUN_JOB_FLAGS
