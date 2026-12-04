"""_CronRunScope binds the run initiator (cron + task id) and the per-job read-only policy
for every cron run, and releases both on exit."""

import pytest


@pytest.fixture
def clean_detectors(monkeypatch):
    monkeypatch.setattr("tools.read_only_guard._detect_unattended_context", lambda: None)
    monkeypatch.setattr("tools.read_only_guard._approvals_config", dict)


def _scope(job):
    from cron.scheduler import _CronRunScope
    return _CronRunScope(job=job, job_id=job["id"], execution_id="exec1")


class TestCronRunScopeInitiator:
    def test_enter_binds_cron_initiator_with_task_id(self, clean_detectors):
        from agent.run_initiator import resolve_run_initiator
        scope = _scope({"id": "j1"})
        scope.enter()
        try:
            init = resolve_run_initiator()
            assert init.kind == "cron" and init.root_kind == "cron"
            assert init.id.startswith("cron:j1:exec1")
        finally:
            scope.exit()
        assert resolve_run_initiator().kind == "person"

    def test_per_job_read_only_flag_activates_policy(self, clean_detectors):
        from tools.read_only_guard import active_read_only_policy
        scope = _scope({"id": "j2", "read_only": True})
        scope.enter()
        try:
            pol = active_read_only_policy()
            assert pol is not None and pol.context == "cron"
        finally:
            scope.exit()
        assert active_read_only_policy() is None

    def test_job_without_flag_keeps_global_default_off(self, clean_detectors):
        from tools.read_only_guard import active_read_only_policy
        scope = _scope({"id": "j3", "read_only": False})
        scope.enter()
        try:
            assert active_read_only_policy() is None
        finally:
            scope.exit()

    def test_malformed_per_job_flag_fails_closed(self, clean_detectors):
        from tools.read_only_guard import active_read_only_policy
        scope = _scope({"id": "j4", "read_only": "garbage"})
        scope.enter()
        try:
            assert active_read_only_policy() is not None  # ON, not silently off
        finally:
            scope.exit()
