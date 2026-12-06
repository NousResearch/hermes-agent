"""A finished cron run finalizes its session, as every other surface does at its end.

The scheduler ended the row (``cron_complete``) but never ran ``finalize_session``, so plugin
``on_session_finalize`` never fired and the run's Relay conversation stayed open until the process
stopped: the one-shot gap of #79471 on the cron end path. Real storage; the Relay coordinator and
plugin hooks record what reaches them.
"""
import threading
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from agent import relay_runtime
from cron.scheduler import _finalize_cron_session
from cron.scheduler_detached_worker import defer_teardown_to_running_worker
from hermes_cli import observability, plugins
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import storage_handle


@pytest.fixture()
def finalized(monkeypatch):
    closed, hooks = [], []
    monkeypatch.setattr(relay_runtime, "SESSION_COORDINATOR", SimpleNamespace(
        finalize_conversation=lambda **kwargs: closed.append(kwargs)))
    monkeypatch.setattr(observability, "observe_lifecycle", lambda *args, **kwargs: None)
    monkeypatch.setattr(plugins, "invoke_hook", lambda name, **kwargs: hooks.append((name, kwargs)) or [])
    return closed, hooks


def _cron_run(tmp_path, session_id, **seed):
    store = storage_handle(tmp_path)
    seed_session(store, session_id, "cron", **seed)
    seed_messages(store, session_id, {"role": "user", "content": "brief"},
                  {"role": "assistant", "content": "done"})
    return store


def test_completed_cron_run_finalizes_its_session_once(tmp_path, finalized):
    closed, hooks = finalized
    store = _cron_run(tmp_path, "cron_job_run")

    _finalize_cron_session(store, None, "job", "Daily brief", "cron_job_run")

    assert storage_handle(tmp_path).sessions.get("cron_job_run").end_reason == "cron_complete"
    assert closed == [{"profile_key": relay_runtime.current_profile_key(), "session_id": "cron_job_run"}]
    assert hooks == [("on_session_finalize",
                      {"session_id": "cron_job_run", "platform": "cron", "reason": "cron_complete"})]


def test_cron_row_already_ended_elsewhere_is_not_finalized_again(tmp_path, finalized):
    """The first end wins: a row another surface ended (and finalized) keeps that end, and the
    scheduler's no-op end does not finalize it a second time."""
    closed, hooks = finalized
    store = _cron_run(tmp_path, "cron_job_viewed", end_reason="cli_close")

    _finalize_cron_session(store, None, "job", "Daily brief", "cron_job_viewed")

    assert storage_handle(tmp_path).sessions.get("cron_job_viewed").end_reason == "cli_close"
    assert closed == [] and hooks == []


def test_run_outliving_its_job_finalizes_under_the_job_profile(tmp_path, monkeypatch):
    """A worker that outlived ``run_job`` finalizes from its Future's callback, which runs on the
    pool thread outside the job's context: it must still resolve the job's profile, not the launch one."""
    from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override

    homes = []
    monkeypatch.setattr("cron.scheduler._finalize_cron_session", lambda *args, **kwargs: homes.append(get_hermes_home()))
    monkeypatch.setattr("cron.scheduler._teardown_cron_agent", lambda *args, **kwargs: None)
    profile = tmp_path / "profiles" / "worker"
    profile.mkdir(parents=True)
    future = Future()
    token = set_hermes_home_override(str(profile))
    try:
        assert defer_teardown_to_running_worker(future, object(), None, "job", "name", "cron_job_late") is True
    finally:
        reset_hermes_home_override(token)

    worker = threading.Thread(target=future.set_result, args=({"final_response": "late"},))
    worker.start()
    worker.join(10)
    assert homes == [profile]
