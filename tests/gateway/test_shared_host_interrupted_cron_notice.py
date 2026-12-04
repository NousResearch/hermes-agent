"""An interrupted cron job's notice is resolved in the home that owns the job.

On a shared host a served profile's jobs live in its own store and its output leaves through its
own adapters, but the shutdown notice for a job the stop killed read the job from the launch store and
looked only in the launch adapters: the served profile's owner was never told. The running-job
registry knows each claim's home; it carries it to the notifier. Real ``create_job``,
``try_register_running_job``, ``mark_running_jobs_interrupted`` and the gateway notifier; only the
bots are fakes.
"""
from types import SimpleNamespace

import pytest

from cron import jobs, scheduler
from cron.scheduler_provider import _profile_cron_scope
from gateway.config import Platform, load_gateway_config
from gateway.run import GatewayRunner


class _Bot:
    def __init__(self):
        self.sent = []

    async def send(self, chat_id, content=None, metadata=None, **kw):
        self.sent.append((chat_id, content))
        return SimpleNamespace(success=True, message_id="m", error=None)


def _homes(tmp_path, monkeypatch, *, launch):
    root = tmp_path / "custom"
    worker = root / "profiles" / "worker"
    worker.mkdir(parents=True)
    for home in (root, worker):
        (home / "config.yaml").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(worker if launch == "worker" else root))
    runner = object.__new__(GatewayRunner)
    runner.config = load_gateway_config()
    runner._restart_requested = True
    runner._profile_bot_platforms = {}
    return runner, root, worker


def _start(home, name, deliver):
    with _profile_cron_scope(home):
        job = jobs.create_job(name, "every 2h", deliver=deliver, name=name)
        assert scheduler.try_register_running_job(job["id"])
    return job["id"]


def _release(home, job_id):
    with _profile_cron_scope(home):
        scheduler.release_running_job(job_id)
        scheduler._consume_interrupted_flag(job_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("launch", ["worker", "default"], ids=["standalone", "served-by-host"])
async def test_a_served_profiles_interrupted_job_notifies_through_its_own_bot(tmp_path, monkeypatch, launch):
    runner, root, worker = _homes(tmp_path, monkeypatch, launch=launch)
    own = _Bot()
    if launch == "worker":
        runner._primary_profile_name, runner.adapters, runner._profile_adapters = "worker", {Platform.TELEGRAM: own}, {}
    else:
        runner._primary_profile_name, runner.adapters = "default", {}
        runner._profile_adapters = {"worker": {Platform.TELEGRAM: own}}
    job_id = _start(worker, "summary", "telegram:5550001111")
    try:
        with _profile_cron_scope(worker if launch == "worker" else root):
            interrupted = scheduler.mark_running_jobs_interrupted("test shutdown")
            assert job_id in interrupted
            sent = await runner._notify_interrupted_cron_jobs(interrupted)
    finally:
        _release(worker, job_id)

    assert sent == 1 and [chat for chat, _ in own.sent] == ["5550001111"]


@pytest.mark.asyncio
async def test_identical_job_ids_in_two_homes_each_notify_their_owner(tmp_path, monkeypatch):
    """Each home's job is read from its own store and leaves through its own profile's bot, even when
    both name the same chat: they are two jobs, so neither notice suppresses the other."""
    runner, root, worker = _homes(tmp_path, monkeypatch, launch="default")
    root_bot, worker_bot = _Bot(), _Bot()
    runner._primary_profile_name, runner.adapters = "default", {Platform.TELEGRAM: root_bot}
    runner._profile_adapters = {"worker": {Platform.TELEGRAM: worker_bot}}
    monkeypatch.setattr(jobs.uuid, "uuid4", lambda: SimpleNamespace(hex="feedfacecafe0000"))
    root_id = _start(root, "root-job", "telegram:5550001111")
    worker_id = _start(worker, "worker-job", "telegram:5550001111")
    assert root_id == worker_id
    try:
        interrupted = scheduler.mark_running_jobs_interrupted("test shutdown")
        assert len(interrupted) == 2
        sent = await runner._notify_interrupted_cron_jobs(interrupted)
    finally:
        _release(root, root_id)
        _release(worker, worker_id)

    assert sent == 2
    assert [chat for chat, _ in root_bot.sent] == ["5550001111"]
    assert [chat for chat, _ in worker_bot.sent] == ["5550001111"]
    assert "root-job" in root_bot.sent[0][1] and "worker-job" in worker_bot.sent[0][1]
