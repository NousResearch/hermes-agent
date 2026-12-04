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


def _policy(*, notify=True, hide_diagnostics=False):
    return {"platforms": {"telegram": {"enabled": True, "gateway_restart_notification": notify}},
            "display": {"suppress_warning_notifications": hide_diagnostics}}


def _served_owner(tmp_path, monkeypatch, *, root_cfg, worker_cfg):
    """Host serving ``worker``, whose job runs on its own Telegram bot; returns the bot and the homes
    it observed while sending."""
    import hermes_yaml as yaml
    from hermes_constants import get_hermes_home

    runner, root, worker = _homes(tmp_path, monkeypatch, launch="default")
    for home, cfg in ((root, root_cfg), (worker, worker_cfg)):
        (home / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with _profile_cron_scope(root):
        runner.config = load_gateway_config()
    with _profile_cron_scope(worker):
        runner._profile_configs = {"worker": load_gateway_config()}
    seen = []

    class _Seen(_Bot):
        async def send(self, *a, **kw):
            seen.append(get_hermes_home())
            return await super().send(*a, **kw)

    own = _Seen()
    runner._primary_profile_name, runner.adapters = "default", {}
    runner._profile_adapters = {"worker": {Platform.TELEGRAM: own}}
    return runner, root, worker, own, seen


@pytest.mark.asyncio
@pytest.mark.parametrize("switch", ["restart", "diagnostic"])
@pytest.mark.parametrize("muted", ["owner", "root"])
async def test_the_owners_mute_decides_its_interrupted_notice(tmp_path, monkeypatch, muted, switch):
    """Both ``gateway_restart_notification`` and ``display.suppress_warning_notifications`` are the
    OWNING profile's decisions: owner muted and root on stays silent, root muted and owner on sends,
    presented and sent inside the owner's scope."""
    off = _policy(notify=switch != "restart", hide_diagnostics=switch == "diagnostic")
    runner, root, worker, own, seen = _served_owner(
        tmp_path, monkeypatch, root_cfg=off if muted == "root" else _policy(),
        worker_cfg=off if muted == "owner" else _policy())
    job_id = _start(worker, "worker-job", "telegram:5550001111")
    try:
        with _profile_cron_scope(root):
            sent = await runner._notify_interrupted_cron_jobs(scheduler.mark_running_jobs_interrupted("test shutdown"))
    finally:
        _release(worker, job_id)

    expected = 0 if muted == "owner" else 1
    assert (sent, len(own.sent)) == (expected, expected)
    assert all(home.resolve() == worker.resolve() for home in seen)


@pytest.mark.asyncio
@pytest.mark.parametrize("notify", [True, False])
async def test_a_bare_job_id_keeps_the_launch_profiles_policy(tmp_path, monkeypatch, notify):
    """A legacy bare ID (no owning home) is the launch store's job under the launch profile's policy."""
    runner, root, _worker, _own, _seen = _served_owner(
        tmp_path, monkeypatch, root_cfg=_policy(notify=notify), worker_cfg=_policy(notify=not notify))
    root_bot = _Bot()
    runner.adapters = {Platform.TELEGRAM: root_bot}
    job_id = _start(root, "root-job", "telegram:5550001111")
    try:
        with _profile_cron_scope(root):
            bare = [str(jid) for jid in scheduler.mark_running_jobs_interrupted("test shutdown")]
            assert bare == [job_id] and type(bare[0]) is str
            sent = await runner._notify_interrupted_cron_jobs(bare)
    finally:
        _release(root, job_id)

    assert (sent, len(root_bot.sent)) == ((1, 1) if notify else (0, 0))


@pytest.mark.asyncio
@pytest.mark.parametrize("standalone", [False, True])
async def test_interrupted_notice_is_rendered_in_the_job_owners_language(tmp_path, monkeypatch, standalone):
    from agent.i18n import reset_language_cache, t

    runner, root, worker, own, seen = _served_owner(
        tmp_path, monkeypatch, root_cfg={**_policy(), "display": {"language": "en"}},
        worker_cfg={**_policy(), "display": {"language": "es"}})
    if standalone:
        runner.config = runner._profile_configs.pop("worker")
        runner._primary_profile_name, runner.adapters = "worker", {Platform.TELEGRAM: own}
        runner._profile_adapters = {}
    reset_language_cache()
    with _profile_cron_scope(worker):
        expected = t("gateway.shutdown.cron_interrupted", job="summary", action=t("gateway.shutdown.action_restarting"))
    with _profile_cron_scope(root):
        assert expected != t("gateway.shutdown.cron_interrupted", job="summary", action=t("gateway.shutdown.action_restarting"))
    job_id = _start(worker, "summary", "telegram:5550001111")
    try:
        with _profile_cron_scope(worker if standalone else root):
            await runner._notify_interrupted_cron_jobs(scheduler.mark_running_jobs_interrupted("test shutdown"))
    finally:
        _release(worker, job_id)
    assert own.sent == [("5550001111", expected)] and seen == [worker]
