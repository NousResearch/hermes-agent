"""An external cron provider on a host with more than one profile: the gateway runs the built-in
ticker there, so nothing may arm the external registry (the gateway would refuse every fire), and
gateway start disarms what was armed before."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import types
from pathlib import Path

import pytest

from cron import jobs
from cron.scheduler import _notify_provider_jobs_changed, create_job_with_scheduler_registration
from cron.scheduler_provider import (CronScheduler, InProcessCronScheduler, _profile_cron_scope,
                                     effective_cron_scheduler)
from cron.plugin_api import ensure_named_job


class _FakeNas:
    def __init__(self):
        self.provisions: list[str] = []

    def provision(self, *, job_id, fire_at, agent_callback_url, dedup_key):
        self.provisions.append(job_id)
        return {}

    def list_armed(self):
        return []


@pytest.fixture
def root():
    return Path(os.environ["HERMES_HOME"])


@pytest.fixture
def chronos(monkeypatch):
    """The real Chronos provider as ``cron.provider``, its NAS client faked."""
    from plugins.cron_providers.chronos import ChronosCronScheduler

    provider = ChronosCronScheduler()
    provider._client = nas = _FakeNas()
    monkeypatch.setattr("plugins.cron_providers.chronos._cfg", lambda key: f"https://{key}.test")
    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: provider)
    return provider, nas


def _add_profile(root: Path, name: str) -> Path:
    home = root / "profiles" / name
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")  # identity marker: a live profile
    return home


def _arm_every_way() -> None:
    create_job_with_scheduler_registration(prompt="check in", schedule="every 1h")
    _notify_provider_jobs_changed()
    ensure_named_job("follow-up", prompt="check in", schedule="every 2h")
    ensure_named_job("follow-up", prompt="check in", schedule="every 2h")  # re-registers the existing job


@pytest.mark.parametrize("launch", ["default", "worker"])
def test_multi_profile_host_arms_nothing_in_the_external_registry(root, chronos, monkeypatch, launch):
    """Also from a named profile's own process (a tool call in that profile's worker), which never
    sees the gateway's state."""
    _provider, nas = chronos
    worker = _add_profile(root, "worker")
    if launch == "worker":
        monkeypatch.setenv("HERMES_HOME", str(worker))

    _arm_every_way()

    assert isinstance(effective_cron_scheduler(), InProcessCronScheduler)
    assert nas.provisions == []
    assert jobs.list_jobs(include_disabled=True)  # the jobs are saved; the built-in ticker runs them


def test_single_profile_host_keeps_arming_the_external_provider(chronos):
    provider, nas = chronos

    _arm_every_way()

    assert effective_cron_scheduler() is provider
    assert nas.provisions and set(nas.provisions) == {j["id"] for j in jobs.list_jobs(include_disabled=True)}


class _RecordingExternal(CronScheduler):
    name = "chronos"

    def __init__(self, fail_first=False):
        self.unregistered: list[str] = []
        self.fail_first = fail_first

    def start(self, stop_event, **kw):
        pass

    def unregister_job(self, job_id):
        self.unregistered.append(job_id)
        if self.fail_first and len(self.unregistered) == 1:
            raise RuntimeError("registry unreachable")


def _start_gateway_cron(monkeypatch, homes):
    import gateway.run as gw_run
    from cron import scheduler_thread

    class _Thread:
        def __init__(self, *a, **k):
            pass

        def start(self):
            pass

    monkeypatch.setattr(gw_run, "_cron_tick_profile_homes", lambda _cfg: homes)
    monkeypatch.setattr(scheduler_thread, "SupervisedTickerThread", _Thread)
    monkeypatch.setattr(gw_run, "_start_gateway_housekeeping", lambda *a, **k: None)
    runner = types.SimpleNamespace(config={}, adapters={}, _profile_adapters=None, _primary_profile_name="default",
                                   _draining=False, _external_drain_active=False)

    async def _go():
        return gw_run._start_gateway_start_cron_and_housekeeping(runner)

    asyncio.run(_go())
    for thread in threading.enumerate():
        if thread.name == "cron-disarm-external":
            thread.join(5)
    return runner


@pytest.mark.parametrize("profiles", [1, 2])
def test_gateway_fallback_disarms_each_stored_job_once(root, monkeypatch, caplog, profiles):
    homes = [("default", root)] + ([("worker", _add_profile(root, "worker"))] if profiles == 2 else [])
    job_ids = []
    for _name, home in homes:
        with _profile_cron_scope(home):
            job_ids += [jobs.create_job(prompt="p", schedule="every 1h")["id"] for _ in range(2)]
    configured = _RecordingExternal(fail_first=True)
    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: configured)

    with caplog.at_level(logging.INFO, logger="cron.scheduler_provider"):
        runner = _start_gateway_cron(monkeypatch, homes)

    if profiles == 1:  # a single-profile host keeps the external provider and its triggers
        assert runner._cron_provider is configured and configured.unregistered == []
        return
    assert isinstance(runner._cron_provider, InProcessCronScheduler)
    # The first cancel failing neither stopped the rest nor gateway start.
    assert sorted(configured.unregistered) == sorted(job_ids)
    assert any("disarmed 3 of 4" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("mode", ["standalone", "parked"])
@pytest.mark.parametrize("launch", ["default", "worker"])
def test_standalone_and_parked_siblings_count_in_every_process(root, chronos, monkeypatch, mode, launch):
    """Every process on the host reaches one answer. A standalone sibling's own gateway counted two
    profiles and disarmed every trigger in default's store while default's gateway, counting one,
    still ran Chronos with no ticker: default's jobs stopped firing."""
    _provider, nas = chronos
    worker = _add_profile(root, "worker")
    if mode == "standalone":
        (worker / "config.yaml").write_text("gateway:\n  standalone: true\n", encoding="utf-8")
    else:
        (worker / "gateway.parked").write_text("", encoding="utf-8")
    if launch == "worker":
        monkeypatch.setenv("HERMES_HOME", str(worker))

    _arm_every_way()

    assert isinstance(effective_cron_scheduler(), InProcessCronScheduler)
    assert nas.provisions == []


def test_disarm_reads_the_launch_profiles_secrets_under_multiplex(root, monkeypatch):
    """The disarm thread starts with no scope while the gateway multiplexes, where an unscoped
    ``get_secret`` fails closed: every cancel failed and the stale triggers stayed armed."""
    from agent.secret_scope import get_secret, set_multiplex_active
    from cron.scheduler_provider import disarm_external_schedules

    (root / ".env").write_text("CRON_EXT_SECRET=launch-token\n", encoding="utf-8")
    homes = [("default", root), ("worker", _add_profile(root, "worker"))]
    with _profile_cron_scope(root):
        job_id = jobs.create_job(prompt="p", schedule="every 1h")["id"]
    seen: list[tuple[str, str | None]] = []

    class _SecretExternal(_RecordingExternal):
        def unregister_job(self, job_id):
            seen.append((job_id, get_secret("CRON_EXT_SECRET")))

    set_multiplex_active(True)
    try:
        thread = threading.Thread(target=disarm_external_schedules, args=(_SecretExternal(), homes))
        thread.start()
        thread.join(5)
    finally:
        set_multiplex_active(False)

    assert seen == [(job_id, "launch-token")]


def test_disarm_keeps_the_launch_secrets_when_multiplexing_starts_mid_batch(root, monkeypatch):
    """A rescan can start the disarm before the same rescan switches the gateway to multiplexing:
    the cancels after the switch still read the launch profile's secrets."""
    from agent.secret_scope import get_secret, set_multiplex_active
    from cron.scheduler_provider import disarm_external_schedules

    (root / ".env").write_text("CRON_EXT_SECRET=launch-token\n", encoding="utf-8")
    monkeypatch.setenv("CRON_EXT_SECRET", "launch-token")  # boot loaded the launch .env into the process
    with _profile_cron_scope(root):
        for _ in range(2):
            jobs.create_job(prompt="p", schedule="every 1h")
    seen: list[str | None] = []

    class _SwitchingExternal(_RecordingExternal):
        def unregister_job(self, job_id):
            seen.append(get_secret("CRON_EXT_SECRET"))
            set_multiplex_active(True)  # the gateway starts multiplexing after the first cancel

    try:
        thread = threading.Thread(target=disarm_external_schedules, args=(_SwitchingExternal(), [("default", root)]))
        thread.start()
        thread.join(5)
    finally:
        set_multiplex_active(False)

    assert seen == ["launch-token", "launch-token"]
