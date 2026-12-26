"""``external_scheduler`` on listed cron jobs: whether they use one, answered without loading it."""

import os
import socket
import time
from pathlib import Path

import pytest

import hermes_cli.web_routers.cron as routes
import hermes_cli.web_server_cron as web_cron
from cron.scheduler import CronSchedulerRegistrationError

PLUGIN = '''
from cron.scheduler_provider import CronScheduler

class Remote(CronScheduler):
    name = "remote"
    def start(self, stop_event, **kwargs): pass
    def register_job(self, job):
        if job["name"] == "refused":
            raise TimeoutError("no answer")

def register(ctx):
    ctx.register_cron_scheduler(Remote())
'''


@pytest.fixture
def root():
    """The host's default home, configured to use a real user-installed external scheduler."""
    home = Path(os.environ["HERMES_HOME"])
    plugin = home / "plugins" / "remote"
    plugin.mkdir(parents=True)
    (home / "config.yaml").write_text("cron:\n  provider: remote\nplugins:\n  enabled: [remote]\n")
    (plugin / "__init__.py").write_text(PLUGIN)
    (plugin / "plugin.yaml").write_text("name: remote\nversion: 1.0.0\ndescription: test\n")
    return home


def _create(profile, name):
    return web_cron._call_cron_for_profile(profile, "create_job", prompt="p", schedule="every 1h", name=name)


def _listed(monkeypatch):
    """Every job's flag, from a listing that may neither load the provider nor open a connection."""
    def forbidden(*_args, **_kwargs):
        raise AssertionError("listing jobs loaded the scheduler provider or opened a connection")

    with monkeypatch.context() as patch:
        patch.setattr("plugins.cron_providers.load_cron_scheduler", forbidden)
        patch.setattr("cron.scheduler_provider.resolve_cron_scheduler", forbidden)
        patch.setattr(socket.socket, "connect", forbidden)
        return {job["name"]: job["external_scheduler"] for job in routes._list_cron_jobs_sync("all")}


def _stamp(home, age_s):
    (home / "cron" / "ticker_heartbeat").write_text(str(time.time() - age_s))


def test_listing_keeps_saved_jobs_when_the_config_backend_is_unavailable(root, monkeypatch):
    _create("default", "saved")
    monkeypatch.setenv("HERMES_CONFIG_BACKEND", "unavailable-test-backend")
    assert _listed(monkeypatch) == {"saved": False}


def test_on_a_single_profile_host_accepted_and_refused_jobs_are_both_external(root, monkeypatch):
    _create("default", "accepted")
    with pytest.raises(CronSchedulerRegistrationError):
        _create("default", "refused")

    assert _listed(monkeypatch) == {"accepted": True, "refused": True}
    _stamp(root, 3600)  # left from before the provider was selected
    assert _listed(monkeypatch) == {"accepted": True, "refused": True}
    _stamp(root, 0)  # the built-in ticker is standing in for the provider
    assert _listed(monkeypatch) == {"accepted": False, "refused": False}


def test_on_a_two_profile_host_no_job_is_external_even_without_a_recent_heartbeat(root, monkeypatch):
    worker = root / "profiles" / "worker"
    (worker / "cron").mkdir(parents=True)
    (worker / "config.yaml").write_text((root / "config.yaml").read_text())
    _create("default", "main job")
    _create("worker", "worker job")
    built_in = {"main job": False, "worker job": False}

    assert _listed(monkeypatch) == built_in  # never stamped
    for home in (root, worker):
        _stamp(home, 3600)
    assert _listed(monkeypatch) == built_in
