"""``external_scheduler`` on listed cron jobs: who starts them, answered without loading the provider."""

import socket
import time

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
def worker(tmp_path, monkeypatch):
    """A default home on the built-in ticker and a worker home on a real user-installed external scheduler."""
    from hermes_cli import profiles

    default = tmp_path / ".hermes"
    worker = default / "profiles" / "worker"
    plugin = worker / "plugins" / "remote"
    for path in (default / "cron", worker / "cron", plugin):
        path.mkdir(parents=True)
    (default / "config.yaml").write_text("model: test-model\n")
    (worker / "config.yaml").write_text("cron:\n  provider: remote\nplugins:\n  enabled: [remote]\n")
    (plugin / "__init__.py").write_text(PLUGIN)
    (plugin / "plugin.yaml").write_text("name: remote\nversion: 1.0.0\ndescription: test\n")
    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: default)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: default / "profiles")
    monkeypatch.setattr("cron.scheduler_provider.cron_registry_profile_count", lambda *_a, **_k: 1)
    return worker


def _create(profile, name):
    return web_cron._call_cron_for_profile(profile, "create_job", prompt="p", schedule="every 1h", name=name)


def test_accepted_and_refused_jobs_list_alike_without_loading_the_provider(worker, monkeypatch):
    _create("default", "local")
    _create("worker", "accepted")
    with pytest.raises(CronSchedulerRegistrationError):
        _create("worker", "refused")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("listing jobs loaded the scheduler provider or opened a connection")

    monkeypatch.setattr("plugins.cron_providers.load_cron_scheduler", forbidden)
    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)

    listed = {job["name"]: job["external_scheduler"] for job in routes._list_cron_jobs_sync("all")}
    assert listed == {"local": False, "accepted": True, "refused": True}


def test_a_built_in_ticker_standing_in_for_the_provider_owns_the_jobs(worker):
    """It stamps the store when the provider is unavailable, rejected, or cannot serve several profiles."""
    _create("worker", "accepted")
    external = lambda: routes._list_cron_jobs_sync("worker")[0]["external_scheduler"]
    stamp = worker / "cron" / "ticker_heartbeat"

    stamp.write_text(str(time.time()))
    assert external() is False
    stamp.write_text(str(time.time() - 3600))  # left from before the provider was selected
    assert external() is True
