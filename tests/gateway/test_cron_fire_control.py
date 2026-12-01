"""The hosted cron fire path (dashboard -> gateway) never depends on the API server channel.

The dashboard hands a Chronos fire to the gateway's ``cron-fire`` control-socket verb; these tests run
the real dashboard forwarder against a real control socket serving the real verb, with no API server
listening anywhere.
"""

import asyncio
import threading
from pathlib import Path

import pytest

from hermes_cli import web_server_cron
from cron.scheduler_provider import CronScheduler
from gateway.control_socket import GatewayControlServer
from gateway.cron_fire import FIRE_VERB, cron_fire_verb
from hermes_constants import get_hermes_home

pytestmark = pytest.mark.platforms("posix")  # Unix-socket transport; the named pipe rides the wine2e lane


class _Provider(CronScheduler):
    """Records what the gateway verb asks of the active external provider."""

    def __init__(self, valid_token: str = "good"):
        self.valid_token = valid_token
        self.claimed: list[str] = []
        self.fired = threading.Event()
        self.fired_with: dict = {}

    @property
    def name(self):
        return "probe"

    def start(self, stop_event, **kw):
        pass

    def verify_fire(self, token):
        return {"purpose": "cron_fire"} if token == self.valid_token else None

    def claim_fire(self, job_id, *, force=False, manual=False):
        self.claimed.append(job_id)
        return {"id": job_id, "execution_id": "e1"}

    def fire_claimed(self, claimed_job, *, adapters=None, loop=None, cancel_event=None):
        self.fired_with = {"job": claimed_job["id"], "adapters": adapters}
        self.fired.set()
        return True


class _Runner:
    _running = True
    _draining = False
    _external_drain_active = False
    adapters = {"telegram": object()}

    def _served_profile_for_home(self, home):
        return None


def _forward_through_real_socket(monkeypatch, provider, authorization):
    """Real ``_forward_cron_fire_to_gateway`` -> real control socket -> real ``cron-fire`` verb."""
    home = Path(get_hermes_home())
    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: provider)
    monkeypatch.setattr(web_server_cron, "_cron_profile_home", lambda _p: ("default", home))
    runner = _Runner()

    async def scenario():
        server = GatewayControlServer(
            home, verb_handlers={FIRE_VERB: cron_fire_verb(runner, asyncio.get_running_loop())})
        assert await server.start()
        try:
            return await web_server_cron._forward_cron_fire_to_gateway("default", "job1", authorization)
        finally:
            await server.stop()

    return asyncio.run(scenario()), runner


def test_dashboard_fire_runs_the_job_with_no_api_server(monkeypatch):
    provider = _Provider()
    answer, runner = _forward_through_real_socket(monkeypatch, provider, "Bearer good")

    assert answer == (202, {"status": "accepted", "job_id": "job1"})
    assert provider.fired.wait(5)
    # The gateway's live adapters reach the run (relay-fronted / E2EE delivery).
    assert provider.fired_with == {"job": "job1", "adapters": runner.adapters}


def test_gateway_refuses_a_fire_its_provider_does_not_verify(monkeypatch):
    provider = _Provider()
    answer, _ = _forward_through_real_socket(monkeypatch, provider, "Bearer forged")

    assert answer == (401, {"error": "invalid fire token"})
    assert provider.claimed == [] and not provider.fired.is_set()
