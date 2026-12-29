"""The hosted cron fire path (dashboard -> gateway) never depends on the API server channel.

The dashboard hands a Chronos fire to the gateway's ``cron-fire`` control-socket verb; these tests run
the real dashboard forwarder against a real control socket serving the real verb, with no API server
listening anywhere.
"""

import asyncio
import threading
import time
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
        self.occurrences: list = []
        self.claiming = threading.Event()
        self.release_claim = threading.Event()
        self.release_claim.set()
        self.fired = threading.Event()
        self.fired_with: dict = {}

    @property
    def name(self):
        return "probe"

    def start(self, stop_event, **kw):
        pass

    def verify_fire(self, token):
        return {"purpose": "cron_fire"} if token == self.valid_token else None

    def claim_fire(self, job_id, *, force=False, manual=False, occurrence=None):
        self.claimed.append(job_id)
        self.occurrences.append(occurrence)
        self.claiming.set()
        self.release_claim.wait(5)
        return {"id": job_id, "execution_id": "e1"}

    def fire_claimed(self, claimed_job, *, adapters=None, loop=None, cancel_event=None):
        self.fired_with = {"job": claimed_job["id"], "adapters": adapters}
        self.fired.set()
        return True


class _Runner:
    _running = True
    _draining = False
    _external_drain_active = False
    _primary_profile_name = "default"
    adapters = {"telegram": object()}
    # A secondary profile's own bot (``GatewayRunner._profile_adapters``).
    _profile_adapters = {"worker": {"telegram": object()}}
    _profile_bot_platforms = {"worker": {"telegram"}}
    # What bootstrap started; the verb never re-resolves the configured provider.
    _cron_provider = None
    served: dict = {}

    def _served_profile_for_home(self, home):
        return self.served.get(str(home))


def _forward_through_real_socket(monkeypatch, provider, authorization, *, scheduler=None, profile_home=None,
                                 during=None, job_id="job1"):
    """Real ``_forward_cron_fire_to_gateway`` -> real control socket -> real ``cron-fire`` verb.
    *scheduler* is what bootstrap started (default: *provider*); *during* runs on a thread while the
    hand-off is in flight."""
    home = Path(get_hermes_home())
    # The configured provider: what a re-resolution (instead of bootstrap's choice) would get.
    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: provider)
    target = profile_home or home
    monkeypatch.setattr(web_server_cron, "_cron_profile_home", lambda _p: ("default", target))
    monkeypatch.setattr(web_server_cron, "_gateway_listener", lambda _p, _h: (False, "default", home))
    runner = _Runner()
    runner._cron_provider = scheduler or provider
    if profile_home is not None:
        runner.served = {str(profile_home): "worker"}

    async def scenario():
        server = GatewayControlServer(
            home, verb_handlers={FIRE_VERB: cron_fire_verb(runner, asyncio.get_running_loop())})
        assert await server.start()
        try:
            forward = web_server_cron._forward_cron_fire_to_gateway(
                "default", job_id, authorization, fire_at="2026-12-01T09:00:00+00:00")
            if during is None:
                return await forward
            task = asyncio.ensure_future(forward)
            await asyncio.to_thread(during)
            return await task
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
    # The slot NAS armed rides the hand-off, so a redelivery of a slot already run loses its claim.
    assert provider.occurrences == ["2026-12-01T09:00:00+00:00"]


def test_a_fire_being_claimed_counts_as_gateway_work_until_its_run_ends(monkeypatch):
    """A drain or scale-to-zero suspend reads cron work from ``_running_cron_job_count``; a socket
    fire is invisible to cron's running registry until its (possibly slow) claim returns."""
    from gateway.run_shutdown import GatewayShutdownMixin

    provider = _Provider()
    provider.release_claim.clear()
    seen = {}

    def while_claiming():
        assert provider.claiming.wait(5)
        seen["claiming"] = GatewayShutdownMixin._running_cron_job_count()
        provider.release_claim.set()

    answer, _ = _forward_through_real_socket(monkeypatch, provider, "Bearer good", during=while_claiming)
    assert answer[0] == 202 and provider.fired.wait(5)
    assert seen["claiming"] == 1
    for _ in range(50):
        if GatewayShutdownMixin._running_cron_job_count() == 0:
            break
        time.sleep(0.05)
    assert GatewayShutdownMixin._running_cron_job_count() == 0


@pytest.mark.parametrize("case", ["builtin-effective", "secondary-profile"])
def test_fire_uses_the_started_scheduler_and_the_target_profiles_bot(monkeypatch, tmp_path, case):
    """Bootstrap starts the built-in ticker on a multi-profile host even when an external provider is
    configured: that ticker owns the jobs, so the verb never admits an external fire; it answers
    ``gone`` so the caller stops redelivering it. A fire for a secondary profile delivers through
    that profile's own bot, never the launch profile's."""
    from cron.scheduler_provider import InProcessCronScheduler

    provider = _Provider()
    if case == "builtin-effective":
        answer, _ = _forward_through_real_socket(
            monkeypatch, provider, "Bearer good", scheduler=InProcessCronScheduler())
        assert answer == (200, {"status": "gone", "job_id": "job1"})
        assert provider.claimed == [] and not provider.fired.is_set()
        return
    worker_home = tmp_path / "profiles" / "worker"
    worker_home.mkdir(parents=True)
    answer, runner = _forward_through_real_socket(monkeypatch, provider, "Bearer good", profile_home=worker_home)
    assert answer == (202, {"status": "accepted", "job_id": "job1"})
    assert provider.fired.wait(5)
    assert provider.fired_with["adapters"] is runner._profile_adapters["worker"]


@pytest.mark.parametrize("token,job_id,expected", [
    ("forged", "job1", 401),
    ("forged", CronScheduler.TICKER_WAKE_ID, 401),
    ("good", CronScheduler.TICKER_WAKE_ID, 200),
])
def test_gateway_never_dispatches_unverified_fires_or_wakes(monkeypatch, token, job_id, expected):
    provider = _Provider()
    (status, body), _ = _forward_through_real_socket(monkeypatch, provider, f"Bearer {token}", job_id=job_id)

    assert status == expected
    if expected == 401:
        assert body["error"] == "invalid fire token"
    else:
        assert body["status"] == "awake"
    assert provider.claimed == [] and not provider.fired.is_set()
