"""The dashboard's manual cron Run now / Stop while the session relay is on (``dashboard.sessions: gateway``).

With the relay on, a standalone ``hermes serve`` / ``hermes dashboard`` hands its chats to the gateway, the
home's one session owner. Run now must then be executed by that gateway too (its ``cron-run-now``
control-socket verb, beside the hosted ``cron-fire`` hand-off), never in the serve process; with no gateway
answering, the route says so with the relay's own reason instead of running the job here. Where the relay
is off, on an attach-only host, for a Desktop pool backend and for the app the gateway serves itself, the
in-process path is unchanged. Stop writes the per-execution cancel marker in the job's home, which the run
reads wherever it lives.

These tests drive the real route against a real job store and, for the hand-off, a real control socket
serving the real verb.
"""

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import hermes_cli.web_routers.cron as _rt_cron
import hermes_cli.web_server_cron as _web_server_cron
from cron.scheduler_provider import CronScheduler
from hermes_cli import web_server_session_relay as relay_mod
from hermes_constants import get_hermes_home

pytestmark = pytest.mark.platforms("posix")  # Unix-socket transport; the named pipe rides the wine2e lane

RELAY_REASON = "gateway_inaccessible:runtime_start_failed"


@pytest.fixture()
def worker_home(tmp_path, monkeypatch):
    """An isolated default home with one named profile, ``worker_alpha``, whose jobs these tests run."""
    from hermes_cli import profiles

    default_home = tmp_path / ".hermes"
    profiles_root = default_home / "profiles"
    worker = profiles_root / "worker_alpha"
    for home in (default_home, worker):
        (home / "cron").mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text("model: test-model\n", encoding="utf-8")
    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: default_home)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: profiles_root)
    # The control socket binds under the (short) test home; the job's own home rides the params.
    monkeypatch.setattr(_web_server_cron, "_gateway_listener",
                        lambda _p, _h: (False, "default", Path(get_hermes_home())))
    return worker


def _job(*, paused: bool = False) -> dict:
    job = _web_server_cron._call_cron_for_profile(
        "worker_alpha", "create_job", prompt="run now", schedule="every 1h", name="run-now-job")
    if paused:
        job = _web_server_cron._call_cron_for_profile("worker_alpha", "pause_job", job["id"])
    return job


class _GatewayScheduler(CronScheduler):
    """What the gateway's bootstrap started; records the claim and the run it is handed."""

    def __init__(self, *, claim: bool = True):
        self.claim = claim
        self.claims: list[dict] = []
        self.fired = threading.Event()
        self.fired_with: dict = {}

    @property
    def name(self):
        return "probe"

    def start(self, stop_event, **kw):
        pass

    def claim_fire(self, job_id, *, force=False, manual=False, occurrence=None):
        self.claims.append({"job_id": job_id, "force": force, "manual": manual})
        return {"id": job_id, "execution_id": "e1"} if self.claim else None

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
    _profile_adapters = {"worker_alpha": {"telegram": object()}}
    _profile_bot_platforms = {"worker_alpha": {"telegram"}}
    _cron_provider = None
    served: dict = {}

    def _served_profile_for_home(self, home):
        return self.served.get(str(home))


def _request(monkeypatch, *, mode="gateway", attach_only=None, authority=None, desktop_pool=False, relay=None):
    """The route's request as serve's app hands it: the relay switch, the host's attach-only rule, and
    who owns this app (a gateway-served app has a session authority). The relay is the one serve's
    lifespan starts for that switch (``start_session_relay``), unless *relay* is given."""
    monkeypatch.setattr(relay_mod, "sessions_mode", lambda: mode)
    monkeypatch.setattr(relay_mod, "attach_only_reason", lambda home=None: attach_only)
    if desktop_pool:
        monkeypatch.setenv("HERMES_DESKTOP", "1")
        monkeypatch.setenv("HERMES_DASHBOARD_SESSION_TOKEN", "t")
    else:
        for key in ("HERMES_DESKTOP", "HERMES_DASHBOARD_SESSION_TOKEN"):
            monkeypatch.delenv(key, raising=False)
    state = SimpleNamespace(session_authority=authority, gateway_runner=None, session_relay=relay)
    app = SimpleNamespace(state=state)
    if relay is None and relay_mod._relay_wanted(app):
        state.session_relay = relay_mod.SessionRelay(Path(get_hermes_home()))  # built, keeper not started
    return SimpleNamespace(app=app)


@pytest.fixture()
def in_process(monkeypatch):
    """Every in-process fire the route makes; the gateway's control socket must not be asked then."""
    fired: list[dict] = []

    def fire(profile, job_id, *, force=False):
        fired.append({"profile": profile, "job_id": job_id, "force": force})
        return True

    monkeypatch.setattr(_web_server_cron, "_fire_cron_job_for_profile", fire)
    return fired


def _trigger_through_gateway(monkeypatch, worker_home, job, scheduler, relay=None, saved_later=None):
    """The real route -> real control socket -> real ``cron-run-now`` verb in a stand-in gateway.
    ``saved_later``: ``dashboard.sessions`` as saved after serve started."""
    from gateway.control_socket import GatewayControlServer
    from gateway.cron_fire import RUN_NOW_VERB, cron_run_now_verb

    runner = _Runner()
    runner._cron_provider = scheduler
    runner.served = {str(worker_home): "worker_alpha"}
    request = _request(monkeypatch, relay=relay)
    if saved_later is not None:
        monkeypatch.setattr(relay_mod, "sessions_mode", lambda: saved_later)

    async def scenario():
        server = GatewayControlServer(
            Path(get_hermes_home()),
            verb_handlers={RUN_NOW_VERB: cron_run_now_verb(runner, asyncio.get_running_loop())})
        assert await server.start()
        try:
            return await _rt_cron.trigger_cron_job(job["id"], profile="worker_alpha", request=request)
        finally:
            await server.stop()

    return asyncio.run(scenario()), runner


def test_run_now_is_handed_to_the_gateway_and_nothing_runs_here(monkeypatch, worker_home, in_process):
    job, scheduler = _job(), _GatewayScheduler()
    answer, runner = _trigger_through_gateway(monkeypatch, worker_home, job, scheduler)

    assert in_process == []
    # Off-tick run-now, as the in-process path claims it (#104790): the slot is never stamped.
    assert scheduler.claims == [{"job_id": job["id"], "force": False, "manual": True}]
    assert scheduler.fired.wait(5)
    # The job's own profile's live bot delivers it.
    assert scheduler.fired_with == {"job": job["id"], "adapters": runner._profile_adapters["worker_alpha"]}
    # Today's answer: the refreshed job.
    assert answer["id"] == job["id"] and answer["name"] == "run-now-job"


def test_a_paused_job_is_resumed_and_claimed_atomically_by_the_gateway(monkeypatch, worker_home, in_process):
    job, scheduler = _job(paused=True), _GatewayScheduler()
    _trigger_through_gateway(monkeypatch, worker_home, job, scheduler)

    assert in_process == []
    assert scheduler.claims == [{"job_id": job["id"], "force": True, "manual": False}]


def test_a_claim_the_gateway_loses_is_the_same_409(monkeypatch, worker_home, in_process):
    job, scheduler = _job(), _GatewayScheduler(claim=False)
    with pytest.raises(HTTPException) as refused:
        _trigger_through_gateway(monkeypatch, worker_home, job, scheduler)

    assert refused.value.status_code == 409
    assert refused.value.detail == "Job is already running or was claimed by another scheduler"
    assert in_process == [] and not scheduler.fired.is_set()


def test_no_gateway_answers_503_with_the_relays_reason_and_runs_nothing(monkeypatch, worker_home, in_process):
    relay = relay_mod.SessionRelay(worker_home)
    relay._note(RELAY_REASON, "start it")
    job = _job()
    request = _request(monkeypatch, relay=relay)

    with pytest.raises(HTTPException) as refused:
        asyncio.run(_rt_cron.trigger_cron_job(job["id"], profile="worker_alpha", request=request))

    assert refused.value.status_code == 503
    # The reason ``/api/status.session_relay`` shows.
    assert relay.snapshot()["reason"] == RELAY_REASON
    assert refused.value.detail == f"gateway_unavailable: {RELAY_REASON}"
    assert in_process == []
    assert _web_server_cron._call_cron_for_profile("worker_alpha", "get_job", job["id"])["last_run_at"] is None


@pytest.mark.parametrize("case", ["legacy", "attach_only_local", "desktop_pool", "gateway_served_app", "no_request"])
def test_without_the_relay_run_now_stays_in_process(monkeypatch, worker_home, in_process, case):
    """Relay off, an attach-only host (the relay's ``local`` state: no gateway may run here, so serve is
    the home's only owner), an old Desktop's pool backend, the app the gateway serves itself, and a call
    awaited in-process: exactly today's path."""
    from gateway import control_socket

    monkeypatch.setattr(control_socket, "query_gateway_control",
                        lambda *a, **k: pytest.fail("the gateway must not be asked"))
    kwargs = {"legacy": {"mode": "legacy"}, "attach_only_local": {"attach_only": "managed_install"},
              "desktop_pool": {"desktop_pool": True}, "gateway_served_app": {"authority": object()},
              "no_request": {}}[case]
    request = None if case == "no_request" else _request(monkeypatch, **kwargs)
    job = _job()

    answer = asyncio.run(_rt_cron.trigger_cron_job(job["id"], profile="worker_alpha", request=request))

    assert in_process == [{"profile": "worker_alpha", "job_id": job["id"], "force": False}]
    assert answer["id"] == job["id"]


def test_run_now_follows_the_relay_serve_started_with_not_a_later_config_edit(monkeypatch, worker_home, in_process):
    """Review finding: ``dashboard.sessions`` is read once, when serve starts, for chats and Run now alike.
    Saved as ``legacy`` while a relaying serve runs, Run now still goes to the gateway that owns the chats."""
    job, scheduler = _job(), _GatewayScheduler()
    _trigger_through_gateway(monkeypatch, worker_home, job, scheduler, saved_later="legacy")

    assert in_process == [] and scheduler.fired.wait(5)


def test_a_serve_started_without_the_relay_keeps_run_now_after_a_config_edit(monkeypatch, worker_home, in_process):
    """The other way: saved as ``gateway`` while a serve without the relay runs, Run now stays here, where
    its chats are, instead of asking a gateway nobody keeps (a 503)."""
    from gateway import control_socket

    monkeypatch.setattr(control_socket, "query_gateway_control",
                        lambda *a, **k: pytest.fail("the gateway must not be asked"))
    request = _request(monkeypatch, mode="legacy")
    monkeypatch.setattr(relay_mod, "sessions_mode", lambda: "gateway")  # edited after startup
    job = _job()

    asyncio.run(_rt_cron.trigger_cron_job(job["id"], profile="worker_alpha", request=request))

    assert in_process == [{"profile": "worker_alpha", "job_id": job["id"], "force": False}]


def test_stop_reaches_a_run_the_gateway_owns(monkeypatch, worker_home):
    """Stop writes the execution's cancel marker in the job's own home: the run polls it there
    (``cron.cancellation.CancelRequest``) in whichever process owns it, the gateway included."""
    from cron.cancellation import CancelRequest
    from cron.executions import create_execution, mark_execution_running

    job = _job()
    with _web_server_cron._cron_store_scope(worker_home):
        execution = create_execution(job["id"], source="gateway")
        assert mark_execution_running(execution["id"]) is not None
    _request(monkeypatch)  # the relay is on: Stop needs no hand-off, the marker is the transport

    answer = asyncio.run(_rt_cron.cancel_cron_job(job["id"], profile="worker_alpha"))

    assert answer["cancelled"] is True and answer["execution_id"] == execution["id"]
    marker = worker_home / "cron" / "cancels" / f"{execution['id']}.cancel"
    assert marker.read_text(encoding="utf-8").strip() == "cancelled on request (Stop)"
    with _web_server_cron._cron_store_scope(worker_home):
        assert CancelRequest(execution["id"]).is_set()
