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
        return _web_server_cron.CronTriggerResult(True)

    monkeypatch.setattr(_web_server_cron, "_trigger_cron_job_for_profile", fire)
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


def _ready_endpoint(home: Path, *, control_home: Path | None = None):
    from hermes_cli.gateway_runtime import GatewayEndpoint

    return GatewayEndpoint(
        profile_id=str(home),
        instance_id="inst-1",
        authority_epoch=1,
        runtime_protocol=1,
        api_origin="http://127.0.0.1:8642",
        supervisor="none",
        capabilities=frozenset({"session-authority-v1"}),
        control_home=str(control_home) if control_home is not None else None,
    )


def test_no_gateway_answers_503_with_the_relays_reason_and_runs_nothing(monkeypatch, worker_home, in_process):
    from hermes_cli.gateway_runtime import GatewayDiscovery

    relay = relay_mod.SessionRelay(worker_home)
    relay._note(RELAY_REASON, "start it")
    monkeypatch.setattr(relay_mod, "_resolve_gateway",
                        lambda home, *a, **k: GatewayDiscovery("inaccessible", reason_code="runtime_start_failed"))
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
    monkeypatch.setattr(control_socket, "query_gateway_control_checked",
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
    monkeypatch.setattr(control_socket, "query_gateway_control_checked",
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
    assert marker.read_text(encoding="utf-8-sig").strip() == "cancelled on request (Stop)"
    with _web_server_cron._cron_store_scope(worker_home):
        assert CancelRequest(execution["id"]).is_set()


def test_run_now_ensures_profile_gateway_when_not_running_and_retries(monkeypatch, worker_home, in_process):
    """When no gateway answers for the target profile, Run now ensures it via ``_resolve_gateway(..., start=True)``
    and retries ``cron-run-now`` against the newly started gateway without executing locally."""
    from gateway.control_socket import GatewayControlServer
    from gateway.cron_fire import RUN_NOW_VERB, cron_run_now_verb
    from hermes_cli.gateway_runtime import GatewayDiscovery

    job, scheduler = _job(), _GatewayScheduler()
    runner = _Runner()
    runner._cron_provider = scheduler
    runner.served = {str(worker_home): "worker_alpha"}
    request = _request(monkeypatch)
    socket_home = Path(get_hermes_home())
    resolve_calls: list[tuple[Path, bool]] = []

    async def scenario():
        loop = asyncio.get_running_loop()
        server = GatewayControlServer(
            socket_home,
            verb_handlers={RUN_NOW_VERB: cron_run_now_verb(runner, loop)})

        def ensure_and_start(home, settle_s=None, *, start=True):
            resolve_calls.append((home, start))
            assert asyncio.run_coroutine_threadsafe(server.start(), loop).result(timeout=5)
            return GatewayDiscovery("ready", _ready_endpoint(home, control_home=socket_home))

        monkeypatch.setattr(relay_mod, "_resolve_gateway", ensure_and_start)
        try:
            return await _rt_cron.trigger_cron_job(job["id"], profile="worker_alpha", request=request)
        finally:
            await server.stop()

    answer = asyncio.run(scenario())

    assert resolve_calls == [(worker_home, True)]
    assert in_process == []
    assert scheduler.claims == [{"job_id": job["id"], "force": False, "manual": True}]
    assert scheduler.fired.wait(5)
    assert answer["id"] == job["id"]


def test_run_now_already_running_gateway_skips_resolve_gateway(monkeypatch, worker_home, in_process):
    """Fast path: when the profile's gateway already answers, ``_resolve_gateway`` is never called."""
    monkeypatch.setattr(relay_mod, "_resolve_gateway",
                        lambda *a, **k: pytest.fail("already-running gateway must not call _resolve_gateway"))
    job, scheduler = _job(), _GatewayScheduler()
    answer, _runner = _trigger_through_gateway(monkeypatch, worker_home, job, scheduler)

    assert in_process == []
    assert scheduler.fired.wait(5)
    assert answer["id"] == job["id"]


@pytest.mark.parametrize("state, reason_code, expected", [
    ("inaccessible", "service_masked", "gateway_unavailable: gateway_inaccessible:service_masked"),
    ("inaccessible", "profile_runs_elsewhere", "gateway_unavailable: gateway_inaccessible:profile_runs_elsewhere"),
    ("draining", "shutdown", "gateway_unavailable: gateway_draining:shutdown"),
])
def test_run_now_resolve_gateway_failure_raises_503_with_discovery_reason(
    monkeypatch, worker_home, in_process, state, reason_code, expected,
):
    """A non-attachable verdict from ``_resolve_gateway`` surfaces its own discovery reason as 503
    (never stale relay state, and never falling back to in-process execution)."""
    from hermes_cli.gateway_runtime import GatewayDiscovery

    relay = relay_mod.SessionRelay(worker_home)
    relay._note("gateway_starting:stale", "old reason")
    monkeypatch.setattr(relay_mod, "_resolve_gateway",
                        lambda home, *a, **k: GatewayDiscovery(state, reason_code=reason_code, detail="why"))
    job = _job()
    request = _request(monkeypatch, relay=relay)

    with pytest.raises(HTTPException) as refused:
        asyncio.run(_rt_cron.trigger_cron_job(job["id"], profile="worker_alpha", request=request))

    assert refused.value.status_code == 503
    assert refused.value.detail == expected
    assert in_process == []
    assert _web_server_cron._call_cron_for_profile("worker_alpha", "get_job", job["id"])["last_run_at"] is None


def test_run_now_unanswered_after_ensure_falls_back_to_relay_reason(monkeypatch, worker_home, in_process):
    """If ``_resolve_gateway`` reports an attachable gateway but the retry still gets no answer,
    503 falls back to the relay's recorded reason without running locally."""
    from hermes_cli.gateway_runtime import GatewayDiscovery

    relay = relay_mod.SessionRelay(worker_home)
    relay._note(RELAY_REASON, "start it")
    resolve_calls: list[tuple[Path, bool]] = []

    def resolve_ready(home, settle_s=None, *, start=True):
        resolve_calls.append((home, start))
        return GatewayDiscovery("ready", _ready_endpoint(home, control_home=Path(get_hermes_home())))

    monkeypatch.setattr(relay_mod, "_resolve_gateway", resolve_ready)
    job = _job()
    request = _request(monkeypatch, relay=relay)

    with pytest.raises(HTTPException) as refused:
        asyncio.run(_rt_cron.trigger_cron_job(job["id"], profile="worker_alpha", request=request))

    assert resolve_calls == [(worker_home, True)]
    assert refused.value.status_code == 503
    assert refused.value.detail == f"gateway_unavailable: {RELAY_REASON}"
    assert in_process == []


def test_attach_only_target_profile_falls_back_locally_when_absent_without_starting(
    monkeypatch, worker_home, in_process,
):
    """Attach-only is checked on the target profile's owner home (not just the launch home):
    when absent, Run now never calls ``_resolve_gateway(..., start=True)`` and executes locally."""
    from hermes_cli.gateway_runtime import GatewayDiscovery

    job = _job()
    request = _request(monkeypatch)
    seen_homes: list[Path | None] = []
    resolve_calls: list[tuple[Path, float | None, bool]] = []

    def target_only_attach(home=None):
        seen_homes.append(home)
        return "managed_install" if home is not None and Path(home).resolve() == worker_home.resolve() else None

    def discover_absent(home, settle_s=None, *, start=True):
        assert start is False, "attach-only target profile must never be started"
        resolve_calls.append((home, settle_s, start))
        return GatewayDiscovery("absent", reason_code="attach_only_managed_install")

    monkeypatch.setattr(relay_mod, "attach_only_reason", target_only_attach)
    monkeypatch.setattr(relay_mod, "_resolve_gateway", discover_absent)

    answer = asyncio.run(_rt_cron.trigger_cron_job(job["id"], profile="worker_alpha", request=request))

    assert seen_homes == [worker_home.resolve()]
    assert resolve_calls == [(worker_home, 0.0, False)]
    assert in_process == [{"profile": "worker_alpha", "job_id": job["id"], "force": False}]
    assert answer["id"] == job["id"]


def test_attach_only_target_profile_relays_when_gateway_is_running(monkeypatch, worker_home, in_process):
    """An attach-only target profile with a running gateway still relays to that gateway (never starts one,
    never runs locally)."""
    from gateway.control_socket import GatewayControlServer
    from gateway.cron_fire import RUN_NOW_VERB, cron_run_now_verb
    from hermes_cli.gateway_runtime import GatewayDiscovery

    job, scheduler = _job(), _GatewayScheduler()
    runner = _Runner()
    runner._cron_provider = scheduler
    runner.served = {str(worker_home): "worker_alpha"}
    request = _request(monkeypatch, attach_only="managed_install")
    socket_home = Path(get_hermes_home())
    resolve_calls: list[tuple[Path, float | None, bool]] = []

    def discover_running(home, settle_s=None, *, start=True):
        assert start is False, "attach-only target profile must never be started"
        resolve_calls.append((home, settle_s, start))
        return GatewayDiscovery("ready", _ready_endpoint(home, control_home=socket_home))

    monkeypatch.setattr(relay_mod, "_resolve_gateway", discover_running)

    async def scenario():
        server = GatewayControlServer(
            socket_home,
            verb_handlers={RUN_NOW_VERB: cron_run_now_verb(runner, asyncio.get_running_loop())})
        assert await server.start()
        try:
            return await _rt_cron.trigger_cron_job(job["id"], profile="worker_alpha", request=request)
        finally:
            await server.stop()

    answer = asyncio.run(scenario())

    assert resolve_calls == [(worker_home, 0.0, False)]
    assert in_process == []
    assert scheduler.fired.wait(5)
    assert answer["id"] == job["id"]


def test_attach_only_target_profile_refuses_unusable_gateway_without_local_fallback(
    monkeypatch, worker_home, in_process,
):
    """On an attach-only target profile, a present-but-unusable gateway (not ``absent``) raises 503
    instead of falling back to local execution."""
    from hermes_cli.gateway_runtime import GatewayDiscovery

    job = _job()
    request = _request(monkeypatch, attach_only="windows_service_session")
    def discover_unusable(home, settle_s=None, *, start=True):
        assert start is False, "attach-only must pass start=False"
        return GatewayDiscovery("inaccessible", reason_code="gateway_other_session")

    monkeypatch.setattr(relay_mod, "_resolve_gateway", discover_unusable)

    with pytest.raises(HTTPException) as refused:
        asyncio.run(_rt_cron.trigger_cron_job(job["id"], profile="worker_alpha", request=request))

    assert refused.value.status_code == 503
    assert refused.value.detail == "gateway_unavailable: gateway_inaccessible:gateway_other_session"
    assert in_process == []


def test_gateway_listener_respects_standalone_named_profile_under_multiplex(tmp_path, monkeypatch):
    """Even when the default gateway multiplexes, a ``gateway.standalone: true`` named profile routes
    to its own home rather than the default root."""
    import hermes_constants
    from hermes_cli import gateway_multiplex_mode

    default_home = tmp_path / ".hermes"
    standalone_home = default_home / "profiles" / "solo"
    shared_home = default_home / "profiles" / "shared"
    for home in (default_home, standalone_home, shared_home):
        home.mkdir(parents=True, exist_ok=True)
    (standalone_home / "config.yaml").write_text("gateway:\n  standalone: true\n", encoding="utf-8")
    (shared_home / "config.yaml").write_text("model: test-model\n", encoding="utf-8")

    monkeypatch.setattr(gateway_multiplex_mode, "default_gateway_multiplexes", lambda: True)
    monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda: default_home)

    assert _web_server_cron._gateway_listener("solo", standalone_home) == (False, "solo", standalone_home)
    assert _web_server_cron._gateway_listener("shared", shared_home) == (True, "default", default_home)


@pytest.mark.parametrize("mode", ["standalone", "multiplexed"])
def test_run_now_retry_targets_resolved_control_home(monkeypatch, worker_home, in_process, mode):
    """After ``_resolve_gateway`` ensures a gateway, the retry queries the resolved endpoint's
    control home (the profile's own home for standalone, or the multiplexer root for multiplexed)."""
    from gateway import control_socket
    from hermes_cli.gateway_runtime import GatewayDiscovery

    job = _job()
    request = _request(monkeypatch)
    default_root = worker_home.parent.parent
    expected_home = worker_home.resolve() if mode == "standalone" else default_root
    control_home = None if mode == "standalone" else default_root
    queried: list[Path] = []

    def fake_query(listener_home, verb, *, params=None, timeout=None):
        queried.append(Path(listener_home))
        if len(queried) == 1:
            return None, False  # initial fast-path miss: no gateway listening
        return {"status": 202, "body": {"claimed": True, "job_id": job["id"]}}, True

    monkeypatch.setattr(control_socket, "query_gateway_control_checked", fake_query)
    monkeypatch.setattr(relay_mod, "_resolve_gateway",
                        lambda home, *a, **k: GatewayDiscovery("ready", _ready_endpoint(home, control_home=control_home)))

    answer = asyncio.run(_rt_cron.trigger_cron_job(job["id"], profile="worker_alpha", request=request))

    assert len(queried) == 2
    assert queried[1] == expected_home
    assert in_process == []
    assert answer["id"] == job["id"]


def test_attach_only_checks_resolved_owner_home_via_gateway_profile_home(monkeypatch, worker_home, in_process):
    """Overlay profiles resolve their owner home through ``gateway_profile_home(home)`` before
    checking ``attach_only_reason`` (matching ``web_server_session_relay.py``)."""
    from hermes_cli import gateway_runtime
    from hermes_cli.gateway_runtime import GatewayDiscovery

    owner_home = worker_home.parent / "real_owner"
    owner_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(gateway_runtime, "gateway_profile_home", lambda h: owner_home)
    seen_homes: list[Path | None] = []

    def owner_only_attach(home=None):
        seen_homes.append(home)
        return "managed_install" if home == owner_home else None

    monkeypatch.setattr(relay_mod, "attach_only_reason", owner_only_attach)
    monkeypatch.setattr(
        relay_mod, "_resolve_gateway",
        lambda home, settle_s=None, *, start=True: GatewayDiscovery("absent", reason_code="attach_only_managed_install")
        if start is False else pytest.fail("attach-only owner must not be started"),
    )
    job = _job()
    request = _request(monkeypatch)
    monkeypatch.setattr(relay_mod, "attach_only_reason", owner_only_attach)

    answer = asyncio.run(_rt_cron.trigger_cron_job(job["id"], profile="worker_alpha", request=request))

    assert seen_homes == [owner_home]
    assert in_process == [{"profile": "worker_alpha", "job_id": job["id"], "force": False}]
    assert answer["id"] == job["id"]


def test_named_profile_retry_miss_does_not_leak_launch_home_relay_reason(monkeypatch, worker_home, in_process):
    """When a standalone named profile's post-ensure retry gets no control-socket answer, the 503
    reports ``control_socket_no_answer`` rather than an unrelated failure recorded for ``relay.home``."""
    from hermes_cli.gateway_runtime import GatewayDiscovery

    job = _job()
    default_home = worker_home.parent.parent
    relay = relay_mod.SessionRelay(default_home)
    relay._note("gateway_inaccessible:service_masked")
    request = _request(monkeypatch)
    request.app.state.session_relay = relay
    monkeypatch.setattr(_web_server_cron, "_ask_gateway_cron_checked", lambda *a, **k: (None, False))
    monkeypatch.setattr(relay_mod, "_resolve_gateway",
                        lambda home, *a, **k: GatewayDiscovery("ready", _ready_endpoint(home)))

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(_rt_cron.trigger_cron_job(job["id"], profile="worker_alpha", request=request))

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == "gateway_unavailable: control_socket_no_answer"
    assert in_process == []


def test_run_now_timeout_after_connect_does_not_retry_or_start_gateway(monkeypatch, worker_home, in_process):
    """If the fast-path ``cron-run-now`` connects to a live gateway and then times out waiting for
    a reply, Run now must NOT call ``_resolve_gateway`` or send a second ``cron-run-now`` (which
    could run a manual job twice on one click)."""
    from gateway.control_socket import GatewayControlServer
    from gateway.cron_fire import RUN_NOW_VERB

    job = _job()
    relay = relay_mod.SessionRelay(worker_home)
    relay._note("gateway_inaccessible:stale_reason", "stale")
    request = _request(monkeypatch, relay=relay)
    received: list[dict] = []
    release_handler = threading.Event()

    def slow_run_now(params):
        received.append(dict(params))
        release_handler.wait(5)
        return {"status": 202, "body": {"claimed": True, "job_id": params.get("job_id")}}

    monkeypatch.setattr(_web_server_cron, "_FIRE_HANDOFF_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(
        relay_mod, "_resolve_gateway",
        lambda *a, **k: pytest.fail("post-connect timeout must not invoke _resolve_gateway or retry"),
    )

    async def scenario():
        server = GatewayControlServer(
            Path(get_hermes_home()),
            verb_handlers={RUN_NOW_VERB: slow_run_now},
        )
        assert await server.start()
        try:
            with pytest.raises(HTTPException) as refused:
                await _rt_cron.trigger_cron_job(job["id"], profile="worker_alpha", request=request)
            return refused.value
        finally:
            release_handler.set()
            await server.stop()

    exc = asyncio.run(scenario())

    assert exc.status_code == 503
    assert exc.detail == "gateway_unavailable: control_socket_no_answer"
    assert len(received) == 1
    assert received[0]["job_id"] == job["id"]
    assert in_process == []


class _LegacyGatewayScheduler(_GatewayScheduler):
    """A provider driven only through its own ``fire_due`` (no split fire): it reports no execution."""

    claim_fire = CronScheduler.claim_fire
    fire_claimed = CronScheduler.fire_claimed

    def fire_due(self, job_id, *, adapters=None, loop=None, force=False, manual=False):
        self.claims.append({"job_id": job_id, "force": force, "manual": manual})
        self.fired.set()
        return True


@pytest.mark.parametrize("scheduler, expected", [
    (_GatewayScheduler(), "e1"),         # the gateway's exact claim names the run
    (_LegacyGatewayScheduler(), None),   # a legacy fire_due names nothing: the field stays absent
])
def test_run_now_through_the_gateway_names_the_execution_it_claimed(
        monkeypatch, worker_home, in_process, scheduler, expected):
    answer, _runner = _trigger_through_gateway(monkeypatch, worker_home, _job(), scheduler)

    assert scheduler.fired.wait(5) and in_process == []
    assert answer.get("manual_execution_id", None) == expected
    assert ("manual_execution_id" in answer) is (expected is not None)


def test_in_process_run_now_names_the_ledger_row_of_its_own_run_not_a_scheduled_sibling(
        monkeypatch, worker_home):
    """Real store, real built-in scheduler, real script-only run, real execution ledger: the id the
    route answers is the attempt this click claimed, while a scheduled sibling's attempt is another row."""
    from cron.executions import list_executions
    from cron.scheduler_provider import effective_cron_scheduler

    (worker_home / "scripts").mkdir(exist_ok=True)
    (worker_home / "scripts" / "probe.sh").write_text("echo manual-probe\n", encoding="utf-8")
    job = _web_server_cron._call_cron_for_profile(
        "worker_alpha", "create_job", prompt=None, schedule="every 1h", name="script-job",
        script="probe.sh", no_agent=True, deliver="local")
    request = _request(monkeypatch, mode="legacy")  # no relay: Run now stays in this process

    answer = asyncio.run(_rt_cron.trigger_cron_job(job["id"], profile="worker_alpha", request=request))
    with _web_server_cron._cron_store_scope(worker_home):  # a scheduled sibling, after the click
        provider = effective_cron_scheduler()
        sibling = provider.claim_fire(job["id"])
        provider.fire_claimed(sibling)
        rows = {row["id"]: row for row in list_executions(job_id=job["id"], limit=10)}

    manual_id = answer["manual_execution_id"]
    assert set(rows) == {manual_id, sibling["execution_id"]} and manual_id != sibling["execution_id"]
    assert rows[manual_id]["status"] == "completed"


def test_in_process_run_now_history_names_its_script_run_exactly_once(monkeypatch, worker_home):
    """Real store, scheduler, script-only runs and ledger: the run history (what Desktop settles
    Run now on) names the click's execution on exactly one row, and the scheduled sibling's on
    another, even when both fires write their output doc in the same second (the later overwrites
    it). A doc row naming an execution holds that execution's own output."""
    from persistence_assembly import close_stores_under
    from cron.scheduler_provider import effective_cron_scheduler
    from tests.fixtures.storage_seed import seed_session

    counter = worker_home / "fires"
    (worker_home / "scripts").mkdir(exist_ok=True)
    (worker_home / "scripts" / "probe.sh").write_text(
        f'n=$(( $(cat "{counter}" 2>/dev/null || echo 0) + 1 )); echo "$n" > "{counter}"; echo "fire-$n"\n',
        encoding="utf-8")
    job = _web_server_cron._call_cron_for_profile(
        "worker_alpha", "create_job", prompt=None, schedule="every 1h", name="script-job",
        script="probe.sh", no_agent=True, deliver="local")
    request = _request(monkeypatch, mode="legacy")  # no relay: Run now stays in this process

    answer = asyncio.run(_rt_cron.trigger_cron_job(job["id"], profile="worker_alpha", request=request))
    with _web_server_cron._cron_store_scope(worker_home):  # a scheduled sibling, after the click
        provider = effective_cron_scheduler()
        sibling = provider.claim_fire(job["id"])
        provider.fire_claimed(sibling)
    writer = _rt_cron._open_session_db_for_profile("worker_alpha", read_only=False)
    try:  # the profile's gateway has initialized its state.db (a script-only run writes no session)
        seed_session(writer, "chat-unrelated", "cli")
    finally:
        writer.close()
    try:
        history = _rt_cron._list_cron_job_runs_sync(job["id"], profile="worker_alpha")["runs"]
    finally:
        close_stores_under(worker_home)

    own_output = {answer["manual_execution_id"]: "fire-1", sibling["execution_id"]: "fire-2"}
    named = [run for run in history if run.get("cron_execution_id")]
    assert sorted(run["cron_execution_id"] for run in named) == sorted(own_output)
    for run in named:
        assert run["source"] == "cron_output"
        if ":exec:" not in run["id"]:
            assert own_output[run["cron_execution_id"]] in (run["preview"] or "")


class _SplitFireWithOwnFireDue(_GatewayScheduler):
    """Implements the two-phase contract AND keeps a ``fire_due`` override: the gateway's
    ``cron-run-now`` splits it (``provider_supports_split_fire``), so the in-process path must too."""

    def fire_due(self, job_id, *, adapters=None, loop=None, force=False, manual=False):
        raise AssertionError("a split-fire provider is driven through claim_fire + fire_claimed")


@pytest.mark.parametrize("scheduler, expected", [
    (_SplitFireWithOwnFireDue(), "e1"),
    (_LegacyGatewayScheduler(), None),
])
def test_in_process_run_now_splits_exactly_the_providers_the_gateway_splits(
        monkeypatch, worker_home, scheduler, expected):
    from cron import scheduler_provider

    monkeypatch.setattr(scheduler_provider, "effective_cron_scheduler", lambda: scheduler)
    job = _job()
    request = _request(monkeypatch, mode="legacy")  # no relay: Run now stays in this process

    answer = asyncio.run(_rt_cron.trigger_cron_job(job["id"], profile="worker_alpha", request=request))

    assert scheduler.fired.is_set() and scheduler.claims[0]["manual"] is True
    assert answer.get("manual_execution_id", None) == expected
    # The boolean seam answers the same run as a plain bool.
    assert _web_server_cron._fire_cron_job_for_profile("worker_alpha", job["id"]) is True
