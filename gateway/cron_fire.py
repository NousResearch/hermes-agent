"""``cron-fire``: an external cron provider's scheduled fire, taken on the gateway control socket.

On hosted instances the scheduler service (Chronos/NAS) calls the dashboard, the instance's only
public door, and the dashboard hands the fire to THIS process, which owns the live platform adapters
delivery needs. The hand-off rides the control socket every running gateway binds (startup aborts
without it), so the user-facing API server channel is not on the path: switching it off, or leaving
it without a key, no longer stops scheduled jobs. The socket is owner-only (filesystem/pipe ACL) and
the fire token is still verified here by the active provider before anything is claimed.

Admission mirrors the api_server ``POST /api/cron/fire`` route (kept for self-hosted callers that
reach it directly): reserve drain-visible work, startup gate, verify, ESTOP, durable claim, then run
detached. The provider is the scheduler bootstrap actually started (``runner._cron_provider``): on a
multi-profile host that is the built-in ticker, which already runs the job, so the fire is answered
``gone`` (200: final for the caller, which redelivers anything else). Delivery uses the
target profile's own adapters, as the built-in ticker's does.
Answer: ``{"status": <http status>, "body": {...}}``, which the dashboard passes through to the caller.

``cron-run-now`` (``cron_run_now_verb``) takes the dashboard's manual Run now the same way, from a serve
that relays its chats here (``dashboard.sessions: gateway``).
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from gateway.platforms.api_server_fire_startup import FIRE_STARTUP_WAIT_SECONDS, startup_verdict

logger = logging.getLogger(__name__)

FIRE_VERB = "cron-fire"
RUN_NOW_VERB = "cron-run-now"
_POLL_SECONDS = 0.1


class _Admission:
    """One admitted fire. It holds the drain from admission until its run ends, except while the
    scheduler's running registry counts that run (``cron.scheduler.registration_listener``): counting
    both double-counted every admitted run in the drain and restart diagnostics (#144843). Calling it
    releases it; only the first call (any thread) spends it."""

    def __init__(self, admissions: _Admissions) -> None:
        self._admissions = admissions
        self._registered = 0  # registry entries of this run currently live (re-entrant: webhook path holds two)
        self._job_id: Optional[str] = None
        self.spent = False

    def __call__(self) -> None:
        self._admissions.settle(self, spend=True)

    def _on_registration(self, job_id: str, registered: bool) -> None:
        if self._job_id is not None and job_id == self._job_id:
            self._admissions.settle(self, delta=1 if registered else -1)

    @contextlib.contextmanager
    def tracking(self, job_id: str) -> Iterator[None]:
        """Listen, for the run of *job_id* on this thread, for its scheduler registration."""
        from cron.scheduler import registration_listener
        self._job_id = job_id
        token = registration_listener.set(self._on_registration)
        try:
            yield
        finally:
            registration_listener.reset(token)


class _Admissions:
    """Fires from admission to the end of their run. Cron's running registry only sees a fire once
    ``run_one_job`` registers it, after the durable claim (which can wait out a busy ledger), so
    without this a drain or a scale-to-zero suspend counts zero work while a fire is being claimed
    and the fire then launches into the stopping gateway. A fire the registry counts is not counted
    here; ``generation`` changes with every count change so a reader can take both as one snapshot."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._live: set = set()
        self._generation = 0

    def count(self) -> int:
        return self.snapshot()[0]

    def snapshot(self) -> tuple[int, int]:
        """``(fires not counted by the registry, generation)``. The registry counts a job ID once
        however many runs of it are registered, so only one registered fire per job is covered there."""
        with self._lock:
            registered = {a._job_id for a in self._live if a._registered}
            return len(self._live) - len(registered), self._generation

    def open(self) -> _Admission:
        admission = _Admission(self)
        with self._lock:
            self._live.add(admission)
            self._generation += 1
        return admission

    def settle(self, admission: _Admission, *, spend: bool = False, delta: int = 0) -> None:
        with self._lock:
            if admission.spent:
                return
            if spend:
                admission.spent = True
                self._live.discard(admission)
            admission._registered = max(0, admission._registered + delta)
            self._generation += 1

    @contextlib.contextmanager
    def reserve(self) -> Iterator[dict]:
        """Count one fire; the caller sets ``handoff["detached"]`` once its run thread owns ``handoff["release"]``."""
        admission = self.open()
        handoff = {"detached": False, "release": admission}
        try:
            yield handoff
        finally:
            if not handoff["detached"]:
                admission()


_ADMISSIONS = _Admissions()


def admissions_in_flight() -> int:
    """Fires admitted on this process (control socket, webhook ``cron_job`` routes) whose run has not
    finished and is not counted by the scheduler's running registry."""
    return _ADMISSIONS.count()


def with_admissions(read_runs: Callable[[], int]) -> int:
    """``read_runs()`` (a count off the scheduler's running registry) plus :func:`admissions_in_flight`,
    as one snapshot: a run registering or leaving between the two reads moves it between them, so
    the pair is retaken until no admission changed meanwhile."""
    while True:
        generation = _ADMISSIONS.snapshot()[1]
        runs = read_runs()
        admitted, after = _ADMISSIONS.snapshot()
        if after == generation:
            return runs + admitted


@contextlib.contextmanager
def admitted_run(release: Any, job_id: str) -> Iterator[None]:
    """Run thread scope for an admitted fire of *job_id*: while the scheduler registers that run its
    admission steps aside, so the run is counted once. A non-admission *release* is a no-op scope."""
    if isinstance(release, _Admission):
        with release.tracking(job_id):
            yield
    else:
        yield


def refuses_new_fires(runner: Any) -> bool:
    """The drain fence for fires taken outside the control socket: a stop or an external drain has
    begun. A restart still waiting for idle keeps admitting (it serves normally until idle)."""
    return runner is not None and any(
        getattr(runner, flag, False) is True for flag in ("_draining", "_external_drain_active"))


def hold_admission(runner: Any = None) -> Optional[Callable[[], None]]:
    """Count one fire admitted outside the control socket (a webhook ``cron_job`` delivery) from before
    its claim until its run ends (its run thread enters :func:`admitted_run`). Returns the release,
    which only its first call (any thread) spends, or None (nothing held) once *runner*'s drain fence
    is up. The count is taken before the fence is read, so a drain closing its fence after reading
    zero cannot miss a fire that passed the fence."""
    release = _ADMISSIONS.open()
    if refuses_new_fires(runner):
        release()
        return None
    return release


def _answer(http_status: int, **body: Any) -> dict:
    return {"status": http_status, "body": body}


def _served_profile(runner: Any, home: Optional[str]) -> tuple[bool, Optional[str]]:
    """``(served, profile name)`` for a fire aimed at *home*: name None for this gateway's own home
    (or no home given), served False when this gateway does not serve *home*."""
    from hermes_constants import get_routing_process_hermes_home, hermes_home_key
    if not home or hermes_home_key(Path(home)) == hermes_home_key(get_routing_process_hermes_home()):
        return True, None
    name = runner._served_profile_for_home(Path(home))
    return name is not None, name


def _wait_for_scheduler(runner: Any, received_at: float) -> Any:
    """The scheduler bootstrap started, once the gateway finished starting within the fire's startup
    budget; None when it did not (or a drain began). Bootstrap publishes it just after ``_running``."""
    deadline = received_at + FIRE_STARTUP_WAIT_SECONDS
    while True:
        verdict = startup_verdict(runner)
        provider = getattr(runner, "_cron_provider", None)
        if verdict and provider is not None:
            return provider
        if verdict is False or time.monotonic() >= deadline:
            return None
        time.sleep(_POLL_SECONDS)


def _run_detached(job_id: str, release: Callable[[], None], fire_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
    """Run the claimed fire on its own thread under the current (profile) context, as the api_server
    route runs it on its turn executor; *release* ends the fire's admission once the run returns."""
    def _fire() -> None:
        try:
            with admitted_run(release, job_id):
                fire_fn(*args, **kwargs)
        except Exception:
            logger.exception("cron fire for %s failed", job_id)
        finally:
            release()

    context = contextvars.copy_context()
    threading.Thread(target=context.run, args=(_fire,), name=f"cron-fire-{job_id}", daemon=True).start()


def _delivery_adapters(runner: Any, profile: Optional[str]) -> Any:
    from cron.scheduler_provider import profile_delivery_adapters
    return profile_delivery_adapters(
        profile, adapters=getattr(runner, "adapters", None) or None,
        default_profile=getattr(runner, "_primary_profile_name", None),
        profile_adapters=getattr(runner, "_profile_adapters", None),
        profile_bot_platforms=getattr(runner, "_profile_bot_platforms", None))


def _admit(runner: Any, loop: Any, params: dict, profile: Optional[str], received_at: float) -> dict:
    from cron.scheduler_provider import InProcessCronScheduler, provider_claim_fire_kwargs, provider_supports_split_fire
    job_id, token = params.get("job_id"), params.get("token")
    from gateway.run_sessions_only import SESSIONS_ONLY_FIRE_ERROR, runner_sessions_only
    if runner_sessions_only(runner):  # scheduled fires belong to the full gateway; manual Run now stays
        logger.info("cron fire for %s refused: this gateway serves sessions only", job_id)
        return _answer(409, error=SESSIONS_ONLY_FIRE_ERROR, job_id=job_id)
    with _ADMISSIONS.reserve() as handoff:
        provider = _wait_for_scheduler(runner, received_at)
        if provider is None:
            return _answer(503, error="gateway unreachable; retry", job_id=job_id)
        if isinstance(provider, InProcessCronScheduler):
            logger.info("cron fire for %s answered gone: scheduler %s takes no external fires", job_id, provider.name)
            return _answer(200, status="gone", job_id=job_id)
        try:
            claims = provider.verify_fire(token) if isinstance(token, str) and token else None
        except Exception:
            # Fail closed: a crashing verifier must never admit a fire.
            logger.exception("cron fire: verifier crashed; rejecting token")
            claims = None
        if claims is None:
            logger.warning("cron fire: rejected invalid token (control socket, scheduler %s)", provider.name)
            return _answer(401, error="invalid fire token")
        if not job_id or not isinstance(job_id, str):
            return _answer(400, error="missing job_id")
        from agent.estop import check_paused
        if check_paused("cron-webhook", logger):
            return _answer(503, error="hermes is paused (ESTOP)", job_id=job_id)
        # Parity with the built-in ticker: E2EE / relay-fronted platforms need the LIVE adapters.
        run_kwargs = {"adapters": _delivery_adapters(runner, profile), "loop": loop}
        if not provider_supports_split_fire(provider):
            # A legacy single-phase provider overrides ``fire_due``; the split path would bypass it.
            _run_detached(job_id, handoff["release"], provider.fire_due, job_id, **run_kwargs)
            handoff["detached"] = True
            return _answer(202, status="accepted", job_id=job_id)
        try:
            claimed_job = provider.claim_fire(
                job_id, **provider_claim_fire_kwargs(provider, occurrence=params.get("fire_at")))
        except Exception:
            logger.exception("cron fire admission failed for %s", job_id)
            return _answer(503, error="cron fire admission failed", job_id=job_id)
        if claimed_job is None:
            return _answer(200, status="duplicate", job_id=job_id)
        _run_detached(job_id, handoff["release"], provider.fire_claimed, claimed_job, **run_kwargs)
        handoff["detached"] = True
        return _answer(202, status="accepted", job_id=job_id)


def _profile_verb(runner: Any, loop: Any, admit: Callable[..., dict]) -> Callable[[dict], dict]:
    """A control-socket handler running *admit* in the scope of the job's profile ``home`` param."""

    def _handler(params: dict) -> dict:
        received_at = time.monotonic()
        served, profile = _served_profile(runner, params.get("home"))
        if not served:
            return _answer(503, error="profile not served by this gateway; retry", job_id=params.get("job_id"))
        if profile is None:
            return admit(runner, loop, params, None, received_at)
        from gateway.run import _profile_runtime_scope
        with _profile_runtime_scope(Path(params["home"])):
            return admit(runner, loop, params, profile, received_at)

    return _handler


def cron_fire_verb(runner: Any, loop: Any) -> Callable[[dict], dict]:
    """Control-socket ``cron-fire`` handler. Params: ``token`` (the caller's bearer token), ``job_id``,
    ``fire_at`` (the slot the caller armed, so a redelivery of a slot already run loses) and ``home``
    (the job's profile home; a multiplexer serves several). Runs on the socket executor thread, so
    verifying, waiting and claiming never block the gateway loop."""
    return _profile_verb(runner, loop, _admit)


def _run_now(runner: Any, loop: Any, params: dict, profile: Optional[str], received_at: float) -> dict:
    """The dashboard's Run now, claimed with the in-process path's own keywords
    (``hermes_cli.web_server_cron._fire_cron_job_for_profile``) and run detached like a fire."""
    from cron.scheduler_provider import (provider_fire_due_accepts, provider_supports_force_fire,
                                         provider_supports_split_fire)
    job_id, force = params.get("job_id"), params.get("force") is True
    if not job_id or not isinstance(job_id, str):
        return _answer(400, error="missing job_id")
    with _ADMISSIONS.reserve() as handoff:
        provider = _wait_for_scheduler(runner, received_at)
        if provider is None:
            return _answer(503, error="gateway unreachable; retry", job_id=job_id)
        if force and not provider_supports_force_fire(provider):
            return _answer(409, error=f"Cron provider '{getattr(provider, 'name', 'custom')}' "
                                      "does not support atomic forced firing of paused jobs")
        # Off-tick: never stamp next_run_at as the occurrence (#104790).
        claim = {"force": True} if force else {"manual": True} if provider_fire_due_accepts(provider, "manual") else {}
        run_kwargs = {"adapters": _delivery_adapters(runner, profile), "loop": loop}
        if not provider_supports_split_fire(provider):
            _run_detached(job_id, handoff["release"], provider.fire_due, job_id, **claim, **run_kwargs)
            handoff["detached"] = True
            return _answer(202, claimed=True, job_id=job_id)
        try:
            claimed_job = provider.claim_fire(job_id, **claim)
        except Exception:
            logger.exception("cron run-now admission failed for %s", job_id)
            return _answer(503, error="cron run admission failed", job_id=job_id)
        if claimed_job is None:
            return _answer(200, claimed=False, job_id=job_id)
        _run_detached(job_id, handoff["release"], provider.fire_claimed, claimed_job, **run_kwargs)
        handoff["detached"] = True
        return _answer(202, claimed=True, job_id=job_id)


def cron_run_now_verb(runner: Any, loop: Any) -> Callable[[dict], dict]:
    """Control-socket ``cron-run-now`` handler: the dashboard's manual Run now from a standalone serve
    whose chats the session relay hands to this gateway (``dashboard.sessions: gateway``), so the run
    and its delivery live here, with the live adapters. Owner-only like the socket's other private
    verbs; no fire token, since no external scheduler is calling. Params: ``job_id``, ``home`` (the
    job's profile home) and ``force`` (a paused job: resume and claim atomically). Answers once the
    claim is decided: ``claimed`` true (202) or false (200, another scheduler holds it)."""
    return _profile_verb(runner, loop, _run_now)
