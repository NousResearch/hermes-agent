"""``cron-fire``: an external cron provider's scheduled fire, taken on the gateway control socket.

On hosted instances the scheduler service (Chronos/NAS) calls the dashboard, the instance's only
public door, and the dashboard hands the fire to THIS process, which owns the live platform adapters
delivery needs. The hand-off rides the control socket every running gateway binds (startup aborts
without it), so the user-facing API server channel is not on the path: switching it off, or leaving
it without a key, no longer stops scheduled jobs. The socket is owner-only (filesystem/pipe ACL) and
the fire token is still verified here by the active provider before anything is claimed.

Admission mirrors the api_server ``POST /api/cron/fire`` route (kept for self-hosted callers that
reach it directly): verify, drain, ESTOP, startup gate, durable claim, then run detached.
Answer: ``{"status": <http status>, "body": {...}}``, which the dashboard passes through to the caller.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from gateway.platforms.api_server_fire_startup import FIRE_STARTUP_WAIT_SECONDS, startup_verdict

logger = logging.getLogger(__name__)

FIRE_VERB = "cron-fire"
_POLL_SECONDS = 0.1


def _answer(http_status: int, **body: Any) -> dict:
    return {"status": http_status, "body": body}


def _served_scope(runner: Any, home: Optional[str]):
    """Profile scope for a fire aimed at *home* (None: this gateway's own home), or None when this
    gateway does not serve it."""
    from hermes_constants import get_routing_process_hermes_home, hermes_home_key
    if not home or hermes_home_key(Path(home)) == hermes_home_key(get_routing_process_hermes_home()):
        return contextlib.nullcontext()
    if runner._served_profile_for_home(Path(home)) is None:
        return None
    from gateway.run import _profile_runtime_scope
    return _profile_runtime_scope(Path(home))


def _wait_until_started(runner: Any, received_at: float) -> bool:
    """Whether the gateway finished starting within the fire's startup budget (and is not draining)."""
    deadline = received_at + FIRE_STARTUP_WAIT_SECONDS
    while (verdict := startup_verdict(runner)) is None and time.monotonic() < deadline:
        time.sleep(_POLL_SECONDS)
    return bool(verdict)


def _run_detached(job_id: str, fire_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
    """Run the claimed fire on its own thread under the current (profile) context, as the api_server
    route runs it on its turn executor; ``run_one_job`` registers it as running work for drains."""
    def _fire() -> None:
        try:
            fire_fn(*args, **kwargs)
        except Exception:
            logger.exception("cron fire for %s failed", job_id)

    context = contextvars.copy_context()
    threading.Thread(target=context.run, args=(_fire,), name=f"cron-fire-{job_id}", daemon=True).start()


def _admit(runner: Any, loop: Any, token: str, job_id: Any, received_at: float) -> dict:
    from cron.scheduler_provider import provider_supports_split_fire, resolve_cron_scheduler
    provider = resolve_cron_scheduler()
    try:
        claims = provider.verify_fire(token) if token else None
    except Exception:
        # Fail closed: a crashing verifier must never admit a fire.
        logger.exception("cron fire: verifier crashed; rejecting token")
        claims = None
    if claims is None:
        logger.warning("cron fire: rejected invalid token (control socket)")
        return _answer(401, error="invalid fire token")
    if startup_verdict(runner) is False:
        return _answer(503, error="Gateway is draining existing work; retry shortly.", code="gateway_draining")
    if not job_id or not isinstance(job_id, str):
        return _answer(400, error="missing job_id")
    from agent.estop import check_paused
    if check_paused("cron-webhook", logger):
        return _answer(503, error="hermes is paused (ESTOP)", job_id=job_id)
    if not _wait_until_started(runner, received_at):
        return _answer(503, error="gateway unreachable; retry", job_id=job_id)
    # Parity with the built-in ticker: E2EE / relay-fronted platforms need the LIVE adapters.
    run_kwargs = {"adapters": getattr(runner, "adapters", None) or None, "loop": loop}
    if not provider_supports_split_fire(provider):
        # A legacy single-phase provider overrides ``fire_due``; the split path would bypass it.
        _run_detached(job_id, provider.fire_due, job_id, **run_kwargs)
        return _answer(202, status="accepted", job_id=job_id)
    try:
        claimed_job = provider.claim_fire(job_id)
    except Exception:
        logger.exception("cron fire admission failed for %s", job_id)
        return _answer(503, error="cron fire admission failed", job_id=job_id)
    if claimed_job is None:
        return _answer(200, status="duplicate", job_id=job_id)
    _run_detached(job_id, provider.fire_claimed, claimed_job, **run_kwargs)
    return _answer(202, status="accepted", job_id=job_id)


def cron_fire_verb(runner: Any, loop: Any) -> Callable[[dict], dict]:
    """Control-socket ``cron-fire`` handler. Params: ``token`` (the caller's bearer token), ``job_id``,
    and ``home`` (the job's profile home; a multiplexer serves several). Runs on the socket executor
    thread, so verifying, waiting and claiming never block the gateway loop."""

    def _handler(params: dict) -> dict:
        received_at = time.monotonic()
        token = params.get("token")
        scope = _served_scope(runner, params.get("home"))
        if scope is None:
            return _answer(503, error="profile not served by this gateway; retry", job_id=params.get("job_id"))
        with scope:
            return _admit(runner, loop, token if isinstance(token, str) else "", params.get("job_id"), received_at)

    return _handler
