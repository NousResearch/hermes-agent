"""Chronos — NAS-mediated managed cron provider (scale-to-zero).

With one profile, asks NAS to arm one external one-shot per job at its next-fire time.
NAS calls back ``/api/cron/fire`` and the job re-arms after running. start() never blocks or
spawns a periodic wake; reconcile runs only on a warm process (start / on_jobs_changed / fire).
With multiple profiles, the built-in ticker runs the jobs. Before suspend the gateway can
ask Chronos to register one host wake. See CronScheduler.register_ticker_wake.
Holds no scheduler credentials — speaks only to NAS ``agent-cron`` endpoints with the Nous token.
Inert unless ``cron.provider: chronos``. Wire contract: ``apps/docs/content/en/developer-guide/chronos-managed-cron-contract.md``.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict
from uuid import uuid4

from cron.scheduler_provider import CronScheduler

from ._nas_client import NasCronClientError

logger = logging.getLogger("cron.chronos")


_root_refusal_logged = False


def _cfg(key: str) -> Any:
    """Read ``cron.chronos.<key>`` from the ROOT config (no network; see ``settings.py``).

    A refused root read (a managed worker serving a named profile) is a real misconfiguration,
    not an absent key: it is logged once per process before the caller falls back to the ticker.
    """
    global _root_refusal_logged
    from hermes_cli.config_effective import RootConfigUnavailable

    from .settings import chronos_settings
    try:
        return chronos_settings().get(key) or ""
    except RootConfigUnavailable as exc:
        if not _root_refusal_logged:
            _root_refusal_logged = True
            logger.warning("Chronos cannot read the root config (%s); the built-in ticker fires jobs instead", exc)
        return ""
    except Exception:
        return ""


class ChronosCronScheduler(CronScheduler):
    """NAS-mediated external cron provider."""

    def __init__(self) -> None:
        # Best-effort job_id -> fire_at cache; a cold process simply re-arms (idempotent).
        self._armed: dict[str, str] = {}
        self._lock = threading.Lock()
        self._wake_request: tuple[tuple[str, str], str] | None = None
        self._client = None  # lazily constructed (no network in is_available)
        # Set when NAS answered 403 invalid_client: the Nous token in auth.json is not this
        # instance's provisioned identity, so every arm would fail the same way for the life of
        # the process. Once set, NAS is left alone and the built-in ticker fires jobs (#97494).
        self._identity_rejected = False
        self._stop_event = None
        self._ticker_kwargs: dict[str, Any] = {}

    @property
    def name(self) -> str:
        return "chronos"

    def is_available(self) -> bool:
        """Config presence only — NO network: portal URL, publicly reachable callback URL and a
        Nous login; otherwise the resolver falls back to the built-in ticker."""
        if not (_cfg("portal_url") and _cfg("callback_url")):
            return False
        # Stored-token presence only (no refresh); refresh-aware token resolved at provision time.
        try:
            from hermes_cli.auth import get_provider_auth_state
            return bool((get_provider_auth_state("nous") or {}).get("access_token"))
        except Exception:
            return False

    def verify_fire(self, token: str) -> dict[str, Any] | None:
        """The NAS-minted fire JWT checked against this agent's ``cron.chronos`` settings: the same
        verifier and inputs the dashboard and api_server fire routes use."""
        from .verify import fire_verification_settings, get_fire_verifier
        return get_fire_verifier()(token=token, **fire_verification_settings())

    def _get_client(self):
        if self._client is None:
            from ._nas_client import NasCronClient
            portal_url = _cfg("portal_url")
            if not isinstance(portal_url, str) or not portal_url.strip():
                raise NasCronClientError("Chronos portal URL unavailable")
            self._client = NasCronClient(portal_url.strip())
        return self._client

    def _reconcile_logged(self, log, what: str) -> None:
        try:
            self.reconcile()
        except Exception as e:
            log("Chronos %s reconcile failed: %s", what, e)

    def start(self, stop_event, *, adapters=None, loop=None, interval=60):
        """Arm all enabled jobs via NAS, then RETURN — no loop, no periodic wake (scale-to-zero)."""
        # Kept so a later identity rejection (boot or mid-life re-arm) can hand this process's
        # fires to the built-in ticker with the gateway's own adapters/loop.
        self._ticker_kwargs = {"adapters": adapters, "loop": loop, "interval": interval}
        self._stop_event = stop_event
        # A new lifecycle can't prove what an interrupted process did: classify unknown, never requeue.
        self.recover_interrupted()
        self._reconcile_logged(logger.warning, "start()")

    def stop(self) -> None:
        pass

    def on_jobs_changed(self) -> None:
        if not self._identity_rejected:
            self._reconcile_logged(logger.debug, "on_jobs_changed")

    @property
    def supports_ticker_wake(self) -> bool:
        return True

    def register_ticker_wake(self, fire_at: str) -> bool:
        """Use the instance registry only as an alarm. Never cache it as an armed job."""
        if self._identity_rejected:
            return False
        callback_url = _cfg("callback_url")
        if not isinstance(callback_url, str) or not callback_url.strip():
            return False
        callback_url = callback_url.strip()
        # A receipt for the same time at a previous address cannot confirm this wake.
        # A -> B -> A must also replace B even when NAS retains the first A receipt.
        target = (fire_at, callback_url)
        with self._lock:
            if self._wake_request is None or self._wake_request[0] != target:
                self._wake_request = (target, f"{self.TICKER_WAKE_ID}:{uuid4().hex}")
            _, key = self._wake_request
        try:
            reply = self._get_client().provision(
                job_id=self.TICKER_WAKE_ID, fire_at=fire_at, dedup_key=key,
                agent_callback_url=callback_url)
        except NasCronClientError as exc:
            if not exc.identity_rejected:
                raise
            self._note_identity_rejected(ticker_running=True)
            return False
        schedule_id = reply.get("schedule_id") if isinstance(reply, dict) else None
        return isinstance(schedule_id, str) and bool(schedule_id.strip())

    def unregister_ticker_wake(self) -> None:
        with self._lock:
            self._wake_request = None
        self._get_client().cancel(job_id=self.TICKER_WAKE_ID)

    def register_job(self, job: dict[str, Any]) -> None:
        """Arm the first one-shot for a new job; may raise so creation can report it."""
        try:
            self._arm_one_shot(job)
        except NasCronClientError as e:
            if not e.identity_rejected:
                raise
            self._note_identity_rejected()  # the job is stored; the ticker fires it

    def _arm_one_shot(self, job: dict[str, Any]) -> None:
        """Arm one one-shot at next_run_at (agent computes the time; NAS executes).
        dedup_key=(job_id, fire_at) makes re-arming the same fire a no-op."""
        if self._identity_rejected:
            return  # the built-in ticker owns this process's fires; NAS would 403 again
        job_id = job["id"]
        if job_id == self.TICKER_WAKE_ID:
            raise ValueError("reserved scheduler wake ID")
        fire_at = job.get("next_run_at")
        if not fire_at:
            return
        self._get_client().provision(
            job_id=job_id, fire_at=fire_at, dedup_key=f"{job_id}:{fire_at}",
            agent_callback_url=str(_cfg("callback_url")))
        with self._lock:
            self._armed[job_id] = fire_at

    def _note_identity_rejected(self, *, ticker_running: bool = False) -> None:
        """403 invalid_client is deterministic: NAS maps the bearer to a provisioned instance via an
        ``agent:*`` client or the hosted bootstrap session, and a plain ``hermes auth`` login is
        neither — re-logging in cannot fix it, which is what users try first (#97494). Without
        NAS the jobs have no trigger at all (the misfire sweep runs them ``misfire_grace_minutes``
        late), so the built-in ticker takes over this process's fires."""
        with self._lock:
            if self._identity_rejected:
                return
            self._identity_rejected = True
        logger.warning(
            "Chronos: NAS rejected this agent's Nous credential for agent-cron (403 invalid_client). "
            "The Nous token in auth.json is not this instance's provisioned identity (an agent:* client "
            "or the hosted bootstrap session), so no job can be armed. A normal `hermes auth` re-login "
            "cannot fix this; the hosted credential has to be restored from the Nous Portal. %s",
            "The local ticker keeps the instance awake while jobs are pending." if ticker_running else
            "Falling back to the built-in cron ticker for this process so scheduled jobs keep firing on time.")
        if ticker_running or self._stop_event is None:
            return  # start() never ran (e.g. a CLI `hermes cron add`); nothing to tick here
        from agent.memory_provider import spawn_context_thread
        from cron.scheduler_provider import InProcessCronScheduler
        spawn_context_thread(
            InProcessCronScheduler().start, name="cron-scheduler-chronos-fallback",
            args=(self._stop_event,), kwargs=self._ticker_kwargs).start()

    def _arm_logged(self, job: dict[str, Any], what: str) -> None:
        """Best-effort arm: log a warning instead of raising (reconcile/fire must not die)."""
        try:
            self._arm_one_shot(job)
        except Exception as e:
            if isinstance(e, NasCronClientError) and e.identity_rejected:
                self._note_identity_rejected()
                return
            logger.warning("Chronos failed to %s: %s", what, e)

    def unregister_job(self, job_id: str) -> None:
        if job_id == self.TICKER_WAKE_ID:
            return
        try:
            self._get_client().cancel(job_id=job_id)
        finally:
            with self._lock:
                self._armed.pop(job_id, None)

    def _list_armed(self) -> dict[str, str]:
        """Armed one-shots (job_id -> fire_at): in-memory map when warm, else ask NAS ({} on
        failure — reconcile then re-arms idempotently)."""
        with self._lock:
            if self._armed:
                return dict(self._armed)
        try:
            observed = {item["job_id"]: item.get("fire_at", "")
                        for item in self._get_client().list_armed()
                        if item.get("job_id") and item["job_id"] != self.TICKER_WAKE_ID}
            with self._lock:
                self._armed.update(observed)
            return observed
        except Exception as e:
            logger.debug("Chronos _list_armed failed (will re-arm idempotently): %s", e)
            return {}

    def reconcile(self) -> None:
        """Converge NAS one-shots toward jobs.json: arm missing/changed, cancel orphans."""
        from cron.jobs import get_job, load_jobs
        desired: dict[str, str] = {
            j["id"]: j["next_run_at"] for j in load_jobs()
            if j.get("enabled") and j.get("next_run_at") and j.get("state") != "paused"}
        observed = self._list_armed()
        for job_id, fire_at in desired.items():
            if observed.get(job_id) != fire_at and (job := get_job(job_id)):
                self._arm_logged(job, f"arm job {job_id}")
        for job_id in observed.keys() - desired.keys():
            try:
                self.unregister_job(job_id)
            except Exception as e:
                logger.warning("Chronos failed to cancel orphan %s: %s", job_id, e)

    # No ``fire_due`` override on purpose: ``provider_supports_split_fire`` treats ANY override as
    # the legacy single-phase signal, opting Chronos out of claim admission and cancel-aware drain.

    def fire_claimed(
        self, claimed_job: dict, *, adapters: Any = None, loop: Any = None, cancel_event: Any = None
    ) -> bool:
        ran = super().fire_claimed(claimed_job, adapters=adapters, loop=loop, cancel_event=cancel_event)
        if ran:
            from cron.jobs import get_job
            job_id = claimed_job["id"]
            job = get_job(job_id)
            if job and job.get("enabled") and job.get("next_run_at"):
                self._arm_logged(job, f"re-arm job {job_id} after fire")
        return ran


def register(ctx) -> None:
    """Plugin entrypoint — plugins/cron_providers discovery collects the provider here."""
    ctx.register_cron_scheduler(ChronosCronScheduler())
