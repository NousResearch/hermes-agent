"""Fire-claim loss: a restart-safe worker keeps its claim across a gateway restart, and a
discarded result is visible as an incident (#136188).

``claim_job_for_fire`` stamps ``fire_claim.by`` with the dispatching gateway's ``host:pid``. The
restart-safe worker outlives that gateway by design, so once the gateway restarts,
``_claim_owner_is_dead`` would see a dead pid and let the replacement gateway re-fire the job
while the worker is still running it (the worker's result is then discarded). The adopting worker
therefore records itself in ``fire_claim.adopted_by``: liveness follows the worker, while ``by``,
the CAS token every heartbeat, fence and owner-fenced terminal write keys on, stays unchanged.
"""

from __future__ import annotations

import logging
from typing import Any

from cron.cancellation import finish_lost_execution
from cron.jobs import _hermes_now, _machine_id, _under_fire_fence, _with_job, save_jobs

logger = logging.getLogger(__name__)


def adopt_fire_claim_owner(job_id: str, *, expected_owner: str) -> bool:
    """Stamp this worker's machine id into the claim; True iff *expected_owner* still holds it.

    A claim a replacement gateway already re-took fails the CAS and is never adopted back
    (fail closed: at-most-once wins). Adoption also refreshes ``at``."""
    def apply(jobs, _i, job):
        claim = job.get("fire_claim")
        if not isinstance(claim, dict) or claim.get("by") != expected_owner:
            return False
        claim["at"] = _hermes_now().isoformat()
        claim["adopted_by"] = _machine_id()
        save_jobs(jobs)
        return True

    return _under_fire_fence(job_id, lambda: _with_job(job_id, apply, False))


def adopt_worker_fire_claim(job: dict[str, Any], execution_id: str) -> bool:
    """Carry the dispatched fire claim into this worker before any side effect.

    False (and the adopted execution closed as a claim loss) when the claim moved to another
    owner between dispatch and adoption; the worker must not run then. A job without a fire
    claim has nothing to adopt."""
    claim = job.get("fire_claim")
    gateway_owner = str(claim.get("by") or "") if isinstance(claim, dict) else ""
    if not gateway_owner or adopt_fire_claim_owner(str(job["id"]), expected_owner=gateway_owner):
        return True
    logger.error(
        "Cron external worker refused execution %s: fire claim ownership could not be "
        "adopted from %s", execution_id, gateway_owner)
    finish_lost_execution(execution_id, "Fire claim ownership lost before the worker started.")
    return False


def record_discarded_result(job: dict[str, Any], execution_id: str) -> None:
    """Close a finished run whose claim moved to another owner, so its result was thrown away.

    Lost completed work opens an incident (it auto-resolves on the next success); otherwise the
    loss shows only in the executions ledger. An operator cancel (job removed mid-run, which
    also drops the claim) is booked as ``cancelled`` and is not a loss."""
    from cron import scheduler

    error = "Fire claim ownership lost; stale result was discarded."
    record = finish_lost_execution(execution_id, error)
    if not (record and record.get("status") == "cancelled"):
        scheduler._upsert_incident_for_failure(job, error)
