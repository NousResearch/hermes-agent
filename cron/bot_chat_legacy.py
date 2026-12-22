"""``cron/bot_chat_pending``: Bot Chat outputs whose target owner was not running yet.

``defer`` parks one (a target whose gateway is down or still starting, or that refused the send
for its own state: ``bots.failure_reasons.OWNER_STATE_REFUSALS``), and
the retired CLI lane left records of the same shape behind. Each still-``queued`` record is handed,
under its own id, to the target profile's live owner through the canonical
``bots.live_delivery.deliver_to_live_owner`` door (idempotent per id). Records are
never deleted: they keep their final status as evidence, exactly as the old drain did.
A ``claimed`` record was an uncertain CLI turn and is never resent.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from time import time as _now
from hermes_dir_acl import make_user_dir

from hermes_constants import get_hermes_home
from utils import atomic_json_write

logger = logging.getLogger(__name__)
_warned: set[Path] = set()


def defer(key: str, job: dict, content: str, home: Path, *, for_failure: bool) -> None:
    """Park one never-admitted output under its delivery id; a later tick hands it to the owner."""
    import time
    root = get_hermes_home().resolve() / "cron" / "bot_chat_pending"
    make_user_dir(root, parents=True, exist_ok=True, mode=0o700)
    path = root / f"{key}.json"
    if not path.exists():  # an existing record (queued or already transferred) keeps its status
        atomic_json_write(path, dict(
            id=key, status="queued", job={k: job[k] for k in ("id", "name", "execution_id") if k in job}, content=content,
            home=str(home), for_failure=for_failure, sequence=time.time_ns()), fsync_dir=True, mode=0o600)


def _records(root: Path, statuses: tuple[str, ...]) -> list[tuple[Path, dict]]:
    found = []
    for path in root.glob("*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(record, dict):
                raise ValueError(f"expected a JSON object, got {type(record).__name__}")
        except (OSError, ValueError) as exc:
            if path not in _warned:
                _warned.add(path)
                logger.error("Unreadable legacy Bot Chat pending record %s kept as evidence: %s", path, exc)
            continue
        if record.get("status") in statuses:
            found.append((path, record))
    return sorted(found, key=lambda item: (item[1].get("sequence", 0), item[0].name))


def parked_outcome(execution_id: str) -> tuple[str, str | None] | None:
    """An accepted queue row is not a delivery while parked or after a final refusal."""
    root = get_hermes_home().resolve() / "cron" / "bot_chat_pending"
    failure = None
    for _, record in _records(root, ("queued", "failed", "ambiguous", "claimed")):
        job = record.get("job")
        if isinstance(job, dict) and job.get("execution_id") == execution_id:
            if record["status"] == "queued":
                return "queued", None
            # Like an unknown queue send, an uncertain legacy hand-off is
            # never replayed and cannot inherit the queue's delivery ACK.
            failure = ("failed", str(record.get("error") or "Bot Chat delivery failed"))
    return failure


def _retry(record: dict, exc: Exception) -> None:
    """Only a definite rejection spends budget. Persist backoff separately."""
    from hermes_cli.gateway_client import GatewayRPCError

    if isinstance(exc, GatewayRPCError) and exc.data.get("admitted") is not True:
        reason = str(exc)
        # A suspended route also returns not_found. Only the authority can
        # confirm the target row is gone or the pinned session was reset.
        if reason in ("admission_conflict", "not_found") and exc.data.get("field") == "session_id":
            reason = exc.data.get("detail")
        if reason in ("permission_denied", "invalid_params", "profile_mismatch",
                      "session_missing", "session_reset", "session_ended"):
            record["refusals"] = record.get("refusals", 0) + 1
            if record["refusals"] >= 3:
                record.update(status="failed", error=f"Bot Chat delivery refused: {reason}")
                return
    # Allow one retry on the next tick, then space repeated failures up to 15 minutes.
    record["delay"] = min(900, max(30, record.get("delay", 0) * 2))
    if record["delay"] > 30:
        record["retry_at"] = _now() + record["delay"]


def deferrable_failure(exc: Exception) -> str | None:
    """Why a failed ``bot_relay.deliver`` admitted nothing a same-id resend cannot finish, or None.

    An owner-state refusal (``OWNER_STATE_REFUSALS``: a drain for restart or update, a full FIFO,
    compression busy, a live CLI holding the chat, ...) leaves the id resendable on the authority,
    and a ``PreDialError`` never reached it. The door is idempotent per id, so the defer lane's
    later resend admits at most once (#141890). A failure after the dial and every other refusal
    keep the unverified outcome."""
    from hermes_cli.gateway_client import GatewayRPCError
    from bots.failure_reasons import OWNER_STATE_REFUSALS
    from bots.live_delivery import PreDialError
    if isinstance(exc, PreDialError):
        return "target authority unreachable before the send"
    if isinstance(exc, GatewayRPCError) and str(exc) in OWNER_STATE_REFUSALS:
        return f"target owner busy ({exc})"
    return None


def park(job: dict, key: str, content: str, home: Path, target: str, *, for_failure: bool, why: str) -> str:
    """Park a never-admitted output under its delivery id; a later tick admits it (``drain_legacy_pending``)."""
    defer(key, job, content, home, for_failure=for_failure)
    job.setdefault("_bot_chat_delivery_receipts", {})[target] = {"status": "queued", "delivery_id": key}
    return f"{target} queued (receipt {key}): {why}; admitted once it clears"


def _malformed(record: dict) -> str:
    """Why *record* can never be handed off (empty when its required fields are usable)."""
    missing = [key for key in ("id", "home", "content")
               if not isinstance(record.get(key), str) or not record.get(key)]
    if missing:
        return f"malformed legacy bot-chat record (missing {', '.join(missing)}); not delivered"
    if not isinstance(record.get("job") or {}, dict):
        return "malformed legacy bot-chat record (job is not an object); not delivered"
    return ""


def _dispose(path: Path, record: dict, adapters=None, loop=None) -> bool:
    """Decide one queued record in place; False leaves it queued for a later tick. *adapters*/*loop*:
    the tick's live delivery context, for a reroute (``_reroute``)."""
    from cron.scheduler_delivery import BOT_CHAT_POLICY_PLATFORM, bot_chat_message
    from gateway.warning_notifications import warning_notifications_enabled
    from hermes_cli.config_effective import load_user_config_effective
    from bots.live_delivery import find_canonical_live_owner
    from cron.inbox_messages import deliver_routine_result

    if reason := _malformed(record):
        job = record.get("job")
        tracked = isinstance(job, dict) and job.get("execution_id")
        record.update(status="failed" if tracked else "ambiguous", error=reason)
        return True
    home = Path(record["home"]).resolve()
    for_failure = bool(record.get("for_failure"))
    if not (home / "state.db").is_file():
        # No send attempted: an inaccessible store is not evidence of a
        # missing session. Retry discovery next tick without spending budget.
        return False
    if for_failure and not warning_notifications_enabled(
            BOT_CHAT_POLICY_PLATFORM, load_user_config_effective(home / "config.yaml")):
        record.update(status="suppressed", error=None)
    else:
        try:
            owner = find_canonical_live_owner(home)
        except ValueError:
            return False  # Owner not ready: discovery uncertainty is not a disposition.
        if owner is None:
            return False
        if (record.get("job") or {}).get("execution_id") and _bot_chat_gone(home, record["id"]):
            return _reroute(path, record, for_failure, adapters, loop)
        try:
            # The same door as the first attempt (``scheduler_delivery``), so a recovered result is
            # indexed for the Inbox exactly as an immediate one: once, under its delivery id.
            receipt = deliver_routine_result(
                home, owner, bot_chat_message(record.get("job") or {}, record["content"]), record.get("job") or {},
                delivery_id=record["id"], **({"notification_category": "diagnostic"} if for_failure else {}))
        except Exception as exc:
            # The door is idempotent per id (a replay returns the existing receipt), so the
            # record stays queued for the next tick; log loudly once, quietly after.
            logger.log(logging.DEBUG if path in _warned else logging.WARNING,
                       "Legacy Bot Chat pending record %s not handed off yet: %s", path, exc, exc_info=True)
            _warned.add(path)
            _retry(record, exc)
            return True
        # A same-id replay also returns a terminal refusal receipt. Only an
        # admission is a delivery, even when the queue hand-off succeeded.
        record["receipt_status"] = receipt.get("status")
        # Pre-ledger records have only a queue hand-off to track, not an
        # execution to book as delivered. A legacy queue ACK suffices there.
        legacy_ack = not (record.get("job") or {}).get("execution_id") and receipt.get("status") == "queued"
        if receipt.get("admission_id") or legacy_ack:
            record.update(status="transferred", error=None, admission_id=receipt.get("admission_id"))
        else:
            reason = receipt.get("reason") or receipt.get("error") or "no admission"
            record.update(status="failed", error=f"Bot Chat delivery refused: {reason}")
    return True


def _bot_chat_gone(home: Path, key: str) -> bool:
    """The target profile has no Bot Chat now (deleted or renamed while this result was parked) and
    the door holds no receipt for this id. A routine never creates a Bot Chat (``cron.bot_chat_fallback``);
    an id the door already admitted or refused still replays through it."""
    from bots.live_delivery import _bot_chat_tip, read_delivery_result

    return not _bot_chat_tip(home) and read_delivery_result(home, key) is None


def _reroute(path: Path, record: dict, for_failure: bool, adapters=None, loop=None) -> bool:
    """Deliver a parked routine result whose Bot Chat is gone where the scheduler sends a fire that finds
    none (``cron.bot_chat_fallback.fallback_deliver``), resolved in the job's own profile for this fire's
    execution: its run session in the Inbox, its creating chat, or the home channel. It stays queued, backed off,
    only when this attempt provably sent nothing (``SEND_PROOF``); a send that may have landed is kept
    as ``ambiguous`` and never repeated. Sent with the tick's live *adapters*/*loop*, as the fire itself
    would be: a relay-served or E2EE home channel has no standalone transport."""
    from cron.bot_chat_fallback import fallback_deliver
    from cron.jobs import get_job
    from cron.scheduler_delivery import _deliver_result, _resolve_single_delivery_target
    from cron.scheduler_delivery_standalone import SEND_PROOF, UNCERTAIN, UNSENT

    parked = record["job"]
    job = get_job(parked["id"]) if parked.get("id") else None
    if job is None:
        record.update(status="failed", error="its Bot Chat is gone and the routine no longer exists")
        return True
    job = {**job, "execution_id": parked["execution_id"]}
    deliver = fallback_deliver(job, _resolve_single_delivery_target)
    job.update(deliver=deliver, **({"failure_deliver": deliver} if for_failure else {}))
    logger.warning("Job '%s': its Bot Chat is gone (a routine never creates one); delivering the parked "
                   "result to '%s' instead", job.get("id"), deliver)
    # Unlike the Bot Chat door, this destination cannot deduplicate by id. If the process
    # stops or the final write fails, the next drain must not resend a possibly delivered post.
    atomic_json_write(path, dict(record, status="ambiguous", rerouted_to=deliver,
                                 error="may have been delivered, interrupted during reroute"),
                      fsync_dir=True, mode=0o600)
    try:
        error = _deliver_result(job, record["content"], adapters, loop, for_failure=for_failure)
    except Exception as exc:
        if job.get(SEND_PROOF) == UNSENT:
            _retry(record, exc)
            return True
        logger.warning("Job '%s': rerouted send broke off", job.get("id"), exc_info=True)
        error = f"delivery to {deliver} broke off: {exc}"
    # Not the job's ``last_delivery_reached_none``: that also covers a send whose answer was lost, and
    # the stored copy may be an earlier attempt's.
    proof = job.get(SEND_PROOF)
    if error and proof == UNSENT:
        _retry(record, RuntimeError(error))
        return True
    if error and proof == UNCERTAIN:
        record.update(status="ambiguous", error=f"may have been delivered, not sent again: {error}",
                      rerouted_to=deliver)
        return True
    record.update(status="rerouted", error=error, rerouted_to=deliver)
    return True


def _settle_parked(record: dict, job: dict) -> None:
    from cron.delivery_outcome import record_delivery_result, settle_quietly
    from cron.jobs import get_job

    execution_id = job["execution_id"]
    settle_quietly(job.get("id"), execution_id)
    if record.get("for_failure") or record["status"] == "suppressed" or not job.get("id"):
        return
    # The parked record only keeps identity, not notification routing.
    try:
        full_job = get_job(job["id"])
        if full_job is not None:
            record_delivery_result(full_job, execution_id, record.get("error"),
                                   uncertain=record["status"] == "ambiguous")
    except Exception:
        logger.warning("Cron delivery %s: incident update failed", execution_id, exc_info=True)


def drain_legacy_pending(adapters=None, loop=None) -> None:
    """Admit queued legacy records to their live owner; an absent owner leaves them for a later tick.
    *adapters*/*loop*: the gateway tick's live delivery context (None off the gateway), handed to a
    reroute so a gateway-served fallback target is reached instead of retried forever.

    Each record is isolated: a malformed one is kept as ``ambiguous`` evidence and an
    interrupted reroute stays ambiguous, so one bad file never stops cron.
    """
    root = get_hermes_home().resolve() / "cron" / "bot_chat_pending"
    if not root.is_dir():
        return
    for path, record in _records(root, ("queued",)):
        try:
            if record.get("retry_at", 0) > _now() or not _dispose(path, record, adapters, loop):
                continue
            atomic_json_write(path, record, fsync_dir=True, mode=0o600)
        except Exception as exc:
            logger.log(logging.DEBUG if path in _warned else logging.WARNING,
                       "Legacy Bot Chat pending record %s could not be finalized: %s", path, exc, exc_info=True)
            _warned.add(path)
            continue
        if record["status"] == "queued":
            continue
        logger.info("Legacy Bot Chat pending record %s -> %s", path.name, record["status"])
        job = record.get("job") or {}
        if record["status"] in ("transferred", "rerouted", "suppressed", "failed", "ambiguous") and job.get("execution_id"):
            # The run was held at ``delivery_queued`` while parked; the hand-off is its outcome.
            _settle_parked(record, job)
