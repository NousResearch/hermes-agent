"""Adaptive monitor cadence and authored-slot skipping."""

from datetime import UTC, datetime, time, timedelta
import logging

from cron.jobs_time import zone_for_job

logger = logging.getLogger(__name__)

CAP_FIELD = "monitor_backoff_max_minutes"
DEFINITION_FIELDS = (
    CAP_FIELD, "schedule", "timezone", "monitor_script", "monitor_url", "workdir", "interpreter",
)
_STATE_FIELDS = ("backoff_day", "backoff_minutes", "hold_until")


def normalize_cap(value: object) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, str) and value.strip().isascii() and value.strip().isdecimal():
        value = int(value)
    if type(value) is not int or value <= 0:
        raise ValueError(f"{CAP_FIELD} must be a positive integer number of minutes.")
    return value


def enabled(job: dict) -> bool:
    cap = job.get(CAP_FIELD)
    return (
        type(cap) is int and cap > 0
        and (job.get("schedule") or {}).get("kind") in {"interval", "cron"}
        and bool(job.get("monitor_script") or job.get("monitor_url"))
    )


def _base_minutes(job: dict, now: datetime) -> float | None:
    from cron.jobs import _schedule_cadence_seconds

    local = now.astimezone(zone_for_job(job) or now.tzinfo)
    seconds = _schedule_cadence_seconds(job["schedule"], base=local)
    return seconds / 60 if seconds and seconds > 0 else None


def validate(job: dict) -> None:
    from cron.jobs import _hermes_now

    cap = normalize_cap(job.get(CAP_FIELD))
    if cap is None:
        return
    if not (job.get("monitor_script") or job.get("monitor_url")):
        raise ValueError(f"{CAP_FIELD} requires a monitor source.")
    if (job.get("schedule") or {}).get("kind") not in {"interval", "cron"}:
        raise ValueError(f"{CAP_FIELD} requires a recurring schedule.")
    base = _base_minutes(job, _hermes_now())
    if base is None:
        raise ValueError(f"{CAP_FIELD} requires a measurable cadence.")
    if cap < base:
        raise ValueError(f"{CAP_FIELD} must be at least the authored cadence ({base:g} minutes).")


def state(job: dict) -> dict:
    raw = job.get("monitor_state")
    return raw if isinstance(raw, dict) else {}


def reset(previous: dict) -> dict:
    return {key: value for key, value in previous.items() if key not in _STATE_FIELDS}


def refresh_definition(previous: dict, updated: dict) -> None:
    """Validate the merged definition and discard a ladder tied to older settings."""
    if CAP_FIELD in updated:
        updated[CAP_FIELD] = normalize_cap(updated[CAP_FIELD])
        validate(updated)
        if updated[CAP_FIELD] is None:
            updated.pop(CAP_FIELD)
    if state(updated) and any(previous.get(key) != updated.get(key) for key in DEFINITION_FIELDS):
        updated["monitor_state"] = reset(state(updated))


def after_unchanged(job: dict, now: datetime) -> dict:
    previous = state(job)
    base = _base_minutes(job, now)
    cap = normalize_cap(job.get(CAP_FIELD))
    if cap is None:
        return reset(previous)
    if base is None or cap <= base:
        return reset(previous)

    local = now.astimezone(zone_for_job(job) or now.tzinfo)
    day = local.date().isoformat()
    minutes = previous.get("backoff_minutes") if previous.get("backoff_day") == day else None
    if (not isinstance(minutes, (int, float)) or isinstance(minutes, bool)
            or not base <= minutes <= cap):
        minutes = base
    minutes = min(minutes * 2, cap)
    midnight = datetime.combine(local.date() + timedelta(days=1), time.min, local.tzinfo)
    # Clamp elapsed time before constructing a timedelta, including for arbitrarily large caps.
    remaining = (midnight.astimezone(UTC) - now.astimezone(UTC)).total_seconds()
    hold = now.astimezone(UTC) + timedelta(seconds=min(minutes * 60, remaining))
    return {**previous, "backoff_day": day, "backoff_minutes": minutes,
            "hold_until": hold.astimezone(local.tzinfo).isoformat()}


def held_until(job: dict, slot: datetime, now: datetime) -> datetime | None:
    """Test the occurrence's day so an outage across midnight cannot replay a held slot."""
    from cron.jobs import _parse_aware

    if not enabled(job):
        return None
    previous = state(job)
    zone = zone_for_job(job) or now.tzinfo
    local_day = slot.astimezone(zone).date()
    hold = _parse_aware(previous.get("hold_until"), UTC)
    if hold is None or previous.get("backoff_day") != local_day.isoformat():
        return None
    midnight = datetime.combine(local_day + timedelta(days=1), time.min, zone).astimezone(UTC)
    hold = min(hold, midnight)
    return hold if slot.astimezone(UTC) < hold else None


def skip_target(job: dict, slot: datetime, hold: datetime, now: datetime) -> str | None:
    """Advance over elapsed held slots while keeping the authored interval or cron lattice."""
    from cron.jobs import compute_next_run

    start = slot.astimezone(UTC)
    through = min(now.astimezone(UTC), hold - timedelta(microseconds=1))
    schedule = job["schedule"]
    if schedule["kind"] == "interval":
        period = timedelta(minutes=schedule["minutes"])
        through = start + ((through - start) // period) * period
    return compute_next_run(schedule, through.isoformat(), timezone=job.get("timezone"))


def log_skip(job: dict, slot: str, hold: datetime) -> None:
    logger.info("Cron monitor %s skipped occurrence %s during backoff until %s",
                job["id"], slot, hold.isoformat())


def admit_claim_slot(job: dict, records: list[dict], occurrence: str | None,
                     now: datetime) -> str | None:
    """Under the fire and store locks, return the slot an automatic claimant can take."""
    from cron.jobs import _parse_aware, save_jobs
    from cron.occurrences import scheduled_instant

    stored = job.get("next_run_at")
    pending = job.get("pending_slot")
    pending_at = pending.get("scheduled_at") if isinstance(pending, dict) else None
    slot = occurrence or pending_at or stored
    if not isinstance(slot, str):
        return None
    instant = _parse_aware(slot, UTC)
    if instant is not None and (hold := held_until(job, instant, now)):
        if instant <= now.astimezone(UTC):
            target = skip_target(job, instant, hold, now)
            current = _parse_aware(stored, UTC)
            new_next = _parse_aware(target, UTC)
            moved = new_next is not None and (current is None or new_next > current)
            if moved:
                job["next_run_at"] = target
            pending_matches = pending_at and _parse_aware(pending_at, UTC) == instant
            if pending_matches:
                job.pop("pending_slot")
            if moved or pending_matches:
                save_jobs(records)
        log_skip(job, slot, hold)
        return None
    # Some providers can fire before next_run_at. Only an explicit run-now bypasses a hold.
    if held_until(job, now, now) is not None:
        return None
    # A named callback can race a skip or edit. The current slot and the ticker's pending
    # slot are the only remaining authored occurrences that can be claimed.
    if occurrence and scheduled_instant(occurrence) not in {
        scheduled_instant(stored), scheduled_instant(pending_at),
    }:
        return None
    return slot
