"""Background delegate_task calls waiting for a pool slot (#157518). Pure rules over ``background``'s records: every
function here runs under its ``_records_lock``, and the caller runs the returned launches after releasing it."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Callable

# Registered and durable, waiting for a pool slot: no thread yet, and never counted as running.
QUEUED = "queued"
# Calls (pool slots) that may wait at once, process-wide, so a runaway model cannot pile up work without end.
MAX_WAITING_CALLS = 16
QUEUE_FULL = "queue_full"
RUNNING_STATES = ("running", "stalling")  # the ones that hold a slot

Record = dict[str, Any]
Launches = list[Callable[[], Any]]


def start_waiting(records: dict[str, Record]) -> Launches:
    """Give every free slot to the waiting calls, oldest first (*records* keeps arrival order; units of one call
    share its slot). A unit still being registered has no launch yet: it starts when it is submitted."""
    running = {r.get("slot_key") or r["delegation_id"] for r in records.values() if r.get("status") in RUNNING_STATES}
    launches: Launches = []
    for record in records.values():
        if record.get("status") != QUEUED or record.get("_withdrawn"):
            continue
        if record["slot_key"] not in running and len(running) >= record["_max_running"]:
            continue
        running.add(record["slot_key"])
        record["status"] = "running"
        _take_launch(record, launches)
    return launches


def admit(records: dict[str, Record], new: list[Record], max_running: int, *, may_wait: bool) -> tuple[Launches, bool]:
    """Insert the *new* units of one call: ``(launches, admitted)``. They run if a slot is free, else wait for one
    when *may_wait* and fewer than ``MAX_WAITING_CALLS`` calls do; otherwise nothing is inserted."""
    for record in records.values():  # a limit raised meanwhile also frees the calls already waiting
        if record.get("status") == QUEUED and record["_home"] == new[0]["_home"]:
            record["_max_running"] = max_running
    for record in new:
        record["_max_running"] = max_running
        records[record["delegation_id"]] = record
    launches = start_waiting(records)
    waiting = {r["slot_key"] for r in records.values() if r.get("status") == QUEUED}
    admitted = new[0]["status"] != QUEUED or len(waiting) <= (MAX_WAITING_CALLS if may_wait else 0)
    if not admitted:
        for record in new:
            del records[record["delegation_id"]]
    return launches, admitted


def withdraw(records: Iterable[Record], why: str) -> Launches:
    """Stop the units of *records* still waiting: their launches only settle them as never started, so they take no
    slot. One still being registered settles when it is submitted."""
    launches: Launches = []
    for record in records:
        if record.get("status") == QUEUED and not record.get("_withdrawn"):
            record["_withdrawn"] = why
            _take_launch(record, launches)
    return launches


def waiting_only_on_stopped(records: dict[str, Record], child: Any) -> list[Record]:
    """The waiting units of *child* in which every child was stopped by id."""
    return [r for r in records.values() if r.get("status") == QUEUED and any(c is child for c in r["_children"])
            and all(getattr(c, "_delegate_stop_requested", False) is True for c in r["_children"])]


def launch_all(launches: Launches) -> None:
    for launch in launches:
        launch()


def queue_full_refusal(max_running: int) -> dict[str, str]:
    return {"status": "rejected", "reason": QUEUE_FULL, "error": (
        f"Not started: every background subagent slot is in use ({max_running}, delegation.max_concurrent_children) "
        f"and {MAX_WAITING_CALLS} more calls already wait for one. Let some finish (their results arrive after you "
        "end your turn) and call again, or do this task yourself.")}


def stopping_refusal() -> dict[str, str]:
    return {"status": "rejected", "reason": QUEUE_FULL, "error": (
        "Not started: every background subagent slot is in use and the gateway is stopping, so no new call may wait "
        "for one. Call again after the restart.")}


def _take_launch(record: Record, launches: Launches) -> None:
    if (launch := record.pop("_launch", None)) is not None:
        launches.append(launch)
