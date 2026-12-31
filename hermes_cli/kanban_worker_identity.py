"""Worker identity for Kanban rows, split out of ``hermes_cli.kanban_db_dispatch``.

The spawn-time fingerprint stored in ``worker_started_at`` and the recognition of a pre-upgrade
fingerprint that only matches within the clock-drift tolerance. Nothing here signals: the dispatch
module decides what a recycled, unverified or drift-only row may do."""

from __future__ import annotations

from typing import Optional


def process_fingerprint(pid: int) -> Optional[str]:
    """Restart-stable identity of a live process: ``"<instantiation epoch>|<start time>"``. The start
    time alone (``/proc/<pid>/stat`` field 22 on Linux) is clock ticks since THIS boot, so a row that
    survives a reboot could match an unrelated process with the same PID and the same tick value;
    ``gateway.drain_control.current_instantiation_epoch`` (``boot_id`` + PID-1 start) changes on every
    reboot / container recreate, so the composed value never survives one. ``None`` when unreadable."""
    from gateway.drain_control import current_instantiation_epoch
    from gateway.status import get_process_start_time
    start = get_process_start_time(int(pid))
    if start is None:
        return None
    return f"{current_instantiation_epoch()}|{start}"


def legacy_drift_candidate(pid, started_at) -> bool:
    """True when a live ``pid`` fails the exact fingerprint check but may still be the worker a
    pre-#140580 build fingerprinted. Those builds read the macOS start time through psutil's
    clock-sensitive epoch value, so a boot-time wall-clock correction shifts what the upgraded
    gateway reads for the same live process (#128471): the boot witness still matches and the start
    parts agree within ``START_TIME_DRIFT_TOLERANCE``, but exact equality never will again. Such a
    row keeps its claim (reclaiming it would spawn a duplicate beside the live worker) while the
    identity stays unproven, so it never authorises a signal."""
    if not pid or not isinstance(started_at, str) or "|" not in started_at:
        return False
    from gateway.drain_control import current_instantiation_epoch
    from gateway.status import get_process_start_time, start_time_fingerprints_match

    witness, _, recorded_start = started_at.partition("|")
    if witness != current_instantiation_epoch():
        return False
    try:
        return start_time_fingerprints_match(recorded_start, get_process_start_time(int(pid)))
    except (TypeError, ValueError):
        return False
