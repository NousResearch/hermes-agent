"""Worker exclusion follows the logical conversation and its physical transcript lineage."""

import json
import math
import os
import time
from typing import Literal

from persistence.core.errors import AuthorityRefusal
from persistence.workers.executions import (
    UNVERIFIED_CHECK_OFFSETS_S, DetachedHoldVerdict, DetachedWorkerHold, DetachedWorkerReservation,
)
from persistence.workers.vocabulary import ADMISSION_WORKER_PREFIX, CHILD_SEPARATOR, admission_worker_execution_id

from ..authority._runtime import _epoch, _execution_rows
from ..conversation._store.turn_clock import sync_turn_clock


DETACHED_RECORD_PREFIX = 'gateway.detached_worker.v1.'
DETACHED_HOLD_PREFIX = 'gateway.detached_worker_hold.v1.'
UNVERIFIED_CHECK_WINDOW_S = UNVERIFIED_CHECK_OFFSETS_S[-1]

_RESERVATION_KEYS = ('admission_id', 'execution_id', 'session_id', 'generation', 'pid', 'birth', 'socket')
# Stored, never returned: on Linux ``birth`` is a boot-relative start tick, so the boot it was
# read in is part of the worker's identity (a reused pid can carry the same tick after a reboot).
_DETACHED_RECORD_KEYS = frozenset(_RESERVATION_KEYS) | {'boot_id'}
_DETACHED_HOLD_KEYS = _DETACHED_RECORD_KEYS | frozenset({
    'target_session_id', 'first_detected_at', 'check_deadline_at',
})
# A Stop accepted for the held generation rides the hold, and the reservation it is promoted to,
# across a restart: the in-memory latch is gone by then. Optional, so older rows still load.
_STOP_KEY = 'stop_generation'


def declare_detached_worker(conn, scope, admission_id, socket_path):
    """Write only the reservation identity and its listener, never the worker secret."""
    record = {key: scope[key] for key in ('pid', 'birth', 'execution_id', 'generation', 'session_id')}
    from hermes_cli.process_identity import _live_boot_id
    record.update(admission_id=admission_id, socket=socket_path, boot_id=_live_boot_id())
    conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?)',
                 (DETACHED_RECORD_PREFIX + scope['execution_id'], json.dumps(record)))


def _valid_base_record(key, prefix, record, expected_keys):
    if not isinstance(record, dict) or set(record) - {_STOP_KEY} != expected_keys:
        return None
    if _STOP_KEY in record and type(record[_STOP_KEY]) is not int:
        return None
    if (type(record['pid']) is not int or record['pid'] <= 0
            or type(record['birth']) not in (int, float) or not math.isfinite(record['birth'])):
        return None
    if record['boot_id'] is not None and not isinstance(record['boot_id'], str):
        return None
    if type(record['generation']) is not int or not all(
        isinstance(record[field], str) and record[field] for field in ('session_id', 'socket', 'admission_id')
    ):
        return None
    execution_id = admission_worker_execution_id(record['admission_id'])
    if record['execution_id'] != execution_id or key != prefix + execution_id:
        return None
    return execution_id


def _detached_link(conn, key, record):
    execution_id = _valid_base_record(key, DETACHED_RECORD_PREFIX, record, _DETACHED_RECORD_KEYS)
    if execution_id is None:
        return None
    # Compression can move the worker to a physical successor without changing the admission.
    # A terminal execution may still have a live producer waiting for its exact finish receipt;
    # only the started admission resumes. The execution stays terminal and rejects new writes.
    return conn.execute(
        "SELECT a.owner_epoch, a.target_session_id FROM session_admissions a JOIN worker_executions w "
        "ON w.execution_id=? AND w.generation=a.generation AND w.owner_epoch=a.owner_epoch "
        "JOIN sessions s ON s.id=w.session_id AND s.runtime_generation=w.generation "
        "JOIN sessions logical ON logical.id=a.target_session_id AND logical.runtime_generation=a.generation "
        "WHERE a.admission_id=? AND a.generation=? AND a.status='started' "
        "AND w.kind='compute' AND w.status IN ('registered','running','terminal') "
        "AND w.session_id=json_extract(a.lineage_json,'$[#-1]') "
        "AND EXISTS (SELECT 1 FROM json_each(a.lineage_json) WHERE value=?)",
        (execution_id, record['admission_id'], record['generation'], record['session_id']),
    ).fetchone()


def _detached_hold_link(conn, key, record):
    execution_id = _valid_base_record(key, DETACHED_HOLD_PREFIX, record, _DETACHED_HOLD_KEYS)
    if execution_id is None:
        return None
    if (not isinstance(record['target_session_id'], str) or not record['target_session_id']
            or any(type(record[k]) not in (int, float) or not math.isfinite(record[k])
                   for k in ('first_detected_at', 'check_deadline_at'))):
        return None
    return conn.execute(
        "SELECT a.owner_epoch, w.status FROM session_admissions a JOIN worker_executions w "
        "ON w.execution_id=? AND w.generation=a.generation AND w.owner_epoch=a.owner_epoch "
        "JOIN sessions s ON s.id=w.session_id AND s.runtime_generation=w.generation "
        "JOIN sessions logical ON logical.id=a.target_session_id AND logical.runtime_generation=a.generation "
        "WHERE a.admission_id=? AND a.target_session_id=? AND a.generation=? AND a.status='unknown' "
        "AND w.kind='compute' AND w.status IN ('unknown','terminal') "
        "AND w.session_id=json_extract(a.lineage_json,'$[#-1]') "
        "AND EXISTS (SELECT 1 FROM json_each(a.lineage_json) WHERE value=?)",
        (execution_id, record['admission_id'], record['target_session_id'], record['generation'], record['session_id']),
    ).fetchone()


def _detached_worker_liveness(record) -> Literal['alive', 'dead', 'unverified']:
    """Distinguish verified alive, positively gone (exited/zombie/recycled, or declared in an
    earlier boot), and inconclusive. On Linux :func:`worker_birth` is start ticks since boot, which
    repeat across reboots, so an unreadable boot id (at declaration or now) proves neither a reboot
    nor the same boot: a matching process is then only ``unverified``. Elsewhere the birth is the
    wall-clock create time, which identifies the incarnation alone; there is no boot id to read."""
    import psutil
    from hermes_cli.process_identity import _live_boot_id, worker_birth
    pid, birth = record['pid'], record['birth']
    if os.name != 'posix' or pid == os.getpid():
        return 'dead'
    recorded, current = record['boot_id'], _live_boot_id()
    if recorded and current and recorded != current:
        return 'dead'
    boot_proven = bool(recorded and current) or not getattr(psutil, 'LINUX', False)

    # One fresh retry for an unreadable process identity, never for a known exit or mismatch.
    # Two inconclusive observations must persist a durable hold rather than claiming exit.
    for _ in range(2):
        try:
            proc = psutil.Process(pid)
            real_uid = proc.uids().real
            live_birth = worker_birth(proc)
            status = proc.status()
            running = proc.is_running()
        except psutil.NoSuchProcess:
            return 'dead'
        except (psutil.Error, OSError):
            continue
        if status == psutil.STATUS_ZOMBIE or not running:
            return 'dead'
        if real_uid != os.getuid() or live_birth != birth:
            return 'dead'
        return 'alive' if boot_proven else 'unverified'
    return 'unverified'


def _meta_records(conn, prefix, linker):
    records = conn.execute('SELECT key,value FROM state_meta WHERE key>=? AND key<?',
                           (prefix, prefix[:-1] + '/')).fetchall()
    for key, raw in records:
        try:
            record = json.loads(raw)
        except (ValueError, TypeError):
            record = None
        link = linker(conn, key, record)
        yield key, record, link


def _detached_records(conn):
    return _meta_records(conn, DETACHED_RECORD_PREFIX, _detached_link)


def _detached_hold_records(conn):
    return _meta_records(conn, DETACHED_HOLD_PREFIX, _detached_hold_link)


def read_detached_reservations(conn, epoch) -> tuple[DetachedWorkerReservation, ...]:
    """Return only this owner's linked active declarations, without acquiring a worker."""
    _epoch(conn, epoch)
    return tuple(_public(record) for _, record, link in _detached_records(conn)
                 if link is not None and link[0] == epoch)


def read_detached_holds(conn, epoch) -> tuple[DetachedWorkerHold, ...]:
    """Return active durable holds for detached workers whose liveness could not be verified."""
    _epoch(conn, epoch)
    return tuple(_public(record) for _, record, link in _detached_hold_records(conn) if link is not None)


def detached_hold_for_admission(conn, admission_id) -> DetachedWorkerHold | None:
    """Return the active durable hold for *admission_id*, or None if unheld."""
    key = DETACHED_HOLD_PREFIX + admission_worker_execution_id(str(admission_id))
    row = conn.execute('SELECT value FROM state_meta WHERE key=?', (key,)).fetchone()
    if row is None:
        return None
    try:
        record = json.loads(row[0])
    except (ValueError, TypeError):
        return None
    return _public(record) if _detached_hold_link(conn, key, record) is not None else None


def _held_root_execution_ids(conn) -> frozenset[str]:
    rows = conn.execute('SELECT key FROM state_meta WHERE key>=? AND key<?',
                        (DETACHED_HOLD_PREFIX, DETACHED_HOLD_PREFIX[:-1] + '/')).fetchall()
    return frozenset(key[len(DETACHED_HOLD_PREFIX):] for (key,) in rows)


def _public(record):
    return {key: value for key, value in record.items() if key != 'boot_id'}


def _move_execution(conn, admission_id, epoch, old_epoch, status) -> bool:
    """Start every member of the admission's execution under *epoch*. A grouped claim runs its head and
    siblings on one worker at one generation: moving only the head would leave the siblings on the old
    epoch, where recovery fences them ``unknown`` and the head's settlement does not find them."""
    head = conn.execute('SELECT * FROM session_admissions WHERE admission_id=? AND status=? AND owner_epoch=?',
                        (admission_id, status, old_epoch)).fetchone()
    if head is None:
        return False
    members = [member for member in _execution_rows(conn, head) if member['status'] == status]
    moved = sum(conn.execute(
        "UPDATE session_admissions SET status='started',owner_epoch=? WHERE admission_id=? AND status=? AND owner_epoch=?",
        (epoch, member['admission_id'], status, old_epoch)).rowcount for member in members)
    sync_turn_clock(conn, head['target_session_id'])  # a held turn found alive runs again, on its first clock
    return moved == len(members)


def _promote_hold_to_reservation(conn, epoch, key, record, old_epoch, worker_status) -> DetachedWorkerReservation:
    new_worker_status = 'terminal' if worker_status == 'terminal' else 'running'
    moved_worker = conn.execute(
        'UPDATE worker_executions SET owner_epoch=?,status=? WHERE execution_id=? AND owner_epoch=?',
        (epoch, new_worker_status, record['execution_id'], old_epoch),
    ).rowcount
    if moved_worker != 1 or not _move_execution(conn, record['admission_id'], epoch, old_epoch, 'unknown'):
        raise AuthorityRefusal('stale_generation')
    conn.execute(
        "UPDATE worker_executions SET owner_epoch=?,status=CASE WHEN status='unknown' THEN 'running' ELSE status END "
        "WHERE execution_id>=? AND execution_id<? AND kind='child' AND owner_epoch=?",
        (epoch, *descendant_range(record['execution_id']), old_epoch),
    )
    stored = {key: record[key] for key in _DETACHED_RECORD_KEYS | {_STOP_KEY} if key in record}
    conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                 (DETACHED_RECORD_PREFIX + record['execution_id'], json.dumps(stored)))
    conn.execute('DELETE FROM state_meta WHERE key=?', (key,))
    conn.execute('UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=?', (record['target_session_id'],))
    return _public(stored)


def _hold_reservation(conn, key, record, target_session_id, now, stop_generation=None):
    hold = dict(record, target_session_id=target_session_id, first_detected_at=now,
                check_deadline_at=now + UNVERIFIED_CHECK_WINDOW_S)
    if type(stop_generation) is int and stop_generation == record['generation']:
        hold[_STOP_KEY] = stop_generation
    conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                 (DETACHED_HOLD_PREFIX + record['execution_id'], json.dumps(hold)))
    conn.execute('DELETE FROM state_meta WHERE key=?', (key,))


def hold_unverified_loss(conn, execution_id, *, require_exit=False, stop_generation=None) -> bool:
    """A lost detached worker this owner cannot inspect may still run: hold it (as boot recovery
    does) instead of letting its loss settle into a discardable turn. With ``require_exit`` (a failed
    reattach left no handle, so the owner's signal is no proof of exit) a verifiably live worker is
    held too. A ``stop_generation`` equal to the worker's generation (a Stop accepted for it) is kept
    on the hold. True when held; the caller then leaves the declaration's compaction to the hold's verdict."""
    key = DETACHED_RECORD_PREFIX + execution_id
    saved = conn.execute('SELECT value FROM state_meta WHERE key=?', (key,)).fetchone()
    if saved is None:
        return False
    try:
        record = json.loads(saved[0])
    except (ValueError, TypeError):
        return False
    link = _detached_link(conn, key, record)
    if link is None:
        return False
    verdict = _detached_worker_liveness(record)
    if verdict == 'dead' or (verdict == 'alive' and not require_exit):
        return False
    _hold_reservation(conn, key, record, link[1], time.time(), stop_generation)
    conn.execute("UPDATE worker_executions SET status='unknown' WHERE status IN ('registered','running') "
                 "AND (execution_id=? OR (execution_id>=? AND execution_id<?))",
                 (execution_id, *descendant_range(execution_id)))
    return True


def record_hold_stop(holder, *, epoch: int, execution_id: str, generation: int) -> bool:
    """Write a Stop accepted for *generation* onto the exact active hold this owner's loss wrote."""
    key = DETACHED_HOLD_PREFIX + str(execution_id)

    def write(conn):
        _epoch(conn, epoch)
        row = conn.execute('SELECT value FROM state_meta WHERE key=?', (key,)).fetchone()
        try:
            record = json.loads(row[0]) if row is not None else {}
        except (ValueError, TypeError):
            record = {}
        link = _detached_hold_link(conn, key, record)
        if link is None or link[0] != epoch or type(generation) is not int or record['generation'] != generation:
            return False
        if record.get(_STOP_KEY) != generation:
            record[_STOP_KEY] = generation
            conn.execute('UPDATE state_meta SET value=? WHERE key=?', (json.dumps(record), key))
        return True

    return holder._execute_write(write)


def transfer_detached_workers(conn, epoch):
    """After the owner fence rotates, carry verified survivors and hold unverified ones."""
    # A durable hold from an earlier restart is re-evaluated first, without resetting its deadline.
    for key, record, link in list(_detached_hold_records(conn)):
        if link is None:
            conn.execute('DELETE FROM state_meta WHERE key=?', (key,))
            continue
        verdict = _detached_worker_liveness(record)
        if verdict == 'dead':
            conn.execute('DELETE FROM state_meta WHERE key=?', (key,))
        elif verdict == 'alive':
            _promote_hold_to_reservation(conn, epoch, key, record, link[0], link[1])
        # 'unverified': preserve hold record (including original first_detected_at / check_deadline_at)
        # without granting write authority to the old worker.

    now = time.time()
    for key, record, link in list(_detached_records(conn)):
        if link is not None and link[0] == epoch:
            continue  # Repeated recovery must not discard a still-current reservation.
        if link is None or not 0 < link[0] < epoch:
            conn.execute('DELETE FROM state_meta WHERE key=?', (key,))
            continue
        verdict = _detached_worker_liveness(record)
        if verdict == 'dead':
            conn.execute('DELETE FROM state_meta WHERE key=?', (key,))
            continue
        if verdict == 'unverified':
            _hold_reservation(conn, key, record, link[1], now)
            continue
        moved_worker = conn.execute('UPDATE worker_executions SET owner_epoch=? WHERE execution_id=?',
                                    (epoch, record['execution_id'])).rowcount
        if moved_worker != 1 or not _move_execution(conn, record['admission_id'], epoch, link[0], 'started'):
            raise AuthorityRefusal('stale_generation')  # Roll back the entire recovery write.
        # Child execution IDs encode their reserving ancestry. Move only the verified root's
        # descendants from the old epoch; terminal children move for exact receipts, not writes.
        conn.execute("UPDATE worker_executions SET owner_epoch=? WHERE execution_id>=? AND execution_id<? "
                     "AND kind='child' AND owner_epoch=?",
                     (epoch, *descendant_range(record['execution_id']), link[0]))


def recheck_detached_hold(holder, *, epoch: int, execution_id: str) -> DetachedHoldVerdict:
    """Re-verify one held detached worker outside the write lock, then commit only a verified change."""
    key = DETACHED_HOLD_PREFIX + str(execution_id)
    with holder._read_ctx() as conn:
        _epoch(conn, epoch)
        row = conn.execute('SELECT value FROM state_meta WHERE key=?', (key,)).fetchone()
        if row is None:
            return DetachedHoldVerdict(status='missing')
        try:
            record = json.loads(row[0])
        except (ValueError, TypeError):
            record = None
        if record is None or _detached_hold_link(conn, key, record) is None:
            return DetachedHoldVerdict(status='missing')
    verdict = _detached_worker_liveness(record)
    now = time.time()

    def write(conn):
        _epoch(conn, epoch)
        current = conn.execute('SELECT value FROM state_meta WHERE key=?', (key,)).fetchone()
        if current is None:
            return DetachedHoldVerdict(status='missing')
        try:
            live_record = json.loads(current[0])
        except (ValueError, TypeError):
            live_record = None
        link = None if live_record is None else _detached_hold_link(conn, key, live_record)
        if live_record is None or link is None:
            conn.execute('DELETE FROM state_meta WHERE key=?', (key,))
            return DetachedHoldVerdict(status='missing')
        if verdict == 'dead':
            conn.execute('DELETE FROM state_meta WHERE key=?', (key,))
            return DetachedHoldVerdict(status='dead')
        if verdict == 'alive':
            reservation = _promote_hold_to_reservation(conn, epoch, key, live_record, link[0], link[1])
            return DetachedHoldVerdict(status='alive', reservation=reservation)
        return DetachedHoldVerdict(
            status='unverified', check_window_expired=now >= float(live_record['check_deadline_at']),
        )

    return holder._execute_write(write)


def runtime_lineage(conn, session_id):
    from ..authority._local import local_physical_target
    from ..conversation._store.local import POLICY_PREFIX
    from ..conversation._store.compression import _CHAIN_CAP
    from ..conversation._store.sessions import _expand_compression_lineage_ids
    targets = {session_id, local_physical_target(conn, session_id)}
    row = conn.execute('SELECT chat_id FROM sessions WHERE id=?', (session_id,)).fetchone()
    if row and row['chat_id']:
        saved = conn.execute('SELECT value FROM state_meta WHERE key=?', (POLICY_PREFIX + row['chat_id'],)).fetchone()
        if saved is not None and session_id in json.loads(saved[0]).get('lineage', [row['chat_id']]):
            targets.update({row['chat_id'], local_physical_target(conn, row['chat_id'])})
    frontier = list(targets)
    for _ in range(_CHAIN_CAP):
        frontier = [sid for sid in _expand_compression_lineage_ids(conn, frontier) if sid not in targets]
        if not frontier:
            return targets
        targets.update(frontier)
    raise AuthorityRefusal('storage_unavailable')


def worker_states(conn, session_id):
    # One indexed probe for the whole lineage (json_each: no bound-parameter limit on long chains).
    return {row[0] for row in conn.execute(
        "SELECT DISTINCT status FROM worker_executions WHERE session_id IN (SELECT value FROM json_each(?)) "
        "AND status IN ('registered','running','unknown')", (json.dumps(sorted(runtime_lineage(conn, session_id))),))}


def discard_orphan_workers_on_reset(conn, session_ids):
    """An explicit reset revokes unlinked unknown compute; it never replays its side effects.

    Admission-linked work still requires its own Discard receipt. A running/registered worker
    remains a hard reset refusal, and transaction rollback preserves all fences on refusal.
    """
    for sid in session_ids:
        orphans = conn.execute("SELECT execution_id FROM worker_executions WHERE session_id=? AND status='unknown' "
                               "AND execution_id NOT LIKE ?", (sid, ADMISSION_WORKER_PREFIX + '%')).fetchall()
        for (execution_id,) in orphans:
            conn.execute("UPDATE worker_executions SET status='terminal' WHERE execution_id=?", (execution_id,))
            compact_terminal_receipts(conn, execution_id)


RETIRED_RECEIPT = {'retired': True}


def retire_child_executions(conn, execution_id):
    """A child never outlives the execution that reserved it: every live descendant goes terminal
    with it, its read receipts shrink and its open session row is ended. A late child write is
    then refused ``stale_generation`` like any write after retirement."""
    _retire_children(conn, conn.execute("SELECT execution_id,session_id FROM worker_executions "
                                        "WHERE execution_id>=? AND execution_id<? AND status!='terminal'",
                                        descendant_range(execution_id)).fetchall())


def descendant_range(execution_id):
    """``(low, high)`` bounds every descendant id of ``execution_id`` on the primary key index
    (';' sorts right after the separator's ':'), so a no-child finish costs one index probe."""
    return execution_id + CHILD_SEPARATOR, execution_id + CHILD_SEPARATOR[:-1] + ';'


def retire_stale_children(conn, epoch):
    """Retire stale children not transferred with a proven surviving or held detached root."""
    held_prefixes = tuple(root + CHILD_SEPARATOR for root in _held_root_execution_ids(conn))
    rows = conn.execute("SELECT execution_id,session_id FROM worker_executions WHERE kind='child' "
                        "AND status!='terminal' AND owner_epoch!=?", (epoch,)).fetchall()
    if held_prefixes:
        rows = [row for row in rows if not row[0].startswith(held_prefixes)]
    _retire_children(conn, rows)


def _retire_children(conn, rows):
    for child, _session_id in rows:
        conn.execute("UPDATE worker_executions SET status='terminal' WHERE execution_id=?", (child,))
        _compact(conn, child)
        _end_child_row(conn, child)


def _end_child_row(conn, execution_id):
    import time
    conn.execute("UPDATE sessions SET ended_at=?,end_reason='agent_close' WHERE ended_at IS NULL "
                 "AND id=(SELECT session_id FROM worker_executions WHERE execution_id=?)", (time.time(), execution_id))


def clear_detached_reservation(conn, execution_id):
    conn.execute('DELETE FROM state_meta WHERE key=?', (DETACHED_RECORD_PREFIX + execution_id,))
    conn.execute('DELETE FROM state_meta WHERE key=?', (DETACHED_HOLD_PREFIX + execution_id,))


def compact_terminal_receipts(conn, execution_id, *, keep_detached_reservation=False):
    """Every terminal transition calls this, so it also retires the execution's delegated children.
    Once an execution is terminal its read receipts are dead weight: a ``compression.history``
    read stores the whole transcript and a context read a full session row, so keeping them leaves
    one full-history copy per managed turn and ``state.db`` grows quadratically. They shrink to a
    marker in the closing transaction (an exact late replay is refused ``stale_generation``, as
    after retirement); ``payload_digest`` stays, so a late duplicate with other content still
    conflicts. Mutation acknowledgements (counts, row annotations, assignments) stay replayable."""
    if not keep_detached_reservation:
        clear_detached_reservation(conn, execution_id)
    retire_child_executions(conn, execution_id)
    _compact(conn, execution_id)
    if CHILD_SEPARATOR in execution_id:
        # A child that finished itself (an early close: failed constructor, refused sibling) never
        # reaches _retire_children, which only selects live children: its row ends here.
        _end_child_row(conn, execution_id)


def _compact(conn, execution_id):
    # A terminal execution reads no more pages: its annotation page cache goes here (normal finish,
    # epoch recovery, orphan discard and child retirement all end here). Its stored receipts still
    # replay by sequence, and a page read of one rebuilds the page from the stored result.
    from ._receipt import drop_annotation_pages
    drop_annotation_pages(conn, execution_id)
    conn.execute("UPDATE worker_receipts SET result_json=? WHERE execution_id=? AND json_valid(result_json) "
                 "AND (json_type(result_json, '$.messages') IS NOT NULL "
                 "OR json_type(result_json, '$.session') IS NOT NULL)",
                 (json.dumps(RETIRED_RECEIPT), execution_id))


def retired_receipt(result_json):
    return json.loads(result_json) == RETIRED_RECEIPT
