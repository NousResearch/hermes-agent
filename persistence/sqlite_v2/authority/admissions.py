"""``AdmissionRepository`` on sqlite-v2: the bound profile's admission ledger in ``turns`` (one row per admitted input,
its store-wide ordinal the FIFO position, the settled result inline), its execution generation and runtime revision
on the session's ``turn`` lease row, and its retired admissions as ``turn_tombstone`` receipts.

Each verb runs one transaction (:mod:`._admissions_writes`, :mod:`._admissions_reads`) under :func:`refused`, which
raises the store's failures and the fence codes as the contract's errors, and converts the row to the contract record.
"""

from __future__ import annotations

import builtins
import threading
from typing import TYPE_CHECKING, Any, Callable, Iterable, Literal, Mapping, Optional, Sequence, TypeVar

from persistence.authority.admissions import (
    ANY_HEAD, AdmissionGate, AdmissionHold, AdmissionRecord, AdmissionResult, AdmissionWait, AnyHead, ApiTargetClaim,
    CapturedResult, ClaimedAdmission, QueuedFold, QueuedReplacement, SteerEvidence, SteerTransfers, TranscriptRewrite,
    TurnBoundary, UnheldMedia,
)
from persistence.core.errors import PermanentStoreError

from .._backend import register_repository
from . import _admissions_reads as reads
from . import _admissions_writes as writes
from ._admissions_rows import claimed_record, record, record_lookup, refused

if TYPE_CHECKING:
    from persistence.gateway.hosted_rooms import HostedMemberGuard

__all__ = ["SQLiteV2AdmissionRepository"]

#: How many admissions' sessions a repository remembers for its result polls.
_SEEN_MAX = 4096

_Seen = TypeVar("_Seen", bound=Optional[AdmissionRecord])


class SQLiteV2AdmissionRepository:
    """The admission ledger of the bound profile's ``state.db``."""

    def __init__(self, store: Any) -> None:
        self._store = store
        self._seen: dict[str, str] = {}
        self._seen_lock = threading.Lock()

    def _saw(self, row: _Seen) -> _Seen:
        """Remember ``row``'s session so a later result poll probes the live-turn index."""
        if row is not None:
            with self._seen_lock:
                self._seen.pop(row.admission_id, None)
                self._seen[row.admission_id] = row.target_session_id
                if len(self._seen) > _SEEN_MAX:
                    del self._seen[next(iter(self._seen))]
        return row

    def _holder(self) -> Any:
        return self._store.holder()

    def _read(self, fn: Any, *, snapshot: bool = False) -> Any:
        # ``snapshot`` for a verb of more than one statement: a read of the live rows and then the tombstones never sees
        # a retirement land between them. A one-statement read is consistent on its own and opens no transaction.
        with self._holder().read(snapshot=snapshot) as conn:
            return fn(conn)

    def _write(self, fn: Any) -> Any:
        return self._holder().write(fn)

    # Writes

    def admit(self, *, epoch: int, principal_id: str, session_id: str, request_id: str, payload: Mapping[str, Any],
              intent: Literal["queue", "steer", "redirect"] = "queue", gate: AdmissionGate = None,
              replaces: QueuedReplacement | None = None, supersedes: str | None = None,
              api_target: ApiTargetClaim | None = None, rewrite: TranscriptRewrite | None = None,
              hosted: HostedMemberGuard | None = None, fold: QueuedFold | None = None, resumes_hold: bool = False,
              inherits_hold_from: str | None = None,
              hold_result: AdmissionHold | None = None) -> tuple[AdmissionRecord, bool]:
        with refused():
            row, created = writes.admit(
                self._holder(), epoch=epoch, principal_id=principal_id, session_id=session_id, request_id=request_id,
                payload=payload, intent=intent, gate=gate, replaces=replaces, supersedes=supersedes,
                api_target=api_target, rewrite=rewrite, hosted=hosted, fold=fold, resumes_hold=resumes_hold,
                inherits_hold_from=inherits_hold_from, hold_result=hold_result)
        return self._saw(record(row)), created

    def claim(self, *, epoch: int, session_id: str, gate: AdmissionGate = None,
              head: str | None | AnyHead = ANY_HEAD,
              batch: tuple[str, ...] = ()) -> ClaimedAdmission | Literal[False] | None:
        with refused():
            found = writes.claim(self._holder(), epoch=epoch, session_id=session_id, gate=gate, head=head,
                                 any_head=ANY_HEAD, batch=batch)
        if found is None or found is False:
            return found
        members, mark = found
        siblings = [claimed_record(row, mark, queued_epoch) for row, queued_epoch in members[1:]]
        for sibling in siblings:
            self._saw(sibling)
        row, queued_epoch = members[0]
        return self._saw(claimed_record(row, mark, queued_epoch, siblings))

    def return_claim(self, *, epoch: int, admission_id: str, generation: int, queued_owner_epoch: int | None,
                     batch: Mapping[str, int | None] | None = None) -> AdmissionRecord:
        with refused():
            return record(writes.return_claim(self._holder(), epoch=epoch, admission_id=admission_id,
                                              generation=generation, queued_owner_epoch=queued_owner_epoch,
                                              batch=batch))

    def settle(self, *, epoch: int, admission_id: str, generation: int,
               outcome: Literal["completed", "interrupted", "rejected", "failed"],
               result: Mapping[str, Any] | None = None, transfers: SteerTransfers | None = None,
               boundary: TurnBoundary | None = None) -> AdmissionRecord:
        with refused():
            return record(writes.settle(self._holder(), epoch=epoch, admission_id=admission_id, generation=generation,
                                        outcome=outcome, result=result, transfers=transfers, boundary=boundary))

    def cancel(self, *, epoch: int, admission_id: str) -> AdmissionRecord:
        with refused():
            return record(writes.cancel(self._holder(), epoch=epoch, admission_id=admission_id))

    def hold_queue(self, *, epoch: int, session_id: str, request_ids: Iterable[str]) -> frozenset[str]:
        with refused():
            return writes.hold_queue(self._holder(), epoch=epoch, session_id=session_id, request_ids=request_ids)

    def release_queue_hold(self, *, epoch: int, session_id: str) -> bool:
        with refused():
            return writes.release_queue_hold(self._holder(), epoch=epoch, session_id=session_id)

    def steer(self, *, epoch: int, admission_id: str, generation: int) -> tuple[AdmissionRecord, bool]:
        with refused():
            row, created = writes.steer(self._holder(), epoch=epoch, admission_id=admission_id, generation=generation)
        return record(row), created

    def revert_steer(self, *, epoch: int, admission_id: str, generation: int) -> bool:
        with refused():
            return writes.revert_steer(self._holder(), epoch=epoch, admission_id=admission_id, generation=generation)

    def send_next(self, *, epoch: int, admission_id: str) -> tuple[AdmissionRecord, bool]:
        with refused():
            row, kept = writes.send_next(self._holder(), epoch=epoch, admission_id=admission_id)
        return record(row), kept

    def mark_unknown(self, *, epoch: int, admission_id: str, generation: int,
                     transfers: SteerTransfers | None = None) -> Literal["unknown", "terminal"]:
        with refused():
            return writes.mark_unknown(self._holder(), epoch=epoch, admission_id=admission_id, generation=generation,
                                       transfers=transfers)

    def record_wait(self, *, epoch: int, admission_id: str, generation: int, first_observed_at: float,
                    deadline_at: float) -> AdmissionWait:
        with refused():
            return writes.record_wait(self._holder(), epoch=epoch, admission_id=admission_id, generation=generation,
                                      first_observed_at=first_observed_at, deadline_at=deadline_at)

    def clear_wait(self, *, epoch: int, admission_id: str, generation: int) -> bool:
        with refused():
            return writes.clear_wait(self._holder(), epoch=epoch, admission_id=admission_id, generation=generation)

    def rehome_queued(self, *, epoch: int, old_session_id: str, new_session_id: str,
                      principal_prefix: str) -> builtins.list[str]:
        with refused():
            return writes.rehome_queued(self._holder(), epoch=epoch, old_session_id=old_session_id,
                                        new_session_id=new_session_id, principal_prefix=principal_prefix)

    def retarget_local_automation(self, *, epoch: int, session_id: str, principal_id: str, old_targets: Iterable[str],
                                  new_target: str) -> builtins.list[str]:
        with refused():
            return writes.retarget_automation(self._holder(), epoch=epoch, session_id=session_id,
                                              principal_id=principal_id, old_targets=list(old_targets),
                                              new_target=new_target)

    def recover(self, *, epoch: int) -> int:
        with refused():
            return writes.recover(self._holder(), epoch=epoch)

    def resolve_unknown(self, *, epoch: int, admission_id: str, generation: int, notice: str | None = None,
                        captured: CapturedResult | None = None, owner_settle: bool = False) -> AdmissionRecord:
        with refused():
            return record(writes.resolve_unknown(self._holder(), epoch=epoch, admission_id=admission_id,
                                                 generation=generation, notice=notice, captured=captured,
                                                 owner_settle=owner_settle))

    def compact_api_payloads(self, *, admission_ids: Sequence[str]) -> int:
        ids = list(admission_ids)
        if not ids:
            return 0
        with refused():
            return self._write(lambda conn: reads.compact_api_payloads(conn, ids))

    def unheld_media(self, references: Sequence[Mapping[str, Any]], *, after_id: int, retain_history: bool,
                     media_root: str) -> UnheldMedia:
        try:
            with refused():
                candidates, held = reads.unheld_media(self._holder(), list(references), after_id=after_id,
                                                      retain_history=retain_history, media_root=media_root)
        except (KeyError, TypeError) as exc:  # a stored media reference without a path
            raise PermanentStoreError(f"admission media reference is corrupt: {exc!r}") from exc
        return UnheldMedia(candidates=tuple(candidates), held=frozenset(held))

    def record_retired_media(self, references: Sequence[Mapping[str, Any]]) -> None:
        refs = list(references)
        with refused():
            self._write(lambda conn: reads.record_retired_media(conn, refs))

    def drop_retired_candidates(self, keys: Sequence[str]) -> None:
        dropped = list(keys)
        with refused():
            self._write(lambda conn: reads.drop_retired_candidates(conn, dropped))

    # Reads

    def find(self, *, principal_id: str, session_id: str, request_id: str) -> AdmissionRecord | None:
        with refused():
            return record(self._read(lambda conn: reads.find(conn, principal_id=principal_id, session_id=session_id,
                                                             request_id=request_id)))

    def match(self, *, request_id: str | None = None, admission_id: str | None = None, principal_id: str | None = None,
              session_id: str | None = None, include_retired: bool = False) -> builtins.list[AdmissionRecord]:
        with refused():
            rows = self._read(lambda conn: reads.match(conn, request_id=request_id, admission_id=admission_id,
                                                       principal_id=principal_id, session_id=session_id,
                                                       include_retired=include_retired), snapshot=True)
        return [record(row) for row in rows]

    def list(self, *, session_id: str, pending_only: bool = True) -> builtins.list[AdmissionRecord]:
        with refused():
            rows = self._read(lambda conn: reads.list_rows(conn, session_id=session_id, pending_only=pending_only))
        return [record(row) for row in rows]

    def get(self, *, admission_id: str) -> AdmissionRecord | None:
        with refused():
            return record(self._read(lambda conn: record_lookup(conn, admission_id), snapshot=True))

    def queue_hold(self, *, session_id: str) -> frozenset[str]:
        with refused():
            return self._read(lambda conn: reads.queue_hold(conn, session_id))

    def wait(self, *, admission_id: str) -> AdmissionWait | None:
        with refused():
            return self._read(lambda conn: reads.wait(conn, admission_id), snapshot=True)

    def steer_evidence(self, *, admission_id: str) -> SteerEvidence | None:
        with refused():
            return self._read(lambda conn: reads.steer_evidence(conn, admission_id))

    def latest_admission(self, *, session_id: str, payload_marker: str,
                         accept: Callable[[Mapping[str, Any]], bool] | None = None) -> AdmissionRecord | None:
        with refused():
            return record(self._read(lambda conn: reads.latest(conn, session_id=session_id,
                                                               payload_marker=payload_marker, accept=accept)))

    def admitting(self, *, session_id: str, identity: str) -> AdmissionRecord | None:
        with refused():
            return record(self._read(lambda conn: reads.admitting(conn, session_id=session_id, identity=identity)))

    def settled_result(self, *, admission_id: str, epoch: int | None = None,
                       generation: int | None = None) -> AdmissionResult | None:
        if (epoch is None) != (generation is None):
            raise ValueError("settled_result takes epoch and generation together or not at all")
        with refused():
            if epoch is None or generation is None:
                with self._seen_lock:
                    hint = self._seen.get(admission_id) if isinstance(admission_id, str) else None
                found = self._read(lambda conn: reads.settled_result(conn, admission_id, hint), snapshot=True)
            else:
                found = self._read(lambda conn: reads.finish_result(conn, epoch=epoch, admission_id=admission_id,
                                                                    generation=generation), snapshot=True)
        return None if found is None else AdmissionResult(record=record(found[0]), result=found[1])

    def retired_replay(self, *, epoch: int, principal_id: str, session_id: str, request_id: str,
                       payload: Mapping[str, Any],
                       intent: Literal["queue", "steer", "redirect"] = "queue") -> AdmissionRecord | None:
        with refused():
            return record(writes.retired_replay(self._holder(), epoch=epoch, principal_id=principal_id,
                                                session_id=session_id, request_id=request_id, payload=payload,
                                                intent=intent))

    def pending_targets(self, *, statuses: frozenset[str], principal_id: str | None = None) -> frozenset[str]:
        with refused():
            # Live and terminal statuses together are two statements.
            return self._read(lambda conn: reads.pending_targets(conn, statuses=statuses, principal_id=principal_id),
                              snapshot="terminal" in statuses and len(statuses) > 1)

    def list_unknown(self) -> builtins.list[AdmissionRecord]:
        with refused():
            return [record(row) for row in self._read(reads.list_unknown)]

    def has_pending(self, *, session_ids: Sequence[str] = (), statuses: frozenset[str] | None = None) -> bool:
        with refused():
            return self._read(lambda conn: reads.has_pending(conn, session_ids=tuple(session_ids), statuses=statuses))

    def ledger_busy(self, session_id: str, target: str) -> bool:
        with refused():
            return self._read(lambda conn: reads.ledger_busy(conn, session_id, target))

    def webhook_ingress_payloads(self, *, chat_id: str) -> builtins.list[Mapping[str, Any]]:
        with refused():
            return self._read(lambda conn: reads.webhook_ingress_payloads(conn, chat_id))

    def unfinalized_webhook_admissions(self) -> builtins.list[str]:
        with refused():
            return self._read(reads.unfinalized_webhook_admissions)

    def terminal_ids(self, admission_ids: Sequence[str]) -> frozenset[str]:
        with refused():
            return self._read(lambda conn: reads.terminal_ids(conn, list(admission_ids)))

    def api_compaction_candidates(self) -> builtins.list[str]:
        with refused():
            return self._read(reads.api_compaction_candidates)

    def history_mentions(self, references: Sequence[Mapping[str, Any]]) -> tuple[int, frozenset[str]]:
        with refused():
            watermark, mentioned = reads.history_mentions(self._holder(), list(references))
        return watermark, frozenset(mentioned)

    def settled_media(self) -> builtins.list[Sequence[Mapping[str, Any]]]:
        with refused():
            return self._read(reads.settled_media)

    def retired_candidates(self, kind: Literal["media", "spillover"]) -> builtins.list[tuple[str, Any]]:
        with refused():
            return self._read(lambda conn: reads.retired_candidates(conn, kind))


register_repository("admissions", SQLiteV2AdmissionRepository, {"durable_admissions": True})
