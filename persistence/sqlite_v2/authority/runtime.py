"""``SessionRuntimeRepository`` on sqlite-v2: the store-wide epoch, the receipted mutations, the deferred and chat picks,
the frozen-policy refresh, the viewer closes, the retirement reads and the ledger-gated ends.

Every verb is one transaction on state.db (a read verb one read): the fences, the command body and the receipt commit
together. The bodies live in ``_runtime_commands`` (metadata, rewind, delete, import), ``_runtime_publish`` (branch,
reset, compress), ``_runtime_picks``, ``_runtime_ends`` and ``_runtime_guards``; the facts they read and write are
placed as ``_runtime_core`` and ``_runtime_local`` describe. Rows a command writes to payloads.db (an import's or a
summary's spilled bodies) are written before the write opens.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional

from persistence import AuthorityRefusal
from persistence.authority.admissions import GateRefusal
from persistence.authority.bindings import api_generation_id, generation_request_id, local_session_id, room_session_id
from persistence.authority.runtime import (
    _GENERATION_REQUIRED,
    ApiGenerations,
    ChatPickParams,
    ClaimHistory,
    DeferredPick,
    DeleteFootprint,
    GenerationChain,
    GenerationPick,
    GenerationRow,
    HistoryWrite,
    ImportControl,
    LocalSnapshot,
    MutationCommand,
    MutationOutcome,
    PinnedIdentity,
    PreparedMutation,
    RoomGenerations,
    SessionGone,
    SessionRuntimeState,
    StoredDeferredPick,
    mutation_receipt_key,
    parse_mutation,
)
from persistence.authority.vocabulary import OwnerRule
from persistence.core.identity import SessionId
from persistence.housekeeping.maintenance import IMPORT_MAX_SESSIONS

from .._backend import register_repository
from .._holder import TRANSCRIPT_WRITE_PATIENCE_S, WRITE_PATIENCE_S
from . import _runtime_commands as commands
from . import _runtime_ends as ends
from . import _runtime_picks as picks
from . import _runtime_publish as publish
from ._runtime_core import (
    bump, check_epoch, counters, current_epoch, has_receipt, refused, replay, sqlite_payload_json, store_receipt, text,
)
from ._runtime_guards import delete_targets, footprint_children, local_snapshot, require_branchable, require_idle
from ._runtime_local import claim_history, import_history

__all__ = ["SQLiteV2SessionRuntimeRepository", "set_ownership_check"]

#: Install the profile-ownership check ``begin_epoch`` runs (see ``_runtime_ends.set_ownership_check``).
set_ownership_check = ends.set_ownership_check

Handler = Callable[[commands.Context, Any, str, Mapping[str, Any]], tuple[set[str], dict[str, Any]]]


def _policy(operation: str) -> Handler:
    return lambda ctx, conn, sid, payload: picks.POLICY_HANDLERS[operation](conn, sid, payload, ctx.prepared, ctx.now)


_HANDLERS: dict[str, Handler] = {
    **{operation: _policy(operation) for operation in picks.POLICY_HANDLERS},
    "branch": publish.branch, "reset": publish.reset, "compress": publish.compress,
    "delete": commands.delete, "import": commands.import_sessions, "rewind": commands.rewind,
    "rename": commands.metadata, "archive": commands.metadata, "sidebar": commands.metadata,
}
# The commands that rewrite or publish a transcript take the transcript writes' lock patience.
_TRANSCRIPT_OPERATIONS = frozenset({"branch", "reset", "compress", "delete", "import", "rewind"})


def _checked(principal_id: Any, session_id: Any, request_id: Any, expected_revision: Any, command: Any,
             expected_generation: Any) -> tuple[MutationCommand, dict[str, Any], str, str]:
    """The input checks before the store: identity texts, the fences' shapes and the command's payload, all
    ``invalid_params``; returns the parsed command, its payload as stored and the receipt key and digest."""
    for value in (principal_id, session_id, request_id):
        text(value)
    if type(expected_revision) is not int or expected_revision < 0:
        raise AuthorityRefusal("invalid_params")
    payload_of = getattr(command, "payload", None)
    parsed = parse_mutation(getattr(command, "operation", None), payload_of() if callable(payload_of) else None)
    if expected_generation is not None and (type(expected_generation) is not int or expected_generation < 0):
        raise AuthorityRefusal("invalid_params")
    if parsed.operation in _GENERATION_REQUIRED and expected_generation is None:
        raise AuthorityRefusal("invalid_params")
    try:
        payload = json.loads(sqlite_payload_json(parsed.payload()))
    except (TypeError, ValueError) as exc:
        raise AuthorityRefusal("invalid_params") from exc
    key, digest = mutation_receipt_key(principal_id, session_id, request_id, operation=parsed.operation,
                                       payload=payload, expected_revision=expected_revision,
                                       expected_generation=expected_generation)
    return parsed, payload, key, digest


def _fenced(conn: Any, epoch: int, session_id: str, operation: str, key: str, digest: str, expected_revision: int,
            expected_generation: Optional[int], live_guard: Optional[GateRefusal],
            owner: Optional[OwnerRule]) -> MutationOutcome | Optional[tuple[int, int]]:
    """Epoch, receipt replay, existence, revision, generation and the live guard (after a delete's target walk), in
    that order; the replayed outcome, or the session's counters (None for an import of an absent id)."""
    check_epoch(conn, epoch)
    replayed = replay(conn, key, digest)
    if replayed is not None:
        return MutationOutcome(result=replayed, replayed=True, gone=None)
    found = counters(conn, session_id)
    if found is None and operation != "import":
        raise AuthorityRefusal("not_found")
    if (found[0] if found is not None else 0) != expected_revision:
        raise AuthorityRefusal("revision_conflict")
    if expected_generation is not None and (found is None or found[1] != expected_generation):
        raise AuthorityRefusal("stale_generation")
    if live_guard is not None:
        if operation == "delete":
            delete_targets(conn, session_id, owner)
        raise live_guard.refusal()
    return found


def _derive(chain: GenerationChain) -> Callable[[int], str]:
    """The id of each generation of ``chain`` (the contract package's pure derivations)."""
    if isinstance(chain, ApiGenerations):
        return lambda n: str(api_generation_id(chain.session_id, n))
    if isinstance(chain, RoomGenerations):
        return lambda n: str(room_session_id(chain.identity, n))
    return lambda n: str(local_session_id(chain.profile_id, chain.principal_id,
                                         generation_request_id(chain.base_request_id, n)))


class SQLiteV2SessionRuntimeRepository:
    """The runtime authority of the bound profile's sqlite-v2 store."""

    def __init__(self, store: Any) -> None:
        self._store = store

    def _write(self, fn: Callable[[Any], Any], *, patience_s: float = WRITE_PATIENCE_S) -> Any:
        with refused():
            return self._store.holder().write(fn, patience_s=patience_s)

    @contextmanager
    def _read(self, *, snapshot: bool = False) -> Iterator[Any]:
        """A read connection; ``snapshot`` for a verb of more than one statement (its reads agree). A one-statement
        read is consistent on its own and opens no transaction."""
        with refused(), self._store.holder().read(snapshot=snapshot) as conn:
            yield conn

    # Writes

    def begin_epoch(self, *, instance_id: str) -> int:
        with refused():
            text(instance_id)
            ends.require_profile_owned(self._store.store_path)
        return int(self._write(lambda conn: ends.begin_epoch(conn, instance_id)))

    def prepare_mutation(self, epoch: int, *, principal_id: str, session_id: str, request_id: str,
                         expected_revision: int, command: MutationCommand, expected_generation: int | None = None,
                         live_guard: GateRefusal | None = None) -> LocalSnapshot | MutationOutcome:
        with refused():
            parsed, _payload, key, digest = _checked(principal_id, session_id, request_id, expected_revision, command,
                                                     expected_generation)
        with self._read(snapshot=True) as conn:
            fenced = _fenced(conn, epoch, session_id, parsed.operation, key, digest, expected_revision,
                             expected_generation, live_guard, None)
            if isinstance(fenced, MutationOutcome):
                return fenced
            snapshot = local_snapshot(conn, session_id, require_advanceable=parsed.operation != "branch")
            if parsed.operation == "branch":
                # The branch commit's own fence, before the owner starts servers.
                require_branchable(conn, [session_id, snapshot.target])
            return snapshot

    def _encode(self, operation: str, payload: Mapping[str, Any], prepared: Optional[PreparedMutation],
                ctx: commands.Context) -> None:
        """Write a command's spilled bodies to payloads.db before its state.db write opens."""
        holder = self._store.holder()
        if operation == "compress":
            ctx.encoded = {"compress": publish.encode_compress(holder, prepared)}
        elif operation == "import" and len(payload["sessions"]) <= IMPORT_MAX_SESSIONS:
            from ..housekeeping import _portability

            normalized, errors = _portability.validate_payload(list(payload["sessions"]))
            if not errors:
                items = [(str(item["session"]["id"]).strip(), item) for item in normalized]
                ctx.encoded = {sid: _portability._encoded(holder, item["messages"]) for sid, item in items}
                ctx.memberships = {sid: _portability._membership(item["session"].get("project_id"),
                                                                 self._store.scope.profile_dir)
                                   for sid, item in items}

    def mutate(self, epoch: int, *, principal_id: str, session_id: str, request_id: str, expected_revision: int,
               command: MutationCommand, expected_generation: int | None = None, live_guard: GateRefusal | None = None,
               history: HistoryWrite | None = None, prepared: PreparedMutation | None = None,
               media_root: str | None = None, owner: OwnerRule | None) -> MutationOutcome:
        ctx = commands.Context(self._store, owner=owner, media_root=media_root, prepared=prepared)
        with refused():
            parsed, payload, key, digest = _checked(principal_id, session_id, request_id, expected_revision, command,
                                                    expected_generation)
            operation = parsed.operation
            self._encode(operation, payload, prepared, ctx)

        def write(conn: Any) -> MutationOutcome:
            ctx.now = time.time()
            fenced = _fenced(conn, epoch, session_id, operation, key, digest, expected_revision, expected_generation,
                             live_guard, owner)
            if isinstance(fenced, MutationOutcome):
                return fenced
            if operation == "import" and len(payload["sessions"]) > IMPORT_MAX_SESSIONS:
                raise AuthorityRefusal("invalid_params")
            # A first archive owes its plugins the on_session_delete event.
            owes_archive = payload.get("archived") is True and fenced is not None and not ends.archived(conn, session_id)
            if isinstance(history, ClaimHistory):
                claim_history(conn, history.actor, session_id, owner, ctx.now)
            elif isinstance(history, ImportControl):
                import_history(conn, history.actor, list(history.session_ids), ctx.now)
            affected, projection = _HANDLERS[operation](ctx, conn, session_id, payload)
            gone = None
            if operation == "delete":
                gone = SessionGone(tuple(projection.get("deleted_ids") or (session_id,)), "delete")
            elif owes_archive:
                gone = SessionGone(tuple(sorted(affected)) or (session_id,), "archive")
            bump(conn, affected)
            found = counters(conn, session_id)
            result = {"session_id": session_id,
                      "revision": found[0] if found is not None else expected_revision + 1,
                      "execution_generation": found[1] if found is not None else expected_generation,
                      "operation": operation, **projection}
            stored = store_receipt(conn, key, digest, result, principal_id=principal_id, session_id=session_id,
                                   request_id=request_id)
            return MutationOutcome(result=stored, replayed=False, gone=gone)

        patience = TRANSCRIPT_WRITE_PATIENCE_S if operation in _TRANSCRIPT_OPERATIONS else WRITE_PATIENCE_S
        return self._write(write, patience_s=patience)

    def defer_model_pick(self, epoch: int, *, key: str, digest: str, session_id: str,
                         pick: DeferredPick) -> dict[str, Any]:
        with refused():
            picks.checked_pick(pick)
        return self._write(lambda conn: picks.defer_pick(conn, epoch=epoch, key=key, digest=digest,
                                                         session_id=session_id, pick=pick))

    def forget_deferred_pick(self, session_id: str, *, stored: str) -> None:
        self._write(lambda conn: picks.forget_slot(conn, session_id, stored))

    def mark_deferred_pick_asked(self, session_id: str, *, stored: str, confirm: str) -> None:
        with refused():
            value = picks.mark_slot_asked(stored, confirm)
        self._write(lambda conn: picks.replace_slot(conn, session_id, stored, value))

    def replace_deferred_pick(self, session_id: str, *, stored: str, pick: Mapping[str, Any]) -> str:
        with refused():
            try:
                value = sqlite_payload_json(dict(pick))
            except (TypeError, ValueError) as exc:
                raise AuthorityRefusal("invalid_params") from exc
        self._write(lambda conn: picks.replace_slot(conn, session_id, stored, value))
        return value

    def commit_chat_pick(self, epoch: int, *, key: str, digest: str, session_id: str, params: ChatPickParams,
                         result: Mapping[str, Any]) -> dict[str, Any]:
        with refused():
            committed = json.loads(sqlite_payload_json(dict(result)))
        return self._write(lambda conn: picks.commit_chat_pick(
            conn, epoch=epoch, key=key, digest=digest, session_id=session_id, request_id=params.request_id,
            expected_revision=params.expected_revision, expected_generation=params.expected_generation,
            result=committed))

    def commit_refreshed_policy(self, epoch: int, *, session_id: str, old: Mapping[str, Any], new: Mapping[str, Any],
                                generation: int) -> int:
        return int(self._write(lambda conn: picks.commit_refreshed_policy(
            conn, epoch=epoch, session_id=session_id, old=old, new=new, generation=generation)))

    def store_viewer_close(self, epoch: int, *, session_id: str, record: str) -> None:
        self._write(lambda conn: ends.store_close(conn, epoch, session_id, record))

    def forget_viewer_close(self, epoch: int, *, session_id: str, record: str) -> bool:
        return bool(self._write(lambda conn: ends.forget_close(conn, epoch, session_id, record)))

    def forget_finished_viewer_closes(self, epoch: int) -> int:
        return int(self._write(lambda conn: ends.forget_finished_closes(conn, epoch)))

    def end_unless_ledger_busy(self, session_id: str, *, session_key: str | None, end_reason: str) -> bool:
        return bool(self._write(lambda conn: ends.end_unless_ledger_busy(conn, session_id, session_key, end_reason)))

    def end_after_settlement(self, epoch: int, *, session_id: str, admission_id: str, generation: int,
                             admission_epoch: int, reason: str) -> bool:
        return bool(self._write(lambda conn: ends.end_after_settlement(
            conn, epoch=epoch, session_id=session_id, admission_id=admission_id, generation=generation,
            admission_epoch=admission_epoch, reason=reason)))

    # Reads

    def current_epoch(self) -> int | None:
        with self._read() as conn:
            return current_epoch(conn)

    def has_mutation_receipt(self, principal_id: str, session_id: str, request_id: str) -> bool:
        with refused():
            for value in (principal_id, session_id, request_id):
                text(value)
        key, _digest = mutation_receipt_key(principal_id, session_id, request_id, operation="model", payload={},
                                            expected_revision=0)
        with self._read() as conn:
            return has_receipt(conn, key)

    def deferred_pick(self, session_id: str) -> StoredDeferredPick | None:
        with self._read() as conn:
            stored = picks.deferred_slot(conn, session_id)
        return None if stored is None else StoredDeferredPick(pick=json.loads(stored), stored=stored)

    def prepare_chat_pick(self, epoch: int, *, key: str, digest: str, session_id: str,
                          params: ChatPickParams) -> dict[str, Any] | SessionRuntimeState:
        with self._read(snapshot=True) as conn:
            check_epoch(conn, epoch)
            replayed = replay(conn, key, digest)
            if replayed is not None:
                return replayed
            revision, generation = picks.fenced_counters(conn, session_id, params.expected_revision,
                                                         params.expected_generation)
        return SessionRuntimeState(revision=revision, generation=generation)

    def policy_picks(self, session_id: str) -> set[str]:
        with self._read(snapshot=True) as conn:
            return picks.picks_on(conn, session_id)

    def retired_session(self, session_id: str) -> bool:
        with self._read() as conn:
            return ends.retired(conn, session_id)

    def first_generation(self, chain: GenerationChain, *, pinned: PinnedIdentity | None = None,
                         start: int = 0) -> GenerationPick:
        derive = _derive(chain)
        generation = start
        with self._read(snapshot=True) as conn:
            while True:
                sid = derive(generation)
                if not ends.retired(conn, sid):
                    row = ends.generation_row(conn, sid)
                    return GenerationPick(generation=generation, session_id=sid, row=None if row is None else
                                          GenerationRow(title=row[0], source=row[1], archived=row[2]))
                if pinned is not None and ends.holds_tombstone(conn, sid, pinned.principal_id, pinned.request_id):
                    return GenerationPick(generation=generation, session_id=sid, row=None)
                generation += 1

    def expiring_retirements(self, session_ids: Sequence[str]) -> set[str]:
        with self._read() as conn:
            return ends.expiring_retirements(conn, session_ids)

    def viewer_close(self, session_id: str) -> str | None:
        with self._read() as conn:
            return ends.stored_close(conn, session_id)

    def viewer_closes(self) -> list[tuple[str, str]]:
        with self._read() as conn:
            return ends.stored_closes(conn)

    def pending_ledger_status(self, session_key: str) -> str | None:
        with self._read() as conn:
            return ends.pending_status(conn, session_key)

    def delete_footprint(self, session_id: SessionId, owner: OwnerRule | None) -> DeleteFootprint:
        with self._read(snapshot=True) as conn:
            targets = delete_targets(conn, str(session_id), owner)
            children = footprint_children(conn, targets)
        return DeleteFootprint(targets=tuple(SessionId(sid) for sid in targets),
                               children=tuple(SessionId(sid) for sid in children))


register_repository("runtime", SQLiteV2SessionRuntimeRepository, {"authority_fences": True})
