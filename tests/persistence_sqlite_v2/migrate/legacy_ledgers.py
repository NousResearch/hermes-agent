"""The authority ledgers of the legacy fixture store, written through main's own legacy repositories.

``plant(h)`` runs inside ``legacy_fixture.build``'s ``open_persistence`` block, after the transcript shapes.
It plants admissions in every state (one queued on the folded segment ``fold-b``), a deleted session's terminal
tombstones, mutation receipts, local creation receipts (one binding a legacy unrouted row), a history-control claim
and coordinator delegation rows in every delivery state. Every row comes from a verb; no raw SQL is used.

Only admissions on ``fold-b`` touch the existing shapes: ``fold-a`` holds none, so ``fold-b`` stays foldable.
"""

from __future__ import annotations

from typing import Any

from persistence import DelegationId, SessionId
from persistence.authority import runtime as rt
from persistence.authority.bindings import NewSessionBinding
from persistence.authority.coordination import OwnerStamp
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession

__all__ = ["LEDGERS", "plant"]

PRINCIPAL = "user-1"
PROFILE = "default"
CREATED_AT = "2026-09-16T10:00:00+00:00"
OWNER = OwnerStamp(pid=4242, started_at=777)
BIG_REPLY = "ADBIGCANARY " + "r" * 9300

# family -> ids it plants (session ids, or delegation ids for "delegations")
LEDGERS: dict[str, tuple[str, ...]] = {
    "admissions": ("ad-main", "fold-b"),
    "tombstone": ("ad-gone",),
    "mutation": ("ad-main", "hc-old"),
    "local": ("lp-new", "lp-old"),
    "history_control": ("hc-old",),
    "delegations": ("dl-running", "dl-delivered", "dl-pending", "dl-dropped"),
}


def _settled(reply: str) -> dict[str, Any]:
    """A result the legacy ``encode_result`` stores with its ``_stored`` envelope (closing message == reply)."""
    messages = [{"role": "user", "content": "adcanary ask"}, {"role": "assistant", "content": reply}]
    return {"result": {"final_response": reply, "messages": messages}}


def _admit(h, epoch: int, sid: str, request_id: str):
    record, _created = h.admissions.admit(epoch=epoch, principal_id=PRINCIPAL, session_id=sid, request_id=request_id,
                                          payload={"text": f"{request_id} adcanary"})
    return record


def _run(h, epoch: int, sid: str, request_id: str, outcome: str, result: dict[str, Any] | None = None) -> str:
    """Admit, claim and settle one turn; returns the admission id."""
    record = _admit(h, epoch, sid, request_id)
    claimed = h.admissions.claim(epoch=epoch, session_id=sid)
    h.admissions.settle(epoch=epoch, admission_id=claimed.admission_id, generation=claimed.generation,
                        outcome=outcome, result=result)
    return record.admission_id


def _admissions(h, epoch: int) -> None:
    h.sessions.create(NewSession(session_id=SessionId("ad-main"), source="cli"))
    _run(h, epoch, "ad-main", "ad-done", "completed", _settled("adcanary done reply"))
    _run(h, epoch, "ad-main", "ad-big", "completed", _settled(BIG_REPLY))
    # A result whose reply is no closing message (stored without the envelope); with three more the result step
    # needs two chunks at the test chunk size.
    _run(h, epoch, "ad-main", "ad-plain", "interrupted", {"result": {"final_response": "adcanary partial"}})
    # mark_unknown needs a started row: the turn's outcome is lost, not settled.
    _admit(h, epoch, "ad-main", "ad-lost")
    lost = h.admissions.claim(epoch=epoch, session_id="ad-main")
    h.admissions.mark_unknown(epoch=epoch, admission_id=lost.admission_id, generation=lost.generation)
    cancelled = _admit(h, epoch, "ad-main", "ad-cancel")
    h.admissions.cancel(epoch=epoch, admission_id=cancelled.admission_id)
    _admit(h, epoch, "ad-main", "ad-queued")
    # The folded segment's one admission: queued after fold-b exists, fold-a holds none.
    _admit(h, epoch, "fold-b", "ad-fold")


def _tombstone(h, epoch: int) -> None:
    """A deleted session with settled turns: retirement keeps compacted results and writes terminal receipts."""
    h.sessions.create(NewSession(session_id=SessionId("ad-gone"), source="cli"))
    _run(h, epoch, "ad-gone", "gone-1", "completed", _settled("adgonecanary reply"))
    _run(h, epoch, "ad-gone", "gone-2", "failed")
    row = h.sessions.get(SessionId("ad-gone"))
    h.runtime.mutate(epoch, principal_id=PRINCIPAL, session_id="ad-gone", request_id="mut-delete",
                     expected_revision=row.runtime_revision, expected_generation=row.runtime_generation,
                     command=rt.Delete(), owner=None)


def _history_and_mutations(h, epoch: int) -> None:
    """A rename receipted on ad-main, then a rename of unbound legacy history that claims it (history control)."""
    row = h.sessions.get(SessionId("ad-main"))
    h.runtime.mutate(epoch, principal_id=PRINCIPAL, session_id="ad-main", request_id="mut-rename",
                     expected_revision=row.runtime_revision, command=rt.Rename("adcanary renamed"), owner=None)
    h.sessions.create(NewSession(session_id=SessionId("hc-old"), source="cli"))
    h.messages.append(SessionId("hc-old"), NewMessage(role="user", content="hccanary old history"))
    row = h.sessions.get(SessionId("hc-old"))
    actor = rt.HistoryActor(PROFILE, PRINCIPAL, None, True)
    h.runtime.mutate(epoch, principal_id=PRINCIPAL, session_id="hc-old", request_id="mut-claim",
                     expected_revision=row.runtime_revision, command=rt.Archive(True),
                     history=rt.ClaimHistory(actor), owner=None)


def _binding(sid: str, request_id: str, legacy: bool) -> NewSessionBinding:
    route = f"agent:main:local:{sid}"
    entry = {"session_key": route, "session_id": sid, "created_at": CREATED_AT, "updated_at": CREATED_AT,
             "origin": {"chat_id": sid, "chat_type": "dm", "user_id": PRINCIPAL, "platform": "local"}}
    policy = {"source": "cli", "model": "m-local", "cwd": "/workspace", "request_json": f'{{"r":"{request_id}"}}'}
    return NewSessionBinding(profile_id=PROFILE, principal_id=PRINCIPAL, request_id=request_id,
                             session_id=SessionId(sid), route=route, entry=entry, policy=policy, created_source="cli",
                             legacy_session_id=sid if legacy else None,
                             lineage=(SessionId(sid),) if legacy else None)


def _local(h, epoch: int) -> None:
    """A fresh local reservation, and the legacy arm binding an unrouted row (``gateway.local_legacy.v1:``)."""
    h.bindings.reserve(epoch=epoch, binding=_binding("lp-new", "lp-create", legacy=False), owner=None)
    h.sessions.create(NewSession(session_id=SessionId("lp-old"), source="tui"))
    h.messages.append(SessionId("lp-old"), NewMessage(role="user", content="lpcanary legacy row"))
    h.bindings.reserve(epoch=epoch, binding=_binding("lp-old", "lp-adopt", legacy=True), owner=None)


def _delegations(h) -> None:
    """Coordinator rows (owner_execution_id NULL): running, delivered, pending delivery, dropped."""
    coord = h.coordination
    for did in LEDGERS["delegations"]:
        coord.record_delegation_dispatch(delegation_id=DelegationId(did), origin_session="agent:main:cli:x",
                                         origin_ui_session_id="ui-1", parent_session_id=SessionId("ad-main"),
                                         dispatched_at=1_760_000_500.0, owner=OWNER,
                                         task={"goal": f"{did} dlcanary"}, origin_session_id="ad-main")
    for did, state in (("dl-delivered", "completed"), ("dl-pending", "completed"), ("dl-dropped", "failed")):
        coord.record_delegation_completion(delegation_id=DelegationId(did), state=state, completed_at=1_760_000_600.0,
                                           event={"delegation_id": did, "status": state},
                                           result={"status": state, "summary": f"{did} dlcanary"})
    for did, verb in (("dl-delivered", coord.complete_delivery), ("dl-dropped", coord.drop_delivery)):
        assert coord.claim_delivery(delegation_id=DelegationId(did), claim_id=f"claim-{did}")
        assert verb(delegation_id=DelegationId(did), claim_id=f"claim-{did}")


def plant(h) -> dict[str, tuple[str, ...]]:
    """Write every authority ledger family through ``h``; returns ``LEDGERS``."""
    epoch = h.runtime.begin_epoch(instance_id="fixture-ledgers")
    _admissions(h, epoch)
    _tombstone(h, epoch)
    _history_and_mutations(h, epoch)
    _local(h, epoch)
    _delegations(h)
    return LEDGERS
