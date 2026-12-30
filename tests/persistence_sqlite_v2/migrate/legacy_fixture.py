"""A tiny legacy store built by main's own legacy provider, holding one example of every shape the migration
must carry. Each shape is named by a canary token in its content so a test can find it on either side.

``build(home)`` writes ``home/state.db`` through ``persistence_assembly.open_persistence`` with no provider configured
(the legacy ``sqlite`` provider), then plants with raw SQL only the shapes no current verb writes: an ambiguous flag
pair (X row), the display slots of ``legacy_rows.DISP`` and the rows of the families carried column for column
(``legacy_rows``). It returns the session ids by shape.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import persistence_assembly
from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, SessionLineageKind
from persistence.conversation.usage import BillingRoute, TokenCounts, UsageDelta

from . import legacy_ledgers, legacy_rows

__all__ = ["SHAPES", "build", "connect"]

T0 = 1_760_000_000.0

# shape -> session ids (segment ids) it plants
SHAPES = {
    "fold": ("fold-a", "fold-b"),
    "nofold_c": ("c-root", "c-k1", "c-k2"),
    "nofold_d": ("d-root", "d-k"),
    "nofold_e": ("e-root", "e-k"),
    "branch": ("lin-root", "lin-branch", "lin-delegate", "lin-reset"),
    "rewind": ("rw",),
    "compact": ("cp",),
    "xrow": ("xr",),
    "big": ("big",),
    "react": ("re",),
    "usage": ("us",),
    "meta": ("meta",),
    "display": (legacy_rows.DISP,),
}

BIG_TEXT = "BIGCANARY " + "x" * 9300
# Past sqlite-v2's 64 KiB spill size: the body goes to payloads.db, the part keeps a preview.
HUGE_TEXT = "HUGECANARY " + "z" * 70_000


def connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), isolation_level=None)
    conn.row_factory = sqlite3.Row
    return conn


def _msg(role: str, content, at: float, **kw) -> NewMessage:
    # The writer stamps the wall clock: rows and session ends then order as they happened, which the fold
    # predicate's "empty when the parent's compression end landed" reads (``at`` only names the shape's place).
    del at
    return NewMessage(role=role, content=content, **kw)


def _turn(handle, sid: str, word: str, at: float) -> None:
    handle.messages.append(SessionId(sid), _msg("user", f"{word} question", at))
    handle.messages.append(SessionId(sid), _msg("assistant", f"{word} answer", at + 1))


def build(home: Path) -> dict[str, tuple[str, ...]]:
    """Write the fixture store at ``home/state.db``; returns ``SHAPES``."""
    home.mkdir(parents=True, exist_ok=True)
    with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=home), eager=True) as h:
        new = h.sessions.create
        # A foldable compression chain: the child is empty when the parent's compression end lands.
        new(NewSession(session_id=SessionId("fold-a"), source="cli", model="m1", system_prompt="sp-a"))
        _turn(h, "fold-a", "foldalpha", T0)
        h.sessions.end(SessionId("fold-a"), "compression")
        new(NewSession(session_id=SessionId("fold-b"), source="cli", parent_session_id=SessionId("fold-a"),
                       model="m1"))
        _turn(h, "fold-b", "foldbeta", T0 + 10)
        # (c) two compression continuations of one parent.
        new(NewSession(session_id=SessionId("c-root"), source="cli"))
        _turn(h, "c-root", "ccanary", T0 + 20)
        h.sessions.end(SessionId("c-root"), "compression")
        for k, at in (("c-k1", T0 + 30), ("c-k2", T0 + 40)):
            new(NewSession(session_id=SessionId(k), source="cli", parent_session_id=SessionId("c-root")))
            _turn(h, k, f"ccanary{k[-1]}", at)
        # (d) the continuation's origin differs from its parent's.
        new(NewSession(session_id=SessionId("d-root"), source="telegram", chat_id="chat-1", session_key="sk-d"))
        _turn(h, "d-root", "dcanary", T0 + 50)
        h.sessions.end(SessionId("d-root"), "compression")
        new(NewSession(session_id=SessionId("d-k"), source="cli", parent_session_id=SessionId("d-root")))
        _turn(h, "d-k", "dkcanary", T0 + 60)
        # (e) the continuation held a row before the parent's compression end landed.
        new(NewSession(session_id=SessionId("e-root"), source="cli"))
        _turn(h, "e-root", "ecanary", T0 + 70)
        new(NewSession(session_id=SessionId("e-k"), source="cli", parent_session_id=SessionId("e-root")))
        h.messages.append(SessionId("e-k"), _msg("user", "ekcanary early", T0 + 71))
        h.sessions.end(SessionId("e-root"), "compression")
        # Lineage children of every marker kind.
        new(NewSession(session_id=SessionId("lin-root"), source="cli"))
        h.sessions.set_title(SessionId("lin-root"), "Lineage root")
        h.sessions.set_title(SessionId("fold-b"), "Fold tip")
        _turn(h, "lin-root", "lincanary", T0 + 80)
        for sid, kind in (("lin-branch", SessionLineageKind.BRANCH), ("lin-delegate", SessionLineageKind.DELEGATE),
                          ("lin-reset", SessionLineageKind.RESET)):
            new(NewSession(session_id=SessionId(sid), source="cli", parent_session_id=SessionId("lin-root"),
                           lineage_kind=kind))
            _turn(h, sid, f"{sid.replace('-', '')}canary", T0 + 90)
        # Rewound runs.
        new(NewSession(session_id=SessionId("rw"), source="cli"))
        _turn(h, "rw", "rwkeep", T0 + 100)
        _turn(h, "rw", "rwgone", T0 + 110)
        h.messages.rewind_user_turn(SessionId("rw"), -1)
        # A compaction with its summary row.
        new(NewSession(session_id=SessionId("cp"), source="cli"))
        _turn(h, "cp", "cpold", T0 + 120)
        h.messages.compact(SessionId("cp"), [
            _msg("user", "cpsummary of earlier turns", T0 + 125, compressed_summary=True),
            _msg("user", "cptail question", T0 + 126)])
        # An ambiguous flag pair (only an older build wrote it).
        new(NewSession(session_id=SessionId("xr"), source="cli"))
        _turn(h, "xr", "xrcanary", T0 + 130)
        # A 9 KiB tool result and a 9 KiB tool_calls array.
        new(NewSession(session_id=SessionId("big"), source="cli"))
        h.messages.append(SessionId("big"), _msg("user", "bigcanary run it", T0 + 140))
        call = {"id": "call-big", "type": "function", "function": {"name": "terminal",
                                                                   "arguments": json.dumps({"cmd": "y" * 9300})}}
        h.messages.append(SessionId("big"), _msg("assistant", "", T0 + 141, tool_calls=(call,)))
        h.messages.append(SessionId("big"), _msg("tool", BIG_TEXT, T0 + 142, tool_call_id="call-big",
                                                 tool_name="terminal"))
        # Reactions, one of them taken.
        new(NewSession(session_id=SessionId("re"), source="cli"))
        first = h.messages.append(SessionId("re"), _msg("user", "recanary hello", T0 + 150))
        h.messages.append(SessionId("re"), _msg("assistant", "recanary reply", T0 + 151))
        h.messages.set_reaction(SessionId("re"), first, "👍", author="user")
        h.messages.take_unseen_reactions(SessionId("re"), author="user")
        h.messages.set_reaction(SessionId("re"), first, "🎉", author="bot")
        # Usage: attribution rows, absolute counters and a billing route.
        new(NewSession(session_id=SessionId("us"), source="cli", model="m-us"))
        _turn(h, "us", "uscanary", T0 + 160)
        h.usage.queue_usage(SessionId("us"), UsageDelta(
            tokens=TokenCounts(input_tokens=100, output_tokens=20), api_call_count=2, estimated_cost_usd=0.25,
            route=BillingRoute(model="m-us", billing_provider="prov", billing_base_url="https://u", billing_mode="api")))
        h.usage.flush_usage()
        h.usage.record_auxiliary_usage(SessionId("us"), "title_generation", model="m-aux",
                                       tokens=TokenCounts(input_tokens=7), estimated_cost_usd=0.01)
        # Display metadata naming a gateway input owner, inline and past the spill size; a tool result past it.
        new(NewSession(session_id=SessionId("meta"), source="cli"))
        h.messages.append(SessionId("meta"), _msg("user", "metacanary small", T0 + 170,
                                                  display_metadata={"gateway_input_owner": "owner-a"}))
        h.messages.append(SessionId("meta"), _msg("user", "metacanary big", T0 + 171,
                                                  display_metadata={"gateway_input_owner": "owner-b",
                                                                    "blob": "m" * 70_000}))
        huge = {"id": "call-huge", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
        h.messages.append(SessionId("meta"), _msg("assistant", "", T0 + 172, tool_calls=(huge,)))
        h.messages.append(SessionId("meta"), _msg("tool", HUGE_TEXT, T0 + 173, tool_call_id="call-huge",
                                                  tool_name="terminal"))
        # Residual and typed state_meta keys.
        h.state_meta.set("last_auto_prune", "garbage")
        h.state_meta.set("last_vacuum", "")
        h.state_meta.set("some.unknown.key", "kept verbatim")
        h.state_meta.set("goal:fold-a", json.dumps({"status": "active", "goal": "g"}))
        h.state_meta.set("heartbeat:cp", "")
        # A route naming a session that is gone.
        h.routing.upsert_routing_entry("agent:main:telegram:dm:1", json.dumps({"session_id": "gone-session"}))
        h.routing.upsert_routing_entry("agent:main:cli:x", json.dumps({"session_id": "rw", "n": 1}))
        # The authority ledgers (admissions, tombstones, receipts, delegations): ids in ``legacy_ledgers.LEDGERS``.
        legacy_ledgers.plant(h)
        new(NewSession(session_id=SessionId(legacy_rows.DISP), source="cli"))
    with closing(connect(home / "state.db")) as conn:
        conn.execute("UPDATE messages SET active = 1, compacted = 1 WHERE id = "
                     "(SELECT MAX(id) FROM messages WHERE session_id = 'xr')")
        conn.execute("BEGIN")
        legacy_rows.plant(conn, T0 + 180)
        conn.execute("COMMIT")
    return SHAPES
