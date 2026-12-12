"""``hermes sessions repair-profiles`` — settle crossed-profile durable state across every store.

The per-profile store model (#88734) and the identity fences that followed are forward-only: they
put NEW rows in the right place and refuse to widen existing damage, but nothing walks the stores
and settles what an earlier release left crossed. This does, for six kinds of crossing:

1. ``sessions.profile_name`` disagreeing with the profile in the row's own ``session_key``;
2. rows physically in the wrong store (a named profile's keys in the root ``state.db``, another
   profile's keys in ``profiles/<p>/state.db``) — moved to the owning profile's store;
3. ``parent_session_id`` crossing namespaces — severed (the child's own identity is untouched);
4. ``gateway_routing`` rows in a named profile's store (the routing index lives in the gateway's
   home; #66887 copied every profile's rows into whichever store was scoped) — moved to the routing
   store when absent there, dropped otherwise — and root rows for a namespace no profile claims;
5. profile-less Telegram topic bindings and ``gateway_voice_mode.json`` entries owned by a
   non-default bot — relabelled from the evidence of the rows themselves;
6. ``sessions.json`` mirror entries whose key namespace no served profile claims — dropped, since
   the legacy import re-injects any key the routing DB lacks on every boot.

Legacy ``agent:main:`` rows inside a named profile's store are reported but NOT repaired unless
``--legacy-main`` says how: they are either a standalone (pre-multiplex) gateway's own history that
must be rekeyed to ``agent:<p>:`` (the #113884 incident), or a default-profile chat that leaked in
under a scoped write (#102157) and must move to the root store. The row carries no evidence that
tells the two apart, and guessing wrong hands a conversation to the other bot. ``--legacy-main ask``
turns the decision into a per-row prompt (key, title, first-message preview) for the two cases the
plain report refuses, standalone-profile islands included — the operator decides from the row's own
content instead of being locked out.

Report-only by default. ``--apply`` refuses while a gateway owning any touched store is live (it
holds the routing index in memory and writes it back), takes a quick snapshot of every store it
will mutate, and is idempotent: a second run finds nothing.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

_LEGACY_MAIN_CHOICES = ("report", "rekey", "move", "ask")
_VOICE_MODE_FILE = "gateway_voice_mode.json"


@dataclass(frozen=True)
class Store:
    """One profile's ``state.db``; ``routing`` marks the store that owns the multiplexer's index."""
    profile: str
    home: Path
    routing: bool = False

    @property
    def db_path(self) -> Path:
        from persistence_assembly import profile_scope, store_location
        loc = store_location(profile_scope(home=self.home))
        assert loc is not None
        return loc


@dataclass
class Finding:
    kind: str
    store: str
    subject: str
    detail: str
    action: Optional[str] = None      # what --apply does; None = report only
    reason: Optional[str] = None      # why it is report only
    _fix: Optional[Callable[[_Session], dict[str, int]]] = field(default=None, repr=False, compare=False)
    _ctx: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def repairable(self) -> bool:
        return self._fix is not None

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "store": self.store, "subject": self.subject, "detail": self.detail,
                "action": self.action, "reason": self.reason}


class _Session:
    """Open store handles for one run; every store opened at most once, all released at the end."""

    def __init__(self, *, read_only: bool) -> None:
        self.read_only = read_only
        self._dbs: dict[Path, Any] = {}

    def db(self, store: Store):
        """The store's crossed-profile repair handle. Read-only runs never create a file: a live profile that has
        no ``state.db`` yet reads as empty; an apply run opens it for real when a move lands there. A backend
        without the admin capability reads as empty."""
        path = store.db_path
        if path not in self._dbs:
            from persistence.core.admin import AdminUnsupported
            from persistence_assembly import open_profile_repair, profile_scope
            repair = (open_profile_repair(profile_scope(home=store.home), read_only=self.read_only)
                      if path.exists() or not self.read_only else _EMPTY_STORE)
            self._dbs[path] = _EMPTY_STORE if isinstance(repair, AdminUnsupported) else repair
        return self._dbs[path]

    def close(self) -> None:
        self._dbs.clear()


class _EmptyStore:
    """Stand-in for a live profile whose ``state.db`` does not exist yet: nothing to find."""
    def find_crossed_profile_sessions(self, owner):
        return {"mislabelled": [], "foreign": [], "crossed_parents": []}

    def find_profile_less_telegram_topic_rows(self):
        return []

    def list_gateway_routing_rows(self):
        return []

    def stale_legacy_receipt_ids(self, profile):
        return []

    def key_profiles_for_chat(self, platform, chat_id):
        return set()

    def legacy_main_session_briefs(self, ids):
        return {}

    def session_key_profiles(self):
        return {}


_EMPTY_STORE = _EmptyStore()

# Reason marker for a routing row whose target session is itself a planned legacy_main row: the
# session's answer decides it (a session rekey renames the routing rows that point at it).
_FOLLOWS_SESSION = "follows its target session's decision; no separate answer"
_ORPHAN_ROUTE = "target session is absent from this store; nothing to rekey it to"


def _routing_rows_not_askable(plan: RepairPlan) -> set[tuple[str, str]]:
    """(store, subject) pairs of routing rows the ask prompt must not ask about: ones that follow
    their target session's own decision, and ones whose target session is gone (nothing to
    rename onto). Keyed by store: two profile stores can hold the same row (a copied state.db),
    and one store's non-askable copy must not silence the other's."""
    return {(f.store, f.subject) for f in plan.findings
            if f.kind == "routing_legacy_main"
            and (f.reason == _FOLLOWS_SESSION
                 or (f.reason or "").startswith(_ORPHAN_ROUTE))}


def _legacy_routes_pointing_at(plan: RepairPlan, session, store: Store, sid: str) -> list[str]:
    """``agent:main:`` routes in this store whose entry_json names *sid* under a different key:
    the entry_json-only evidence the session rekey verb does not cover (it renames only routes
    equal to the session's own key or ``agent:main:local:dm:<sid>``)."""
    keys = []
    for entry in plan._routing_rows_for(session, store):
        key = str(entry.get("session_key") or "")
        if not key.startswith("agent:main:"):
            continue
        try:
            if json.loads(entry.get("entry_json") or "{}").get("session_id") == sid:
                keys.append(key)
        except (TypeError, ValueError):
            continue
    return keys


def _rekey_session_fix(store: Store, sid: str, extra_routes: list[str]):
    """The fix for one legacy session row: rekey the session, plus any entry_json routes pointing
    at it that the verb alone would leave behind. Idempotent: both verbs filter to ``agent:main:``
    keys, so a second run over renamed rows is a no-op."""
    def _fix(s: _Session) -> dict[str, int]:
        db = s.db(store)
        out = {"rekeyed": db.rekey_legacy_main_sessions([sid], store.profile)}
        if extra_routes:
            out["routing_rekeyed"] = db.rekey_legacy_main_routing_rows(extra_routes, store.profile)
        return out
    return _fix


def _ask_rekey_fix(finding: Finding, store: Store):
    """The fix behind an ``ask``-answered r: a routing row renames its route; a session row
    rekeys the session plus its entry_json routes."""
    if finding.kind == "routing_legacy_main":
        route_key = finding._ctx["route_key"]
        return lambda s: {"routing_rekeyed": s.db(store).rekey_legacy_main_routing_rows(
            [route_key], store.profile)}
    return _rekey_session_fix(store, finding._ctx["sid"], finding._ctx.get("extra_routes", []))


def _rekey_stale_receipt(db, sid: str, profile: str) -> dict[str, int]:
    """Align one stale receipt. ``rekey_legacy_main_sessions`` counts only session rows it renamed
    (none here: the row moved already); its transaction rewrites every ``agent:main:`` route in
    *sid*'s receipts, and ``--apply`` runs with no gateway owning the store, so the planned stale
    receipt is the one rewritten."""
    db.rekey_legacy_main_sessions([sid], profile)
    return {"receipts_rekeyed": 1}


# ── enumeration ───────────────────────────────────────────────────────────────

def enumerate_stores() -> list[Store]:
    """Default root plus every live named profile (a live profile claims its namespace whether or not
    it has written a ``state.db`` yet). The root store owns the routing index: the multiplexer's
    ``_routing_home`` is its launch home, the root."""
    from hermes_cli.profiles import _get_default_hermes_home, _iter_named_profile_dirs
    root = _get_default_hermes_home()
    stores = [Store("default", root, routing=True)]
    stores.extend(Store(entry.name, entry) for entry in _iter_named_profile_dirs())
    return stores


def _gateway_multiplexes(root: Path) -> bool:
    """Does the default gateway serve every profile? Same reader as every other CLI surface: the live
    record, else the explicit flag, else False — an unset flag is a verdict only the gateway reaches,
    and guessing "yes" would uproot a standalone gateway's own routing index."""
    from hermes_cli.gateway_multiplex_mode import default_gateway_multiplexes
    try:
        return default_gateway_multiplexes(root)
    except Exception:
        return False


def live_gateway_homes(stores: Iterable[Store]) -> list[tuple[str, int]]:
    from gateway.status import live_gateway_pid_for_home
    live = []
    for store in stores:
        pid = live_gateway_pid_for_home(store.home)
        if pid is not None:
            live.append((store.profile, pid))
    return live


# ── scan ──────────────────────────────────────────────────────────────────────

class RepairPlan:
    def __init__(self, stores: list[Store], *, legacy_main: str = "report",
                 include_standalone: bool = False) -> None:
        if legacy_main not in _LEGACY_MAIN_CHOICES:
            raise ValueError(f"legacy_main must be one of {_LEGACY_MAIN_CHOICES}")
        self.stores = stores
        self.by_profile = {s.profile: s for s in stores}
        self.claimed: set[str] = set(self.by_profile)
        self.routing_store = next((s for s in stores if s.routing), None)
        self.legacy_main = legacy_main
        self.include_standalone = include_standalone
        self.multiplexes = _gateway_multiplexes(self.routing_store.home) if self.routing_store else False
        from hermes_cli.profiles import profile_is_standalone
        # A profile that still opts out of the host multiplexer is an island: its agent:main rows
        # and routing index are its own live gateway's state, never strays for this command.
        # `include_standalone` is the operator's explicit claim that a rekey run may open the
        # island's own rows (evidence-gated; see _plan_legacy_main_row).
        self.standalone_profiles = {
            s.profile: s.profile != "default" and profile_is_standalone(s.home) for s in stores}
        self.findings: list[Finding] = []
        self._moves: dict[tuple[Path, Path], _MoveBatch] = {}
        self._routing_rows: dict[str, list[dict[str, Any]]] = {}
        self._session_key_profiles: dict[str, dict[str, str]] = {}

    # -- helpers --
    def _add(self, finding: Finding) -> None:
        self.findings.append(finding)

    @property
    def repairable(self) -> list[Finding]:
        return [f for f in self.findings if f.repairable]

    # -- scan --
    def scan(self, session: _Session) -> RepairPlan:
        for store in self.stores:
            self._scan_sessions(session, store)
            self._scan_topics(session, store)
        for store in self.stores:
            self._scan_routing(session, store)
        if self.routing_store is not None:
            self._scan_voice_modes(session, self.routing_store)
            self._scan_sessions_json(self.routing_store)
        return self

    def _scan_sessions(self, session: _Session, store: Store) -> None:
        db = session.db(store)
        crossed = db.find_crossed_profile_sessions(store.profile)
        moving: set[str] = set()
        held = _ledgered_lineages([r for r in crossed["foreign"] if self._would_move(store, r)])
        for row in crossed["foreign"]:
            if row["id"] in held:
                moving.add(row["id"])  # neither relabelled nor severed in place: it is a stray
                self._add(Finding(
                    "wrong_store", store.profile, row["id"],
                    f"key {row['session_key']!r} ({row['message_count']} messages) sits in the "
                    f"{store.profile} store", reason=held[row["id"]]))
                continue
            self._plan_foreign_row(session, store, row, moving)
        self._plan_stale_receipts(db, store)
        for row in crossed["mislabelled"]:
            if row["id"] in moving:
                continue  # the move stamps the right label
            if store.profile != "default" and row["session_key"].startswith("agent:main:"):
                # The named profile may own this standalone gateway's legacy chat.
                # Never relabel it to default without an explicit legacy-main decision.
                continue
            self._add(Finding(
                "mislabelled", store.profile, row["id"],
                f"profile_name={row['profile_name']!r} but key {row['session_key']!r} belongs to "
                f"{row['key_profile']!r}", action=f"relabel to {row['key_profile']!r}",
                _fix=lambda s, st=store, sid=row["id"]: {
                    "relabelled": s.db(st).relabel_sessions_to_key_profile([sid])}))
        for row in crossed["crossed_parents"]:
            if row["id"] in moving:
                continue  # the import drops a parent that is not in the target store
            self._add(Finding(
                "crossed_parent", store.profile, row["id"],
                f"{row['key_profile']!r} row inherits from parent {row['parent_session_id']} keyed under "
                f"{row['parent_profile']!r}", action="sever parent_session_id",
                _fix=lambda s, st=store, sid=row["id"]: {"severed": s.db(st).sever_crossed_parents([sid])}))

    def _would_move(self, store: Store, row: dict[str, Any]) -> bool:
        """Mirror of :meth:`_plan_foreign_row`: does the plan copy this row to another store?"""
        if row["key_profile"] == "default" and store.profile != "default":
            if self.standalone_profiles.get(store.profile, False):
                return False
            return self.legacy_main == "move" and self.routing_store is not None
        return row["key_profile"] in self.claimed

    def _plan_foreign_row(self, session, store: Store, row: dict[str, Any], moving: set[str]) -> None:
        key_profile, sid = row["key_profile"], row["id"]
        detail = f"key {row['session_key']!r} ({row['message_count']} messages) sits in the {store.profile} store"
        if key_profile == "default" and store.profile != "default":
            self._plan_legacy_main_row(session, store, row, moving)
            return
        if key_profile not in self.claimed:
            self._add(Finding(
                "unclaimed_namespace", store.profile, sid, detail,
                reason=f"no live profile named {key_profile!r}; create it, then rerun, or "
                       f"`hermes profile migrate-identity {key_profile} <target>`"))
            return
        moving.add(sid)
        self._add(Finding(
            "wrong_store", store.profile, sid, detail, action=f"move to the {key_profile} store",
            _fix=self._move_batch(store, self.by_profile[key_profile]).fix_for(sid)))

    def _plan_stale_receipts(self, db, store: Store) -> None:
        """Receipts an older ``--legacy-main rekey`` left on ``agent:main:`` while their row moved
        on: the row already says whose chat it is, so aligning the receipt is not a choice. Resume
        reads past them, but every write (reset, compression) rereads the stored receipt."""
        if store.profile == "default" or self.standalone_profiles.get(store.profile, False):
            return
        for sid in db.stale_legacy_receipt_ids(store.profile):
            self._add(Finding(
                "stale_receipt", store.profile, sid,
                f"session row is on agent:{store.profile}: but its receipt still routes agent:main:",
                action=f"rekey the receipt to agent:{store.profile}:",
                _fix=lambda s, st=store, i=sid: _rekey_stale_receipt(s.db(st), i, st.profile)))

    def _routing_rows_for(self, session, store: Store) -> list[dict[str, Any]]:
        """The store's routing index rows, read once per store (cache shared by the evidence
        check and the route collectors)."""
        if store.profile not in self._routing_rows:
            try:
                self._routing_rows[store.profile] = session.db(store).list_gateway_routing_rows()
            except Exception:
                # A store that cannot answer keeps its rows report-only; the traceback names it.
                logger.exception("repair-profiles: could not read routing rows for %s", store.profile)
                self._routing_rows[store.profile] = []
        return self._routing_rows[store.profile]

    def _routing_evidence(self, session, store: Store, row: dict[str, Any]) -> bool:
        """Does the store's own routing index route this legacy row? One routing entry naming the
        row (by key or by the entry's session id) says the standalone gateway itself sent traffic
        here: the profile's own history, not a leaked default chat. Rows read once per store."""
        for entry in self._routing_rows_for(session, store):
            if entry.get("session_key") == row["session_key"]:
                return True
            try:
                if json.loads(entry.get("entry_json") or "{}").get("session_id") == row["id"]:
                    return True
            except (TypeError, ValueError):
                continue
        return False

    def _plan_legacy_main_row(self, session, store: Store, row: dict[str, Any], moving: set[str]) -> None:
        if self.standalone_profiles.get(store.profile, False):
            # The store belongs to a profile that still runs its own gateway: agent:main is the
            # namespace its own standalone launcher minted, not a default-profile leak. The
            # operator opens it explicitly: per-row via `--legacy-main ask` (the operator's
            # decision is the evidence there), or in bulk via
            # `--legacy-main rekey --include-standalone` — the latter evidence-gated to rows the
            # store's own routing index routes (its own history, never a stray).
            if self.legacy_main == "ask":
                self._add(Finding(
                    "legacy_main", store.profile, row["id"],
                    f"legacy agent:main key {row['session_key']!r} ({row['message_count']} messages) "
                    f"in the standalone {store.profile} store",
                    reason="awaiting operator decision; --json and non-interactive runs keep it",
                    _ctx={"sid": row["id"],
                          "extra_routes": _legacy_routes_pointing_at(self, session, store, row["id"])}))
            elif self.legacy_main == "rekey" and self.include_standalone:
                if not self._routing_evidence(session, store, row):
                    self._add(Finding(
                        "legacy_main", store.profile, row["id"],
                        f"legacy agent:main key {row['session_key']!r} ({row['message_count']} messages) "
                        f"in the standalone {store.profile} store",
                        reason="no routing row in this store names this session: --include-standalone "
                               "rekeys only rows the standalone gateway's own index routes"))
                    return
                sid = row["id"]
                extra = _legacy_routes_pointing_at(self, session, store, sid)
                self._add(Finding(
                    "legacy_main", store.profile, sid,
                    f"legacy agent:main key {row['session_key']!r} ({row['message_count']} messages) "
                    f"in the standalone {store.profile} store, routed by this store's own index",
                    action=f"rekey to agent:{store.profile}:",
                    _fix=_rekey_session_fix(store, sid, extra),
                    _ctx={"sid": sid, "extra_routes": extra}))
            return
        sid = row["id"]
        detail = (f"legacy default-namespace key {row['session_key']!r} ({row['message_count']} messages) "
                  f"in the {store.profile} store")
        if self.legacy_main == "ask":
            self._add(Finding(
                "legacy_main", store.profile, sid, detail,
                reason="awaiting operator decision; --json and non-interactive runs keep it",
                _ctx={"sid": sid,
                      "extra_routes": _legacy_routes_pointing_at(self, session, store, sid)}))
            return
        if self.legacy_main == "rekey":
            extra = _legacy_routes_pointing_at(self, session, store, sid)
            self._add(Finding(
                "legacy_main", store.profile, sid, detail, action=f"rekey to agent:{store.profile}:",
                _fix=_rekey_session_fix(store, sid, extra),
                _ctx={"sid": sid, "extra_routes": extra}))
        elif self.legacy_main == "move" and self.routing_store is not None:
            moving.add(sid)
            self._add(Finding(
                "legacy_main", store.profile, sid, detail, action="move to the default store",
                _fix=self._move_batch(store, self.routing_store).fix_for(sid)))
        else:
            self._add(Finding(
                "legacy_main", store.profile, sid, detail,
                reason="either a standalone gateway's own history (--legacy-main rekey) or a default "
                       "chat that leaked in (--legacy-main move); the row cannot say which"))

    def _move_batch(self, src: Store, dst: Store) -> _MoveBatch:
        return self._moves.setdefault((src.db_path, dst.db_path), _MoveBatch(src, dst))

    def _scan_topics(self, session: _Session, store: Store) -> None:
        rows = session.db(store).find_profile_less_telegram_topic_rows()
        for row in rows:
            self._add(Finding(
                "topic_profile_less", store.profile, f"chat {row['chat_id']} thread {row['thread_id']}",
                f"telegram topic binding labelled 'default' but keyed {row['session_key']!r}",
                action=f"relabel to {row['key_profile']!r}",
                _fix=lambda s, st=store, r=row: s.db(st).relabel_telegram_topic_rows([r])))

    def _plan_routing_legacy_main(self, session: _Session, store: Store, row: dict[str, Any]) -> None:
        """A legacy route the standalone gateway itself served, whose session is ALREADY on the
        profile's namespace (the migrated-store state: only the index disagrees). The rekey verb
        renames routing rows alone; the session rows it would also rewrite are absent here, so a
        session-row repair must not be planned for them."""
        subject = f"{row['session_key']} (scope {row['scope']!r})"
        try:
            pointed = json.loads(row.get("entry_json") or "{}").get("session_id")
        except (TypeError, ValueError):
            pointed = None
        if not pointed:
            self._add(Finding(
                "routing_legacy_main", store.profile, subject,
                "legacy routing row whose entry does not name a session; the evidence rule "
                "cannot classify it",
                reason="cannot tell whether the target session is this profile's; pass "
                       "--legacy-main ask to decide, or fix the entry_json first",
                _ctx={"route_key": row["session_key"]}))
            return
        session_profile = self._session_key_profiles_for(store, session).get(pointed)
        if session_profile is None:
            self._add(Finding(
                "routing_legacy_main", store.profile, subject,
                f"legacy routing row pointing at session {pointed!r}, which is not in this store",
                reason=f"{_ORPHAN_ROUTE}: the route has nothing to be renamed onto; "
                       "delete the route by hand or restore the session first",
                _ctx={"route_key": row["session_key"], "pointed": pointed}))
            return
        if session_profile != store.profile:
            # The target session exists here but on another key (typically still agent:main:):
            # its own legacy_main row carries the decision, and the session rekey renames this
            # routing row with it. Not a separate question.
            self._add(Finding(
                "routing_legacy_main", store.profile, subject,
                f"legacy routing row pointing at session {pointed!r}, which is not keyed "
                f"agent:{store.profile}: in this store",
                reason=_FOLLOWS_SESSION,
                _ctx={"route_key": row["session_key"], "pointed": pointed}))
            return
        if self.legacy_main == "rekey" and self.include_standalone:
            self._add(Finding(
                "routing_legacy_main", store.profile, subject,
                f"legacy routing row whose session already keys agent:{store.profile}: in this store",
                action=f"rekey route to agent:{store.profile}:",
                _fix=lambda s, st=store, r=row: {
                    "routing_rekeyed": s.db(st).rekey_legacy_main_routing_rows(
                        [r["session_key"]], st.profile)},
                _ctx={"route_key": row["session_key"], "pointed": pointed}))
        elif self.legacy_main == "ask":
            self._add(Finding(
                "routing_legacy_main", store.profile, subject,
                f"legacy routing row pointing at session {pointed!r}, which keys "
                f"agent:{store.profile}: in this store",
                reason="awaiting operator decision; --json and non-interactive runs keep it",
                _ctx={"route_key": row["session_key"], "pointed": pointed}))
        else:
            self._add(Finding(
                "routing_legacy_main", store.profile, subject,
                f"legacy routing row pointing at session {pointed!r}, which keys "
                f"agent:{store.profile}: in this store",
                reason="routed by this store's own index; pass --include-standalone to rekey it "
                       "with --apply, or --legacy-main ask to decide per row",
                _ctx={"route_key": row["session_key"], "pointed": pointed}))

    def _session_key_profiles_for(self, store: Store, session: _Session) -> dict[str, str]:
        """session_id -> the profile named in the row's own key, for every session row of the
        store (evidence for routing-only rekeys; read once per store)."""
        if store.profile not in self._session_key_profiles:
            self._session_key_profiles[store.profile] = session.db(store).session_key_profiles()
        return self._session_key_profiles[store.profile]

    def _scan_routing(self, session: _Session, store: Store) -> None:
        from persistence.core.keys import session_key_profile
        if self.standalone_profiles.get(store.profile, False):
            # The island owns its routing index: never move or delete its rows. An operator-driven
            # legacy-main run may rename the index's own legacy routes in place (never to another
            # store); without that intent the island stays silent, as the island contract says.
            if self.legacy_main == "ask" or (
                    self.legacy_main == "rekey" and self.include_standalone):
                for row in session.db(store).list_gateway_routing_rows():
                    if str(row.get("session_key") or "").startswith("agent:main:"):
                        self._plan_routing_legacy_main(session, store, row)
            return
        rows = session.db(store).list_gateway_routing_rows()
        for row in rows:
            key_profile = session_key_profile(row["session_key"])
            if key_profile is None:
                continue
            subject = f"{row['session_key']} (scope {row['scope']!r})"
            if store.routing:
                if key_profile not in self.claimed:
                    self._add(Finding(
                        "routing_unclaimed", store.profile, subject,
                        f"routing row for a namespace no live profile claims ({key_profile!r}); every "
                        "inbound event on it logs a missing-profile error", action="delete",
                        _fix=lambda s, st=store, r=row: {
                            "routing_deleted": s.db(st).delete_gateway_routing_rows([(r["scope"], r["session_key"])])}))
                continue
            if not row["scope"] and not (key_profile == "default" and self.legacy_main == "move"):
                # Un-scoped local/API routes live in the owning profile's store: a rekey keeps a
                # legacy route here, but a legacy-main move hands its session (and route) to default.
                continue
            if key_profile == store.profile and not self.multiplexes:
                continue  # a standalone gateway's own index lives in its own store
            routing_store = self.routing_store
            if routing_store is None:
                continue
            self._add(Finding(
                "routing_stray", store.profile, subject,
                f"routing row in the {store.profile} store; the index lives in the default store",
                action="move to the default store (existing row there wins)",
                _fix=lambda s, st=store, r=row, rs=routing_store: self._move_routing_row(s, st, rs, r)))

    def _move_routing_row(self, session: _Session, store: Store, routing_store: Store,
                          row: dict[str, Any]) -> dict[str, int]:
        """Move the row as it exists at apply time, not as the scan saw it.

        A legacy-main rekey in the same run has already renamed the key inside the source store;
        re-reading lets one pass finish both repairs instead of re-adopting the old key into the
        routing index and leaving the renamed row behind for a second run.
        """
        from session_rules.route_entries import _session_key_namespace
        candidates = [row["session_key"]]
        if candidates[0].startswith("agent:main:"):
            candidates.append(_session_key_namespace(store.profile) + candidates[0][len("agent:main"):])
        source = session.db(store)
        current = source.gateway_routing_row(row["scope"], candidates)
        if current is None:
            return {}
        adopted = session.db(routing_store).insert_gateway_routing_rows_if_absent(
            [(current["scope"], current["session_key"], current["entry_json"], current["updated_at"])])
        deleted = source.delete_gateway_routing_rows([(current["scope"], current["session_key"])])
        return {"routing_adopted": adopted, "routing_deleted": deleted}

    def _scan_voice_modes(self, session: _Session, store: Store) -> None:
        path = store.home / _VOICE_MODE_FILE
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return
        if not isinstance(data, dict):
            return
        for key in sorted(k for k in data if isinstance(k, str) and k.count(":") == 1):
            platform, chat_id = key.split(":", 1)
            owners: set[str] = set()
            for st in self.stores:
                owners |= session.db(st).key_profiles_for_chat(platform, chat_id)
            if not owners or "default" in owners:
                continue  # the default bot speaks there: the unprefixed key is its own
            if len(owners) > 1:
                self._add(Finding(
                    "voice_profile_less", store.profile, key,
                    f"voice mode entry without a profile; chat is held by {sorted(owners)}",
                    reason="more than one non-default bot speaks in this chat"))
                continue
            owner = next(iter(owners))
            self._add(Finding(
                "voice_profile_less", store.profile, key,
                f"voice mode {data[key]!r} without a profile; chat is held only by {owner!r}",
                action=f"rekey to {owner}:{key}",
                _fix=lambda s, p=path, k=key, o=owner: _rekey_voice_mode_entry(p, k, o)))

    def _scan_sessions_json(self, store: Store) -> None:
        from persistence.core.keys import session_key_profile
        path = store.home / "sessions" / "sessions.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return
        if not isinstance(data, dict):
            return
        for key in sorted(k for k in data if isinstance(k, str) and not k.startswith("_")):
            key_profile = session_key_profile(key)
            if key_profile is None or key_profile in self.claimed:
                continue
            self._add(Finding(
                "sessions_json_unclaimed", store.profile, key,
                f"sessions.json mirror entry for a namespace no live profile claims ({key_profile!r}); "
                "the legacy import re-injects it into routing on every boot", action="delete entry",
                _fix=lambda s, p=path, k=key: _drop_sessions_json_entry(p, k)))

    # -- apply --
    def apply(self, session: _Session, *, snapshot: Callable[[Store], Optional[str]]) -> dict[str, Any]:
        """Run every repairable fix; snapshots every store first. Fixes are independent and each
        re-checks its precondition, so a partial run leaves a state the next run completes."""
        snapshots = {s.profile: snapshot(s) for s in self.stores if s.db_path.exists()}
        totals: dict[str, int] = {}
        failures: list[dict[str, str]] = []
        for finding in self.repairable:
            fix = finding._fix
            assert fix is not None
            try:
                for key, count in (fix(session) or {}).items():
                    totals[key] = totals.get(key, 0) + int(count)
            except Exception as exc:  # one bad row must not abandon the rest of the plan
                from storage_user_copy import error_type_name
                logger.warning("repair-profiles: %s on %s failed", finding.kind, finding.subject, exc_info=True)
                failures.append({"kind": finding.kind, "subject": finding.subject,
                                 "error": f"{error_type_name(exc)}: {exc}"})
        return {"snapshots": snapshots, "totals": totals, "failures": failures}


class _MoveBatch:
    """Every session moving from one store to another, moved together: export all, import all
    (parents before children, so a moved child keeps its moved parent), then delete from the source.
    Row by row, deleting a parent would detach the children still waiting in the source. Copy
    precedes delete, so a crash between the two leaves a duplicate the next run settles
    (``present`` on import, then the delete). A row that fails is that row's failure alone: the
    rest of the batch still moves, and only its lineage (descendants, and the parent it still
    points at in the source) waits with it for the next run."""

    def __init__(self, src: Store, dst: Store) -> None:
        self.src, self.dst = src, dst
        self.ids: list[str] = []
        self._result: Optional[dict[str, dict[str, int]]] = None
        self._errors: dict[str, Exception] = {}

    def fix_for(self, sid: str) -> Callable[[_Session], dict[str, int]]:
        self.ids.append(sid)
        return lambda session: self._outcome(session, sid)

    def _outcome(self, session: _Session, sid: str) -> dict[str, int]:
        result = self.run(session)
        if sid in self._errors:
            raise self._errors[sid]
        return result.get(sid, {"missing": 1})

    def run(self, session: _Session) -> dict[str, dict[str, int]]:
        if self._result is not None:
            return self._result
        src_db, dst_db = session.db(self.src), session.db(self.dst)
        from persistence import SessionLedgered
        payloads: dict[str, Optional[dict[str, Any]]] = {}
        for sid in self.ids:
            try:
                payloads[sid] = src_db.export_session_for_move(sid)
            except SessionLedgered as exc:  # gained ledger rows since the scan: never copied
                self._errors[sid] = exc
        ordered = _parents_first([p for p in payloads.values() if p is not None])
        result: dict[str, dict[str, int]] = {sid: {"missing": 1} for sid, p in payloads.items()
                                             if p is None and sid not in self._errors}
        for payload in ordered:
            sid, parent = payload["session"]["id"], payload["session"].get("parent_session_id")
            if parent in self._errors:
                # Imported now, it would land without the parent and never regain the link.
                self._errors[sid] = RuntimeError(
                    f"its parent {parent} did not move; kept in the {self.src.profile} store with it")
                continue
            try:
                outcome = dst_db.import_moved_session(payload, profile_name=self.dst.profile)
            except Exception as exc:
                self._errors[sid] = exc
                continue
            if dst_db.count_messages_all(sid) < len(payload["messages"]):
                logger.warning("repair-profiles: %s copied into %s with fewer messages than the source; "
                               "source row kept", sid, self.dst.profile)
                result[sid] = {"copied_incomplete": 1}
                continue
            result[sid] = {outcome: 1}
        # Deleting a row detaches its children still in the source; a child that did not move
        # must find its parent there on the next run.
        awaited = {p["session"].get("parent_session_id") for p in ordered if p["session"]["id"] in self._errors}
        for payload in ordered:
            sid = payload["session"]["id"]
            if sid not in result or sid in awaited or "copied_incomplete" in result[sid]:
                continue
            try:
                if src_db.delete_moved_session(sid):
                    result[sid]["moved"] = 1
            except Exception as exc:
                self._errors[sid] = exc
        self._result = result
        return result


def _ledgered_lineages(foreign: list[dict[str, Any]]) -> dict[str, str]:
    """Stray rows that must stay put, each with the reason. A row the gateway ledger references
    (admissions/workers, ``ON DELETE RESTRICT``) cannot be deleted from its store, so copying it
    would leave the session in both; the stray rows linked to it by ``parent_session_id`` stay
    with it, since moving a parent detaches the child left behind and a moved child loses its
    parent. Whether a move should carry the ledger is a separate policy decision."""
    by_id = {row["id"]: row for row in foreign}
    groups: dict[str, set[str]] = {sid: {sid} for sid in by_id}
    for row in foreign:
        parent = row.get("parent_session_id")
        if parent in by_id and groups[parent] is not groups[row["id"]]:
            merged = groups[parent] | groups[row["id"]]
            for sid in merged:
                groups[sid] = merged
    held: dict[str, str] = {}
    for sid, row in by_id.items():
        anchors = sorted(m for m in groups[sid] if by_id[m].get("ledgered"))
        if row.get("ledgered"):
            held[sid] = "has gateway admission/worker history, which a move cannot carry"
        elif anchors:
            held[sid] = f"its lineage holds {anchors[0]}, which has gateway admission/worker history"
    return held


def _parents_first(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order moved sessions so every parent in the batch precedes its children (a cycle, impossible
    for a well-formed store, falls back to insertion order)."""
    pending = {p["session"]["id"]: p for p in payloads}
    ordered: list[dict[str, Any]] = []
    while pending:
        ready = [sid for sid, p in pending.items() if p["session"].get("parent_session_id") not in pending]
        if not ready:
            ready = list(pending)
        for sid in ready:
            ordered.append(pending.pop(sid))
    return ordered


def _rekey_voice_mode_entry(path: Path, key: str, owner: str) -> dict[str, int]:
    from utils import atomic_json_write
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if key not in data:
        return {}
    data.setdefault(f"{owner}:{key}", data.pop(key))
    data.pop(key, None)
    atomic_json_write(path, data)
    return {"voice_rekeyed": 1}


def _drop_sessions_json_entry(path: Path, key: str) -> dict[str, int]:
    from utils import atomic_json_write
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if key not in data:
        return {}
    del data[key]
    atomic_json_write(path, data, mode=0o600)
    return {"sessions_json_dropped": 1}


def resolve_ask_decisions(plan: RepairPlan, session: _Session, *, prompt: Optional[
        Callable[[str], str]] = None) -> dict[tuple[str, str, str], str]:
    """``--legacy-main ask``: ask the operator per reported legacy_main row.

    Each row is shown with its key, session id, title and first user message (read live through the
    store handle); the answer is rekey (adopt as this profile's own) or keep (report only). A move
    to the default store is deliberately NOT offered here: the bulk ``--legacy-main move`` path has
    ledger and routing-adopt semantics ask rows do not participate in, and shipping half of them
    would be worse than not offering it. ``prompt`` (default: stdin ``input()``) receives one
    formatted question per row and returns ``"r"`` or ``"k"``; empty input keeps. EOF keeps
    everything: a repair that cannot be asked about must not guess. ``KeyboardInterrupt`` stops the
    loop: rows already answered stand, every row not yet asked is kept and says so.

    Rows repaired here become ``repairable`` in place: the shared ``--apply`` path (snapshot,
    confirmation, idempotency) runs unchanged afterwards.
    """
    follows = _routing_rows_not_askable(plan)
    rows = [f for f in plan.findings if f.kind in ("legacy_main", "routing_legacy_main")
            and not f.repairable and (f.store, f.subject) not in follows]
    if not rows:
        return {}
    # Keyed by (store, kind, subject): two profile stores can hold the same session id or route
    # key (a copied state.db), and one store's answer must never decide the other's row.
    decisions: dict[tuple[str, str, str], str] = {}
    briefs: dict[tuple[str, str], dict[str, Any]] = {}
    by_store: dict[str, Store] = {}
    for finding in rows:
        store = plan.by_profile.get(finding.store)
        if store is None or finding.store in by_store:
            continue
        by_store[finding.store] = store
    for name, store in by_store.items():
        # Routing rows brief the session their entry POINTS at (that is what the operator judges);
        # session rows brief themselves. Briefs stay keyed per store: two profile stores can hold
        # the same session id (a copied state.db), and one copy's preview must not stand in for
        # the other's.
        ids = [(f._ctx.get("pointed") or f.subject) for f in rows if f.store == name]
        try:
            for sid, brief in session.db(store).legacy_main_session_briefs(ids).items():
                briefs[(name, sid)] = brief
        except Exception:
            # A store that cannot answer keeps its rows report-only; the traceback names the store.
            logger.exception("repair-profiles: could not read ask briefs for %s", name)
    ask = prompt if prompt is not None else input
    remaining = rows[:]
    while remaining:
        finding = remaining.pop(0)
        brief = briefs.get((finding.store, finding._ctx.get("pointed") or finding.subject)) or {}
        store = by_store.get(finding.store)
        if store is None:
            finding.reason = "kept: its store is not part of this scan"
            continue
        title = (brief.get("title") or brief.get("display_name") or "(no title)")
        preview = (brief.get("first_user_message") or "").replace("\n", " ")[:160] or "(no user message)"
        question = (
            f"\n[{finding.store}] {finding.subject}\n"
            f"  key: {finding._ctx.get('route_key') or brief.get('session_key') or '(unreadable)'}\n"
            f"  title: {title}\n"
            f"  first user message: {preview}\n"
            f"  Rekey to agent:{store.profile}: (r) / keep (k)? [K] ")
        try:
            answer = (ask(question) or "").strip().lower()[:1]
        except EOFError:
            answer = ""
        except KeyboardInterrupt:
            # The operator bailed mid-run: earlier answers stand and still apply; the row being
            # asked and every row after it are kept and say why. Interrupting is a decision to
            # stop answering, not to discard what was already answered.
            finding.reason = "kept: run interrupted before it was answered"
            decisions[(finding.store, finding.kind, finding.subject)] = "interrupted"
            for leftover in remaining:
                leftover.reason = "kept: run interrupted before it was asked"
                decisions[(leftover.store, leftover.kind, leftover.subject)] = "interrupted"
            return decisions
        if answer == "r":
            decisions[(finding.store, finding.kind, finding.subject)] = "r"
            finding.action = f"rekey to agent:{store.profile}:"
            finding.reason = None
            finding._fix = _ask_rekey_fix(finding, store)
        else:
            decisions[(finding.store, finding.kind, finding.subject)] = "k"
            finding.reason = "kept by the operator (--legacy-main ask)"
    return decisions


def carry_ask_decisions(plan: RepairPlan, decisions: dict[tuple[str, str, str], str]) -> None:
    """Re-apply recorded ``ask`` answers to a freshly rescanned plan (the interactive path rescans
    writable after the prompt; the answers belong to the new findings, not the discarded ones)."""
    if not decisions:
        return
    follows = _routing_rows_not_askable(plan)
    for finding in plan.findings:
        if finding.kind not in ("legacy_main", "routing_legacy_main") or finding.repairable:
            continue
        if finding.subject in follows:
            continue
        answer = decisions.get((finding.store, finding.kind, finding.subject))
        if answer != "r":
            if answer == "k":
                finding.reason = "kept by the operator (--legacy-main ask)"
            elif answer == "interrupted":
                finding.reason = "kept: run interrupted before it was asked"
            continue
        store = plan.by_profile.get(finding.store)
        if store is None:
            continue
        finding.action = f"rekey to agent:{store.profile}:"
        finding.reason = None
        finding._fix = _ask_rekey_fix(finding, store)


# ── entry points ──────────────────────────────────────────────────────────────

def scan_stores(stores: Optional[list[Store]] = None, *, legacy_main: str = "report",
                read_only: bool = True, include_standalone: bool = False) -> tuple[RepairPlan, _Session]:
    """Open every store and build the plan. The caller owns the returned session (close it)."""
    stores = enumerate_stores() if stores is None else stores
    session = _Session(read_only=read_only)
    try:
        plan = RepairPlan(stores, legacy_main=legacy_main,
                          include_standalone=include_standalone).scan(session)
    except Exception:
        session.close()
        raise
    return plan, session


def default_snapshot(store: Store) -> Optional[str]:
    from hermes_cli.backup import create_quick_snapshot
    try:
        return create_quick_snapshot(label="repair-profiles", hermes_home=store.home)
    except Exception as exc:
        logger.warning("repair-profiles: snapshot of %s failed: %s", store.home, exc)
        return None
