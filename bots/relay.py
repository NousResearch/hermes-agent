"""Bot Mode cross-connection relay — connections ARE the peer set.

Gateway-side half of the relay letting agents on ANY Desktop-connected gateway
message agents on ANY other. Plain file plumbing under ``<root>/bot_relay/`` —
no network; the Desktop owns every socket: ``roster.json`` (each Desktop's roster of
agents on ITS other connections, pushed via ``bot_relay.roster.sync``), ``outbox/``
(envelopes queued by ``message_agent``, drained via ``bot_relay.outbox.drain`` by a
Desktop they were addressed through),
``replies/`` (one JSON per envelope via ``bot_relay.reply``; a waiter spawned at
send time watches it so the reply wakes the sender like a local DM).
Public helpers never raise, except ``enqueue_envelope`` → ``EnvelopeRefusedError``
when the target is definitively offline or no Desktop relays this folder (fail fast instead of
queueing a DM nobody will drain).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shlex
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

from bots.roster_probe import _default_home, alias_forms
from hermes_cli.active_sessions import _FileLock
from utils import atomic_json_write, unlink_files_older_than

logger = logging.getLogger(__name__)

RELAY_DIR_NAME = "bot_relay"
ROSTER_FILE = "roster.json"
OUTBOX_DIR = "outbox"
CLAIMED_DIR = "claimed"
REPLIES_DIR = "replies"
LOCKS_DIR = "locks"

# Config fallbacks (real knobs: ``bot_mode.turn_wait_seconds`` / ``bot_mode.envelope_ttl_seconds``).
TURN_WAIT_SECONDS_FALLBACK = 120
DEFAULT_ENVELOPE_TTL_SECONDS = 900  # older envelopes are refused at drain with 'queued_expired'
# Per-attempt turn budget and attempt ceiling of one relayed delivery: the owner admits the turn and, when it
# settles failed with a transient error, ONE retry under a derived identity (``gateway.session_bot._maybe_retry``).
TURN_ATTEMPT_TIMEOUT_SECONDS = 600
TURN_MAX_ATTEMPTS = 2  # first admission + the owner's one transient-failure retry (gateway.session_bot)
# Mirrors RELAY_DELIVER_TIMEOUT_MS in apps/desktop/src/plugins/hermes-bots/relay-budget.ts; both test suites pin it.
DESKTOP_DELIVER_SETTLEMENT_MARGIN_SECONDS = 180
DESKTOP_DELIVER_TIMEOUT_SECONDS = (
    TURN_WAIT_SECONDS_FALLBACK + TURN_ATTEMPT_TIMEOUT_SECONDS * TURN_MAX_ATTEMPTS + DESKTOP_DELIVER_SETTLEMENT_MARGIN_SECONDS
)
# A claimed envelope is replayed on every drain until its reply lands (``_replay_unanswered``); the
# budgets below only bound how long the sender-side waiter keeps watching. The longest a LIVE delivery
# can be in flight without a reply on disk is the Desktop's own deliver deadline (it posts a
# ``delivery_timeout`` reply when that passes), so a second delivery of a replayed envelope can start
# no earlier than that plus posting headroom. tests/tools/test_bot_relay.py pins the order.
REOFFER_AFTER_SECONDS = DESKTOP_DELIVER_TIMEOUT_SECONDS + 60
# The waiter must outlive the Desktop's timeout reply for the first delivery AND for one replayed
# delivery: replay window + a whole deliver budget + posting headroom.
REPLY_WAIT_SECONDS = REOFFER_AFTER_SECONDS + DESKTOP_DELIVER_TIMEOUT_SECONDS + 60
# Envelopes/replies older than this are stale artifacts (Desktop closed) and are swept.
STALE_AFTER_SECONDS = 6 * 3600
# While Bot Mode is on and at least two connections are relayed (the ``peerCount(connections) < 2``
# gates in syncRelayRosters / drainRelayOutboxes), the Desktop re-pushes roster.sync to every profile
# route it relays every RELAY_ROSTER_INTERVAL_MS (60 s, apps/desktop/src/plugins/hermes-bots/relay.ts)
# and drains the same routes. So a roster older than this means no Desktop serves this folder: the
# fail-fast check treats its targets as offline. apps/desktop/src/plugins/hermes-bots/relay.test.ts
# ('never conflates a transient fetch failure with an empty connection') runs that loop on fake
# timers and expects the next roster.sync 60 s after the first.
ROSTER_FRESH_SECONDS = 600
MAILBOX_LOCK_SECONDS = 2.0  # a stuck holder fails the call; the Desktop repeats every sync and drain


class MailboxBusyError(RuntimeError):
    """The roster or outbox lock could not be taken within ``MAILBOX_LOCK_SECONDS``; the message
    carries the lock's own error, so a lock that can never be taken is told from a held one."""


@contextlib.contextmanager
def _mailbox_lock(path: Path):
    lock = _FileLock(path, timeout=MAILBOX_LOCK_SECONDS)
    try:
        lock.__enter__()
    except (RuntimeError, OSError) as exc:  # ``_FileLock`` opens the file before its own wrapper
        cause = exc.__cause__ or exc
        # Cause first and no directory: the session door keeps 160 characters of this.
        raise MailboxBusyError(f"{type(cause).__name__} taking {path.name}: {cause}") from exc
    try:
        yield
    finally:
        lock.__exit__(None, None, None)


class EnvelopeRefusedError(RuntimeError):
    """``enqueue_envelope`` refused to queue (nothing written); ``reason`` is a stable machine code.

    ``reason`` is a stable machine code; ``str(exc)`` is the human text. 'runtime_offline' matches the
    #93091 item-1 failure-reason enum (plain literal here so the branches merge cleanly).
    """

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


# Profile names, handles and connection ids share one shape (also the local
# ``message_agent`` target grammar in ``bots/dm_delivery.py``).
_HANDLE_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")


def relay_root(root: Path | str) -> Path:
    return Path(root) / RELAY_DIR_NAME


def _ensure_dirs(root: Path | str) -> Path:
    base = relay_root(root)
    for sub in (OUTBOX_DIR, CLAIMED_DIR, REPLIES_DIR):
        from hermes_constants import mkdir_under_hermes_home
        mkdir_under_hermes_home(base / sub)
    return base


def _atomic_write_json(target: Path, payload: Any, *, sort_keys: bool = False) -> None:
    atomic_json_write(target, payload, indent=None, sort_keys=sort_keys, mode=0o600)


def _bot_mode_cfg(key: str, *, loader: str) -> Any:
    """``bot_mode.<key>`` from config, read lazily (tools/ must not import CLI
    config at import time); None when absent or the config is unreadable."""
    try:
        import hermes_cli.config as cfgmod

        cfg = getattr(cfgmod, loader)() or {}
        return (cfg.get("bot_mode") or {}).get(key)
    except Exception:
        logger.debug("bot_mode.%s config read failed", key, exc_info=True)
        return None


#: A Desktop's relay identity, a scoped hash of its installation id minted by the Desktop
#: (apps/desktop/electron/main.ts ``hermes:relay-owner-id``) and sent with roster.sync / outbox.drain.
#: Empty for a Desktop that predates the field. A row's ``install`` has the same shape: the Desktop's
#: hash of the machine a connection reaches, so two Desktops naming one machine can be told from two
#: Desktops whose registries merely share a connection id.
_OWNER_RE = re.compile(r"^[0-9a-f]{32}$")


def relay_owner(value: Any) -> str:
    """A relay identity (or machine hash), or "" when absent or malformed (never raises)."""
    owner = str(value or "").strip().lower()
    return owner if _OWNER_RE.match(owner) else ""


def _normalize_roster_row(row: Any, owner: Optional[str] = None) -> Optional[dict]:
    """Validated, minimal roster row or None. Rows come from the Desktop over
    RPC — treat as untrusted input. ``owner`` (the write path) stamps the publishing Desktop and
    overrides anything the row claims; the read path passes None and keeps what was stored."""
    if not isinstance(row, dict):
        return None
    profile = str(row.get("profile") or "").strip()
    handle = str(row.get("handle") or "").strip().lstrip("@") or ("hermes" if profile == "default" else profile)
    connection_id = str(row.get("connection_id") or "").strip()
    if not profile or not connection_id or not all(_HANDLE_RE.match(v) for v in (handle, profile, connection_id)):
        return None
    out = {
        "profile": profile, "handle": handle, "connection_id": connection_id,
        "desktop": relay_owner(owner if owner is not None else row.get("desktop")),
        "connection_label": str(row.get("connection_label") or "").strip()[:80],
        "title": str(row.get("title") or "").strip()[:120],
        "description": " ".join(str(row.get("description") or "").split())[:160],
    }
    # Liveness kept only when a real bool: absent == unknown == fail-open on enqueue.
    if isinstance(row.get("online"), bool):
        out["online"] = row["online"]
    if install := relay_owner(row.get("install")):
        out["install"] = install
    return out


def write_remote_roster(root: Path | str, rows: Any, owner: Optional[str] = "") -> int:
    """Atomically persist one Desktop's remote roster; returns the rows accepted from it.

    Several Desktops may hold a line to one gateway — a shared team machine is the ordinary case —
    and each publishes the agents on ITS OWN other connections, named with ITS OWN registry ids
    (every Desktop calls its own machine ``local``). Replacing the whole file therefore let the
    second Desktop erase the first's fleet, and the bots here saw whichever roster landed last.
    Rows are keyed by (publishing Desktop, connection, profile) and a sync replaces only its
    caller's rows; a caller that sends no identity publishes the unowned set. A publisher that has
    not synced for ``ROSTER_FRESH_SECONDS`` is gone (closed, reinstalled, or updated to a build
    that names itself), so the next sync by anyone drops its rows."""
    base = _ensure_dirs(root)
    mine = relay_owner(owner)
    now = time.time()
    own: dict[tuple[str, str], dict] = {}
    for norm in filter(None, (_normalize_roster_row(row, mine) for row in (rows if isinstance(rows, list) else []))):
        own.setdefault((norm["connection_id"], norm["profile"]), norm)
    # A read-modify-write of one file. locks/ holds one turn lock per profile name, so not there.
    with _mailbox_lock(base / f"{ROSTER_FILE}.lock"):
        stored, synced = _stored_roster(root)
        kept = [row for row in stored
                if row["desktop"] != mine and now - synced.get(row["desktop"], 0) <= ROSTER_FRESH_SECONDS]
        cleaned = sorted(kept + list(own.values()), key=lambda r: (r["desktop"], r["connection_id"], r["profile"]))
        _atomic_write_json(base / ROSTER_FILE, {
            "updated_at": int(now), "agents": cleaned,
            "synced": {row["desktop"]: synced[row["desktop"]] for row in kept} | {mine: int(now)},
        }, sort_keys=True)
    return len(own)


def _stored_roster(root: Path | str) -> tuple[list[dict], dict[str, float]]:
    """Every publisher's rows as stored, and when each publisher last synced (a file written before
    publishers were tracked dates them all at its ``updated_at``). Empty when missing or unreadable."""
    try:
        data = json.loads((relay_root(root) / ROSTER_FILE).read_text(encoding="utf-8-sig"))
        agents = data.get("agents") if isinstance(data, dict) else None
        if not isinstance(agents, list):
            return [], {}
        rows = [r for r in map(_normalize_roster_row, agents) if r]
        synced = data.get("synced") if isinstance(data.get("synced"), dict) else {}
        written = data.get("updated_at")

        def last_sync(owner: str) -> float:
            at = synced.get(owner, written)
            return float(at) if isinstance(at, (int, float)) else 0.0

        return rows, {r["desktop"]: last_sync(r["desktop"]) for r in rows}
    except FileNotFoundError:
        return [], {}
    except Exception:
        logger.debug("bot_relay roster read failed", exc_info=True)
        return [], {}


def read_remote_roster(root: Path | str) -> list[dict]:
    """The remote roster bots address (possibly empty): one row per delivery route. Never raises.

    Rows several publishers store for one (connection, profile) are folded where they name one
    agent: an identified Desktop's row replaces the unowned copy (the same Desktop before its
    update, or a client that cannot name itself), and identified Desktops whose rows carry the same
    ``install`` reach the same machine, so each such set becomes one row any of them may deliver
    (``desktops``). What is left twice is two machines under one name, told apart by title only."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in _stored_roster(root)[0]:
        # The label is relative to the publishing Desktop, not this gateway.
        if row["connection_label"].casefold() == "this device" or (
            not row["connection_label"] and row["connection_id"] == "local"
        ):
            row["connection_label"] = "remote Desktop"
        groups.setdefault((row["connection_id"], row["profile"]), []).append(row)
    out: list[dict] = []
    for group in groups.values():
        machines: dict[str, list[dict]] = {}
        for row in [row for row in group if row["desktop"]] or group:
            # Rows with no machine hash are never known to be one machine: each stays its own.
            machines.setdefault(row.get("install") or f"desktop:{row['desktop']}", []).append(row)
        out.extend(rows[0] if len(rows) == 1 else {**rows[0], "desktops": [row["desktop"] for row in rows]}
                   for rows in machines.values())
    return out


def _agent_key(row: dict) -> tuple:
    # Only a validated machine hash proves two routes reach the same profile.
    install = relay_owner(row.get("install"))
    return (install, row["profile"]) if install else (id(row),)


def preferred_remote_targets(rows: list[dict], *, ambiguous_rows: frozenset[int] = frozenset()) -> list[dict]:
    """One route per agent for display and bare names. Keep each route's couriers intact:
    a Desktop that calls the machine `local` cannot deliver through another's named id."""
    def priority(row: dict) -> tuple[bool, bool, bool]:
        return id(row) in ambiguous_rows, row.get("online") is False, row["connection_id"] == "local"

    chosen: dict[tuple, dict] = {}
    for row in rows:
        key = _agent_key(row)
        prior = chosen.get(key)
        if prior is None or priority(row) < priority(prior):
            chosen[key] = row
    return list(chosen.values())


def _target_ids(row: dict) -> set[str]:
    """Lower-cased routing ids of a roster row: its @handle and profile folder id."""
    return {row["handle"].lower(), row["profile"].lower()}


def _target_aliases(row: dict) -> set[str]:
    """Every lower-cased bare form that addresses ``row``: routing ids plus the Bot Mode title's
    mention slugs (``"CoS Bot"`` → ``cos-bot``/``cosbot``, what the Desktop picker inserts). A remote
    ``default`` is ``@hermes`` on every gateway, so its title is the only bare form that can single it out."""
    return _target_ids(row) | alias_forms(row.get("title") or "")


def remote_target_matches(raw_target: str, roster: list[dict]) -> list[dict]:
    """Every row a bare handle/profile/title slug, or ``<that>@<connection-id>``, names. An exact
    handle/profile match beats a title slug, so a title colliding with another row's handle never
    steals it."""
    want, at, conn = (p.strip() for p in str(raw_target or "").strip().lstrip("@").partition("@"))
    if not want or (at and not conn):
        return []
    want = want.lower()
    rows = [row for row in roster if not conn or row["connection_id"].lower() == conn.lower()]
    matches = [row for row in rows if want in _target_ids(row)] or [row for row in rows if want in _target_aliases(row)]
    return matches if conn else preferred_remote_targets(matches)


def resolve_remote_target(raw_target: str, roster: list[dict]) -> Any:
    """The one row ``remote_target_matches`` finds; ``"ambiguous"`` for several; None for none."""
    matches = remote_target_matches(raw_target, roster)
    if not matches:
        return None
    return matches[0] if len(matches) == 1 else "ambiguous"


def _title_slug(row: dict) -> str:
    """The Bot Mode title's slug form (``"CoS Bot"`` → ``cos-bot``, what the picker inserts); "" when the
    title is empty, reserved (a bot titled "Hermes") or not a valid handle."""
    title = str(row.get("title") or "")
    slug = re.sub(r"[^a-z0-9_-]+", "-", title.strip().lower()).strip("-")
    return slug if slug in alias_forms(title) else ""


def remote_target_forms(roster: list[dict], local_taken: set[str] | frozenset[str] = frozenset()) -> list[str]:
    """One unambiguous target string per row, shortest first: the bare handle when no other remote
    row and no LOCAL profile (``local_taken``: this gateway's handles and friendly-name slugs) answers
    to it; else the title slug under the same test (a remote ``default`` titled "CoS Bot" is
    ``@cos-bot``, since bare ``@hermes`` is always this gateway's own default); else
    ``handle@connection``. Mirrors ``resolve_remote_target``."""
    taken = {form.lower() for form in local_taken}
    id_claims: dict[str, set[tuple]] = {}
    alias_claims: dict[str, set[tuple]] = {}
    for row in roster:
        key = _agent_key(row)
        for form in _target_ids(row):
            id_claims.setdefault(form, set()).add(key)
        for form in _target_aliases(row):
            alias_claims.setdefault(form, set()).add(key)

    def _form(row: dict) -> str:
        # The handle needs only be unique among routing ids (resolution gives it precedence over a
        # colliding title); a title slug must be unique among every alias.
        for candidate, claims in ((row["handle"], id_claims), (_title_slug(row), alias_claims)):
            if candidate and candidate.lower() not in taken and len(claims[candidate.lower()]) == 1:
                return candidate
        return f"{row['handle']}@{row['connection_id']}"

    return [_form(row) for row in roster]


def preferred_remote_forms(roster: list[dict], local_taken: set[str]) -> list[tuple[dict, str]]:
    # Hidden aliases still participate in name collisions.
    forms = dict(zip(map(id, roster), remote_target_forms(roster, local_taken)))
    # Bare forms are already unique per agent. A qualified fallback can still
    # collide across Desktops; prefer an addressable route even if offline.
    ambiguous = frozenset(key for key, form in forms.items()
                          if "@" in form and resolve_remote_target(form, roster) == "ambiguous")
    return [(row, forms[id(row)]) for row in preferred_remote_targets(roster, ambiguous_rows=ambiguous)]


_SENDER_STAMP_RE = re.compile(r"^(Message from 🤖 .+? \(@)([A-Za-z0-9_-]+)(\): )", re.DOTALL)


def qualify_sender_stamp(message: str, from_handle: Any, from_connection: Any, roster: list[dict],
                         local_taken: set[str] | frozenset[str] = frozenset()) -> str:
    """Rewrite a relayed DM's ``Message from 🤖 <name> (@<handle>):`` stamp so the handle is the
    form THIS gateway can reply to: the sender's row in the local relay roster as
    ``remote_target_forms`` renders it, else ``handle@connection``. A relayed ``@hermes`` is another
    machine's default — left bare, a reply lands on the recipient's own default (#103731)."""
    handle, conn = str(from_handle or "").strip().lstrip("@"), str(from_connection or "").strip()
    match = _SENDER_STAMP_RE.match(str(message or ""))
    if not match or not conn or not _HANDLE_RE.match(handle) or not _HANDLE_RE.match(conn):
        return message
    # Two Desktops can each publish this (connection, handle) for a different machine. Which one
    # relayed the DM is not known here, so the stamp stays ``handle@connection``: a reply to it is
    # refused as ambiguous instead of reaching the other Desktop's bot.
    forms = [form for row, form in zip(roster, remote_target_forms(roster, local_taken))
             if (row["connection_id"].lower(), row["handle"].lower()) == (conn.lower(), handle.lower())]
    form = forms[0] if len(forms) == 1 else f"{handle}@{conn}"
    return f"{match.group(1)}{form}{match.group(3)}{message[match.end():]}"


def _envelope_ttl_seconds() -> int:
    """Configured drain TTL (``bot_mode.envelope_ttl_seconds``), read per-drain.
    ``0`` (or negative) disables expiry."""
    val = _bot_mode_cfg("envelope_ttl_seconds", loader="load_config_readonly")
    if val is None:
        return DEFAULT_ENVELOPE_TTL_SECONDS
    try:
        return int(val)
    except (TypeError, ValueError, OverflowError):
        logger.debug("Invalid bot_mode.envelope_ttl_seconds %r; using fallback", val)
        return DEFAULT_ENVELOPE_TTL_SECONDS


def _target_liveness(root: Path | str, target: dict) -> Optional[bool]:
    """Tri-state liveness: True / False / None (unknown → callers fail open). Offline =
    explicit ``online: false``, ABSENT from a *fresh* roster, or a roster nobody refreshed for
    ``ROSTER_FRESH_SECONDS``: no Desktop drains this folder, so a queued DM would wait out its
    waiter with no answer. A missing, unreadable or empty roster proves nothing → None. Never raises."""
    try:
        try:
            age = time.time() - (relay_root(root) / ROSTER_FILE).stat().st_mtime
        except OSError:
            return None
        if age > ROSTER_FRESH_SECONDS:
            return False
        roster = read_remote_roster(root)
        if not roster:
            return None
        # The publisher too: two Desktops' rows for one (connection, profile) can each resolve by title.
        key = (str(target.get("desktop") or ""), str(target.get("connection_id") or ""),
               str(target.get("profile") or ""))
        row = next((r for r in roster if (r["desktop"], r["connection_id"], r["profile"]) == key), None)
        if row is None:
            return False  # fresh roster no longer lists the target — offline
        return row["online"] if isinstance(row.get("online"), bool) else None
    except Exception:
        logger.debug("bot_relay liveness check failed", exc_info=True)
        return None


def enqueue_envelope(root: Path | str, *, target: dict, message: str, sender_profile: str, sender_handle: str) -> dict:
    """Queue a cross-connection DM for the Desktop relay; returns the envelope. Raises
    ``EnvelopeRefusedError`` ('runtime_offline') without writing when the target is
    definitively offline or the roster is stale; unknown liveness enqueues (fail-open)."""
    if _target_liveness(root, target) is False:
        label = (f"@{target.get('handle') or target.get('profile') or '?'} on "
                 f"{target.get('connection_label') or target.get('connection_id') or '?'}")
        raise EnvelopeRefusedError("runtime_offline", (
            f"{label} can't be reached right now: that machine is offline, or this profile's relay roster "
            f"hasn't refreshed in the last {ROSTER_FRESH_SECONDS // 60} minutes. The message was NOT queued. "
            "Check that Bot Mode is on, Desktop is connected, and the roster is syncing, then try again."))
    base = _ensure_dirs(root)
    envelope = {
        "id": uuid.uuid4().hex, "created_at": int(time.time()), "canonical_delivery_v1": True,
        "from_profile": sender_profile, "from_handle": sender_handle,
        "target_connection": target["connection_id"], "target_profile": target["profile"],
        "target_handle": target["handle"], "message": message,
    }
    # Connection ids are each Desktop's own registry names — every Desktop calls its own machine
    # ``local`` — so the id alone does not say WHICH machine. Carry the Desktops whose roster
    # resolved this target; only they may claim the envelope.
    if owners := [o for o in map(relay_owner, target.get("desktops") or [target.get("desktop")]) if o]:
        envelope["target_desktops"] = owners
    _atomic_write_json(base / OUTBOX_DIR / f"{envelope['id']}.json", envelope)
    return envelope


def _expire_if_stale(root: Path | str, path: Path, ttl: float, now: float) -> bool:
    """True when the outbox envelope is older than ``ttl``; writes the 'queued_expired'
    reply so the sender's waiter resolves (best effort). Unreadable envelopes are left for the claim."""
    try:
        env = json.loads(path.read_text(encoding="utf-8-sig"))  # BOM-tolerant (pm-era read fix)
        if not isinstance(env, dict):
            raise ValueError(f"expected a JSON object, got {type(env).__name__}")
        created = float(env.get("created_at") or path.stat().st_mtime)
    except (OSError, ValueError):
        return False
    if now - created <= ttl:
        return False
    with contextlib.suppress(OSError, ValueError):
        write_reply(root, str(env.get("id") or ""), reason="queued_expired", error=(
            f"queued message to @{env.get('target_handle') or '?'} on {env.get('target_connection') or '?'} "
            f"expired after {ttl}s waiting for the Desktop to drain it — it was NOT delivered. "
            "Resend once the Desktop reconnects."))
    return True


def _may_carry(envelope: Any, mine: str) -> bool:
    """False when the envelope is stamped for other Desktops only: its connection id means something
    only inside their registries, so delivering it here would run the turn on whatever machine
    happens to share the name. An unstamped envelope (no identified publisher) is anyone's."""
    owners = envelope.get("target_desktops") if isinstance(envelope, dict) else None
    return not (isinstance(owners, list) and owners) or mine in owners


def _sole_courier(claimed: Path, envelope: dict, mine: str) -> dict:
    """An envelope several Desktops may deliver belongs, once claimed, to its claimer alone. Each
    Desktop names the sender's connection its own way, so a second courier's delivery of the same
    id is a different admission, which the target refuses and could report before the first one's
    reply. The stamp is narrowed on disk, keeping the enqueue mtime the claim order reads. A claim
    cut short before this write is finished by the next of its Desktops to drain."""
    owners = envelope.get("target_desktops")
    if not isinstance(owners, list) or len(owners) < 2:
        return envelope
    queued_at = claimed.stat()
    envelope = {**envelope, "target_desktops": [mine]}
    _atomic_write_json(claimed, envelope)
    os.utime(claimed, ns=(queued_at.st_atime_ns, queued_at.st_mtime_ns))
    return envelope


def _queued_at(path: Path) -> tuple[float, str]:
    """Claim order for one outbox entry: oldest first. ``mtime`` is what ``_sweep_stale`` already
    treats as an envelope's age, and unlike the whole-second ``created_at`` field it separates two
    DMs sent in the same second. The name only breaks ties."""
    with contextlib.suppress(OSError):
        return (path.stat().st_mtime, path.name)
    return (0.0, path.name)


def claim_pending_envelopes(root: Path | str, owner: Optional[str] = "") -> list[dict]:
    """Drain the envelopes the calling Desktop may carry: unstamped ones and those addressed through
    it (rename → claimed/ so a second drain can't double-deliver). TTL-expired envelopes get a
    'queued_expired' reply and are removed instead. One drain at a time: picking the one courier of
    an envelope several Desktops may carry is a rename and then a write.

    An envelope stamped for other Desktops is left queued for them (``_may_carry``) and still
    expires here, so its sender hears back when its Desktop never returns.

    Envelopes older than ``bot_mode.envelope_ttl_seconds`` are NOT delivered: each gets an error reply
    (reason ``'queued_expired'``) so the sender's waiter resolves, and its outbox file is removed (#93091
    item 2).
    """
    base = _ensure_dirs(root)
    with _mailbox_lock(base / f"{OUTBOX_DIR}.lock"):
        return _claim(root, base, relay_owner(owner))


def _claim(root: Path | str, base: Path, mine: str) -> list[dict]:
    _sweep_stale(base)
    ttl = _envelope_ttl_seconds()
    now = time.time()
    out: list[tuple[tuple[float, str], dict]] = []
    # Oldest first: the Desktop delivers each target's claimed envelopes in the order this list
    # gives them, so a sender's two DMs to one agent arrive in the order they were sent. Sorting
    # by filename ordered them by ``uuid4().hex`` — at random.
    for path in sorted((base / OUTBOX_DIR).glob("*.json"), key=_queued_at):
        if ttl > 0 and _expire_if_stale(root, path, ttl, now):
            with contextlib.suppress(OSError):
                path.unlink()
            continue
        # Read BEFORE claiming: the owner check decides whether this drain may take the envelope
        # at all, and claiming first would steal another Desktop's mail to inspect it.
        try:
            queued = json.loads(path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            continue  # gone mid-drain (a concurrent claim)
        except (OSError, ValueError):
            queued = None  # unreadable: never a Desktop's, quarantined below (as is a non-object)
        if not _may_carry(queued, mine):
            continue
        claimed = base / CLAIMED_DIR / path.name
        order = _queued_at(path)
        with contextlib.suppress(OSError):
            os.replace(path, claimed)  # atomic claim; the rename keeps the enqueue mtime
            if isinstance(queued, dict):  # written once, so what was read is what was claimed
                out.append((order, _sole_courier(claimed, queued, mine)))
    seen = {row["id"] for _order, row in out}
    # One enqueue-ordered list: a claimed-but-unanswered DM (Desktop reconnected before its reply)
    # is OLDER than mail queued since, so appending replays after fresh rows reversed them.
    out.extend(_replay_unanswered(root, base, seen, now, mine))
    return [envelope for _order, envelope in sorted(out, key=lambda item: item[0])]


def _replay_unanswered(root: Path | str, base: Path, seen: set, now: float,
                        mine: str) -> list[tuple[tuple[float, str], dict]]:
    """``claimed/`` canonical envelopes whose reply has not landed yet, replayed on EVERY drain.

    A drained envelope is not "delivered": its stable id is handed out again until the target's
    terminal reply is written under that id, so a Desktop that disconnects between ``outbox.drain``
    and ``bot_relay.deliver`` (#111021, #111207) or loses the drain result cannot drop the DM. The
    replay is safe because ``bot_relay.deliver`` forwards the SAME id to the target profile's
    authority, which admits one turn per id and answers a retry with the existing record — never a
    second turn. Once ``created_at + REPLY_WAIT_SECONDS`` passes with no reply the waiter is gone
    (or about to be): a ``delivery_timeout`` reply is written so it learns, and the envelope is
    never handed out again. Each envelope comes back with its ``_queued_at`` enqueue key so the
    drain can merge it with fresh outbox rows in send order.
    """
    out: list[tuple[tuple[float, str], dict]] = []
    for path in sorted((base / CLAIMED_DIR).glob("*.json"), key=_queued_at):
        if (base / REPLIES_DIR / path.name).exists():
            continue
        with contextlib.suppress(OSError, ValueError):
            envelope = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(envelope, dict):
                raise ValueError(f"expected a JSON object, got {type(envelope).__name__}")
            if envelope.get("id") in seen:
                continue
            env_id = str(envelope.get("id") or "")
            label = f"@{envelope.get('target_handle') or '?'} on {envelope.get('target_connection') or '?'}"
            if envelope.get("canonical_delivery_v1") is not True:
                _settle_pre_upgrade_claim(root, path, env_id, label, now)
                continue
            created = float(envelope.get("created_at") or path.stat().st_mtime)
            if now - created > REPLY_WAIT_SECONDS:
                write_reply(root, env_id, reason="delivery_timeout", error=(
                    f"no reply from {label} within {REPLY_WAIT_SECONDS}s of sending — the Desktop picked "
                    "the message up but never reported a delivery. It will not be retried; resend if it matters."))
                continue
            # Settled above by whoever drains, so the sender hears back even when the Desktop that
            # claimed it is gone; handed out again only to a Desktop it names, or to anyone when it
            # names none. A stamp still naming several is a claim cut short before
            # ``_sole_courier`` wrote.
            if _may_carry(envelope, mine):
                out.append((_queued_at(path), _sole_courier(path, envelope, mine)))
    return out


def _settle_pre_upgrade_claim(root: Path | str, path: Path, env_id: str, label: str, now: float) -> None:
    """A ``claimed/`` envelope from before canonical delivery (no ``canonical_delivery_v1``) is never
    replayed: its old lane ran a CLI turn the authority has no record of, so re-admitting the id could
    run the DM twice. Left alone, though, its sender's waiter watched a reply that never came. Once the
    old drain's own re-offer point passes (``REOFFER_AFTER_SECONDS`` after its claim — the claim mtime
    — by which time a live delivery has posted the Desktop's timeout reply) the outcome is settled as
    ``unknown``: the waiter resolves, the envelope is never offered again, and nothing auto-resends."""
    from bots.failure_reasons import UNKNOWN

    if now - path.stat().st_mtime < REOFFER_AFTER_SECONDS:
        return
    write_reply(root, env_id, reason=UNKNOWN, error=(
        f"the message to {label} was picked up before this gateway was upgraded and its delivery was "
        "never reported — it may or may not have been delivered. It will not be retried; check with "
        "the recipient before resending."))


def write_reply(root: Path | str, envelope_id: str, *, reply: str = "", error: str = "", reason: str = "") -> Path:
    """Persist the relayed reply (or delivery error) for the waiter. ``reason`` (typed
    code, ``bots.failure_reasons``) is classified from ``error`` when omitted.

    Idempotent by envelope id — the first settled reply stands, error or not. That is safe because
    a replayed envelope (``_replay_unanswered``) carries the SAME id into the target authority,
    which admits one turn per id, so a later write is a duplicate or a bookkeeping timeout, never
    a truer answer."""
    base = _ensure_dirs(root)
    safe = str(envelope_id or "").strip()
    if not re.match(r"^[0-9a-f]{32}$", safe):
        raise ValueError(f"invalid envelope id: {envelope_id!r}")
    path = base / REPLIES_DIR / f"{safe}.json"
    if path.exists():
        # Idempotent by envelope id: the first settled reply is the one the waiter already read (or
        # will). A re-offered delivery's second outcome — or a late duplicate — never displaces it.
        return path
    err, code = str(error or ""), str(reason or "")
    if not code and err:
        from bots.failure_reasons import classify_agent_error

        code = classify_agent_error(err)
    _atomic_write_json(path, {"id": safe, "at": int(time.time()), "reply": str(reply or ""), "error": err, "reason": code})
    return path


def _sweep_stale(base: Path, *, now: float | None = None) -> int:
    return sum(unlink_files_older_than(base / sub, "*.json", STALE_AFTER_SECONDS, now=now)
               for sub in (CLAIMED_DIR, REPLIES_DIR, OUTBOX_DIR))


def cleanup_bot_relay_artifacts(max_age_hours: float | None = None) -> int:
    """Hourly sweep of stale relay artifacts (DM plaintext; ``_sweep_stale`` otherwise runs
    only on Desktop drains). ``max_age_hours`` is for ``cleanup_*_cache`` signature parity only."""
    del max_age_hours
    try:
        base = relay_root(_default_home())
        return _sweep_stale(base) if base.is_dir() else 0
    except Exception:
        logger.debug("bot_relay artifact sweep failed", exc_info=True)
        return 0


def waiter_command(root: Path | str, envelope: dict) -> str:
    """Shell command that blocks until the reply file appears, then prints it; spawned
    via ``terminal_tool(background=True, notify_on_complete=True)`` so its stdout arrives
    as the same completion notification local DMs use.

    A ``bots/dm_delivery.py --wait-reply`` entrypoint, like the local delivery runner — not
    ``python -c``. The approval gate flags inline interpreter code ("script execution via -e/-c
    flag"), and ``approvals.single_query_mode`` defaults to ``deny`` for the one-shot ``-Q`` turn a
    bot replies from, so the reply waiter was refused exactly when a bot answered a teammate: the
    message was delivered, the reply never woke the sender. Roster fields ride as argv (``shlex``
    quoted), never as source text, so a hostile handle or connection id stays data.
    """
    reply_path = str(relay_root(root) / REPLIES_DIR / f"{envelope['id']}.json")
    label = f"@{envelope.get('target_handle', '')} on {envelope.get('target_connection', '')}"
    # health: allow PLC0415 -- the DM lane is this function's only caller and is loaded by then
    from bots.dm_delivery import runner_script

    argv = [sys.executable or "python3", runner_script(), "--wait-reply", reply_path, label, str(REPLY_WAIT_SECONDS)]
    if sys.platform == "win32":
        # Same rewrite as the delivery runner: the tracked local backend uses Git Bash on native
        # Windows, where forward-slash drive paths run and backslash paths parse as command names.
        argv = [part.replace("\\", "/") for part in argv]
    return shlex.join(argv)


def _hermes_cli() -> str:
    """Prefer this install's published launcher, then interpreter/PATH fallbacks.

    A long-lived caller can still run in an older dependency generation. Its
    sibling console script pins that generation, whereas the published launcher
    selects current dependencies at child start. Keep the historical fallbacks
    for external/developer installs that have no published launcher (#93590).
    """
    # Do not select batch shims: cmd.exe reinterprets otherwise literal argv
    # (for example an ampersand in a query-file path), even with shell=False.
    name = "hermes.exe" if sys.platform == "win32" else "hermes"
    from hermes_cli._startup_fast import project_root_str
    published = Path(project_root_str()) / ".hermes" / "bin" / name
    if published.is_file():
        return str(published)
    sibling = Path(sys.executable or "").parent / name
    return str(sibling) if sibling.is_file() else shutil.which("hermes") or "hermes"


class DeliveryAuthor:
    """A relayed turn's author as an in-process object. ``bot_relay.deliver`` builds it from the sender fields
    an admitted gateway client relays for another connection; nothing verifies the sender itself. A JSON
    client cannot build one, so ``prompt.submit`` accepts the object and refuses a dict."""

    __slots__ = ("author",)

    def __init__(self, author: dict) -> None:
        self.author = dict(author)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, DeliveryAuthor) and other.author == self.author

    def __repr__(self) -> str:
        return f"DeliveryAuthor({self.author!r})"


def delivery_turn_author(from_profile: Any, from_handle: Any, from_connection: Any = None) -> Optional[dict]:
    """The author of a relayed DM's recipient turn, built from the sender fields as the relaying client reports
    them. A relayed DM always comes from another gateway, so the id carries the Desktop's id for the sender's
    connection (``local`` included) and only the recipient's own profiles are bare ``bot:<profile>``. None when
    the envelope names no sender."""
    from agent.turn_author import bot_author_id

    profile = str(from_profile or "").strip()
    if not profile:
        return None
    return {"id": bot_author_id(profile, str(from_connection or "")), "name": str(from_handle or "").strip() or profile,
            "is_bot": True}


def _delivery_child_session_env_names() -> tuple[str, ...]:
    """Session-bound env names to strip from a delivery child, from ``gateway.session_context``.

    Synced with the session binding surface as vars are added; deliberately NOT a
    ``HERMES_SESSION_*`` prefix match, which would also strip non-identity knobs
    (e.g. ``HERMES_SESSION_STALL_TIMEOUT``)."""
    from gateway.session_context import _VAR_MAP

    return tuple(_VAR_MAP)


def relaying_principal_author(principal: str) -> dict:
    """The author of a relayed DM whose sender fields cannot be trusted: a logged-in client named them.

    Server-derived and unspoofable — the id is built from the caller's minted identity digest, never from
    anything the client sent — and still a BOT author, because the recipient's memory routes on that:
    Honcho writes a bot-authored turn into the bot's own a2a session and refuses conclusion / profile /
    mirror writes for it, while an unattributed turn is treated as the human's (#107598 review). The
    human-facing signature stays in the message text the sender composed."""
    from agent.turn_author import bot_author_id

    return {"id": bot_author_id("relay", str(principal or "").strip()), "name": "relayed teammate", "is_bot": True}


def delivery_env(author: Optional[dict], profile_home: str | Path | None = None) -> dict[str, str]:
    """Environment for one delivery turn's ``hermes -p <profile>`` child. The dispatcher's own
    HERMES_TURN_AUTHOR is dropped first so a delivery without an author never inherits the author of the turn
    that sent it. Dispatcher session identity (the canonical ``gateway.session_context`` session env names) is
    dropped too: a nested recipient that ``message_agent``s onward must not stamp that grandchild
    notify with the grandparent's key, or the live recipient never resumes. The child runs the target
    profile's Bot Chat turn, so it starts from THAT profile's env (``served_profile_child_env``: launch
    profile ``.env`` / TERMINAL_* residue dropped, target secrets overlaid), never the multiplexer's raw
    ``os.environ``; ``-p`` alone only pinned HERMES_HOME. ``profile_home`` is the target's home when the
    caller knows it (relay RPC, roster); otherwise the active override, and under multiplex the launch
    home."""
    from agent.secret_scope import current_secret_scope, is_multiplex_active
    from agent.turn_author import TURN_AUTHOR_ENV, turn_author_env
    from hermes_constants import get_hermes_home_override, get_routing_process_hermes_home
    from terminal_backends.local import served_profile_child_env

    # ``_profile_home`` answers None for the launch profile by design and a relay RPC binds no scope,
    # so under multiplex an empty target means the launch profile, not "unknown" (the fail-closed
    # raise; cf. the slash-worker spawn, #115427). An explicit target beats an override or bound scope
    # inside ``served_profile_child_env``, so fill it only when both are absent; a single-profile host
    # keeps its pass-through env.
    target_home = profile_home
    if (not target_home and is_multiplex_active() and not get_hermes_home_override()
            and current_secret_scope() is None):
        target_home = get_routing_process_hermes_home()
    env = served_profile_child_env(base=os.environ, target_home=target_home, inherit_credentials=True)
    env.pop(TURN_AUTHOR_ENV, None)
    for name in _delivery_child_session_env_names():
        env.pop(name, None)
    if author:
        env.update(turn_author_env(author))
    return env


# Two deliveries into the SAME profile must never run Bot Chat turns concurrently.
# Deliveries are separate ``hermes`` subprocesses, so the lock is a per-profile
# lockfile under ``<root>/bot_relay/locks/`` held with ``fcntl.flock`` for exactly
# the turn window; the kernel releases it on fd close (incl. process death), so a
# crashed turn can never wedge the profile.


# ── per-profile turn lock (#93091) ─────────────────────────────────────────── Two deliveries into the SAME
# target profile must never run their Bot Chat turns concurrently: deliveries spawn separate ``hermes``
# subprocesses, so an in-memory mutex is useless — the lock is a per-profile lockfile under
# ``<root>/bot_relay/locks/`` held with ``fcntl.flock`` for exactly the turn execution window. flock is
# released by the kernel when the holder's fd closes (including process death), so a crashed turn can never
# wedge the profile. A queued delivery waits up to ``bot_mode.turn_wait_seconds`` and then fails with a
# structured 'target_busy' refusal instead of blocking forever.
class TurnBusyError(RuntimeError):
    """A delivery turn is already running for the target profile (``waited_seconds`` ≈ time queued).

    ``reason`` is 'target_busy' — extends the #93091 item-1 structured refusal enum. ``waited_seconds`` is
    roughly how long the caller queued behind the current turn before giving up.
    """

    reason = "target_busy"

    def __init__(self, profile: str, waited_seconds: float):
        self.profile, self.waited_seconds = profile, waited_seconds
        super().__init__(f"target_busy: another delivery turn is already running for profile '{profile}' — "
                         f"queued behind it for ~{round(waited_seconds)}s without it finishing. "
                         "The message was NOT delivered; retry shortly.")


def turn_wait_seconds() -> float:
    """Wait budget for a queued delivery turn (config, lazily read)."""
    val = _bot_mode_cfg("turn_wait_seconds", loader="load_config")
    return float(TURN_WAIT_SECONDS_FALLBACK) if val is None else max(0.0, float(val))


def turn_lock_path(root: Path | str, profile: str) -> Path:
    """Per-profile lockfile path (short — safe on macOS temp roots)."""
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", str(profile or ""))[:64] or "_"
    return relay_root(root) / LOCKS_DIR / f"{safe}.lock"


@contextlib.contextmanager
def acquire_turn_lock(root: Path | str, profile: str, timeout_seconds: float | None = None) -> Iterator[Path]:
    """Hold ``profile``'s cross-process turn lock for the ``with`` body: non-blocking
    flock probe + short-sleep retry up to the budget (``bot_mode.turn_wait_seconds``
    unless ``timeout_seconds``); raises :class:`TurnBusyError` when exhausted. No
    ordering among waiters, but every waiter is bounded. Without ``fcntl`` (Windows)
    the lock is a no-op — those installs never had this race path."""
    try:
        import fcntl
    except ImportError:  # pragma: no cover — Windows
        logger.debug("bot turn lock disabled: fcntl unavailable on this platform")
        yield turn_lock_path(root, profile)
        return

    budget = turn_wait_seconds() if timeout_seconds is None else max(0.0, float(timeout_seconds))
    path = turn_lock_path(root, profile)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        start = time.monotonic()
        deadline = start + budget
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                now = time.monotonic()
                if now >= deadline:
                    raise TurnBusyError(profile, now - start)
                time.sleep(min(0.1, max(0.005, deadline - now)))
        try:
            yield path
        finally:
            with contextlib.suppress(OSError):  # kernel releases on close anyway
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
