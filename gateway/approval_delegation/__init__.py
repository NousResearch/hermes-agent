"""Approval Delegation — state management for cross-platform approval routing.

When ``approvals.delegation.enabled`` is ``true`` in config.yaml, non-admin
users' dangerous-command approval requests are routed to an admin's chat
instead of the user's own chat.  The admin approves/denies from their own
DM, and the result is relayed back to the original user's session.

This module provides:
- Delegation config loading (``get_delegation_config``)
- Admin lookup and user classification (``is_admin_user``, ``get_admins``)
- Delegation state management (``register_delegation``, ``resolve_delegation``,
  ``clear_delegation``) for mapping admin chat → original session

No monkey-patching — integration is via the standard approval flow in
``approval/gate.py`` and ``gateway/run.py``.

.. note::

    Delegation state is held **in-process** (module-level dict).  In a
    multi-worker gateway deployment each worker maintains its own map, so
    a delegation registered in worker A is not visible to worker B.
    This is acceptable for the current single-worker gateway; horizontal
    scaling would require a shared store (e.g. Redis).

.. note::

    Only the messaging paths consult this state.  A client that answers the
    underlying queue entry directly — the desktop/TUI session authority
    (``session_authority.respond`` → ``resolve_gateway_approval``), a hosted
    room, or the API-server run endpoint — resolves it without going through
    ``is_session_delegated_away``.  Those callers are treated as the session
    owner and are host-equivalent: the host already holds the
    ``approvals.mode: off`` master switch, so gating them here would add no
    security.  Delegation therefore constrains chat participants, not the
    session's own control surfaces.
"""

import logging
import threading
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)

# ── Config ──────────────────────────────────────────────────────────────

_delegation_config: Optional[dict[str, dict]] = None
_delegation_config_lock = threading.Lock()


def _delegation_config_key() -> str:
    """Scope key of the config that owns this delegation policy.

    A multiplexed gateway serves several profiles from one process; each profile has
    its own ``HERMES_HOME``/``config.yaml`` (the turn runs under a context-local
    override), so a process-wide cached policy would hand one profile another
    profile's admins — or the primary's 'disabled'.  Key the cache by the resolved
    config path instead.
    """
    try:
        from hermes_cli.config import get_config_path
        return str(get_config_path())
    except Exception:
        return ""


def get_delegation_config() -> dict:
    """Load ``approvals.delegation`` from this profile's config.yaml (lazy, thread-safe).

    Returns a dict with ``enabled`` (bool) and ``admins`` (list of dicts
    with ``platform``, ``user_id``, and optional ``chat_id``).
    """
    global _delegation_config
    cache_key = _delegation_config_key()
    cache = _delegation_config
    if cache is not None and cache_key in cache:
        return cache[cache_key]

    with _delegation_config_lock:
        cache = _delegation_config
        if cache is not None and cache_key in cache:
            return cache[cache_key]

        cfg: dict = {"enabled": False, "admins": []}
        try:
            from hermes_cli.config import load_config
            config = load_config()
            approvals = config.get("approvals", {}) or {}
            raw = approvals.get("delegation", {})
            if isinstance(raw, dict):
                cfg["enabled"] = bool(raw.get("enabled", False))
                raw_admins = raw.get("admins", [])
                if isinstance(raw_admins, list):
                    admins: list[dict] = []
                    for entry in raw_admins:
                        if not isinstance(entry, dict):
                            logger.warning(
                                "[approval-delegation] Ignoring admin entry of type %s "
                                "(expected a mapping with platform/user_id)",
                                type(entry).__name__,
                            )
                            continue
                        _plat = str(entry.get("platform", "") or "").strip().lower()
                        _uid = str(entry.get("user_id", "") or "").strip()
                        if not _plat or not _uid:
                            # A card sent to such an entry would carry an empty
                            # admin_user_id: the platform click gates fall back to
                            # the chat check alone, which any other member of that
                            # chat would satisfy.  Drop it loudly instead.
                            logger.warning(
                                "[approval-delegation] Ignoring incomplete admin entry "
                                "(platform=%r, user_id=%r): an approval routed to it "
                                "would be guarded by chat membership only",
                                _plat, _uid,
                            )
                            continue
                        admins.append({
                            "platform": _plat,
                            "user_id": _uid,
                            "chat_id": str(
                                entry.get("chat_id", _uid) or _uid
                            ).strip(),
                        })
                    cfg["admins"] = admins
        except Exception as e:
            logger.warning("[approval-delegation] Failed to load config: %s", e)

        if _delegation_config is None:
            _delegation_config = {}
        _delegation_config[cache_key] = cfg
        if cfg["enabled"]:
            if cfg["admins"]:
                logger.info(
                    "[approval-delegation] Enabled with %d admin(s): %s",
                    len(cfg["admins"]),
                    [f"{a['platform']}:{a['user_id']}" for a in cfg["admins"]],
                )
            else:
                logger.warning(
                    "[approval-delegation] approvals.delegation.enabled is true but no "
                    "usable admin is configured — every approval stays on the "
                    "requesting user's own chat instead of being delegated",
                )
        return cfg


def reload_delegation_config() -> None:
    """Force reload of delegation config (e.g. after config edit)."""
    global _delegation_config
    with _delegation_config_lock:
        _delegation_config = None
    get_delegation_config()


def is_delegation_enabled() -> bool:
    """Quick check if delegation is enabled."""
    return get_delegation_config().get("enabled", False)


def get_admins() -> list[dict]:
    """Return the list of admin dicts (platform, user_id, chat_id)."""
    return get_delegation_config().get("admins", [])


def is_admin_user(platform: str, user_id: str) -> bool:
    """Check if the given user is an admin (never delegated)."""
    plat = str(platform).strip().lower()
    uid = str(user_id).strip()
    return any(
        a["platform"] == plat and a["user_id"] == uid
        for a in get_admins()
    )


def delivery_adapter_for_platform(runner: Any, platform: Any, profile: Optional[str] = None) -> Any:
    """The adapter *profile* delivers *platform* through (native first, else a fronting Relay).

    A multiplexed gateway keeps one adapter map per profile and can front a platform
    through a Relay registered under ``Platform.RELAY``.  ``runner.adapters[platform]``
    names the primary bot only — the wrong bot (or None) for a secondary profile — so
    resolve through the profile-aware lookup, never the flat map, when it exists.
    Runners without the lookup (bare test doubles) fall back to the flat map.
    """
    lookup = getattr(runner, "_adapters_for_profile", None)
    if not callable(lookup):
        adapters = getattr(runner, "adapters", None)
        return adapters.get(platform) if isinstance(adapters, dict) else None
    try:
        adapter = (lookup(profile) or {}).get(platform)
    except Exception:
        adapter = None
    if adapter is None:
        fronting = getattr(runner, "_fronting_relay", None)
        if callable(fronting):
            adapter = fronting(platform, profile)
    return adapter


def source_profile(source: Any) -> Optional[str]:
    """The profile that owns *source*'s turn: live routing identity first, else ``source.profile``.

    Multiplexed turns carry a context-local HERMES_HOME override for this profile, so the
    delegation policy loaded during the turn and the bot that delivers its prompts must
    both be resolved against it rather than the process-wide primary.
    """
    try:
        from gateway.session_identity import identity_of
        ident = identity_of(source)
        if ident is not None and getattr(ident, "runtime_profile", None):
            return ident.runtime_profile
    except Exception:
        pass
    return getattr(source, "profile", None)


# ── Delegation state ────────────────────────────────────────────────────
#
# When an approval is delegated, we store a mapping:
#   admin_chat_key → {session_key → delegation entry}
# so that when the admin sends /approve or /deny, we can resolve the
# original session's pending approval.  Multiple concurrent delegations
# to the same admin are supported (each session_key gets its own entry).
#
# The admin_chat_key format is "platform:chat_id".

_delegation_map: dict[str, dict[str, dict[str, Any]]] = {}
_delegation_lock = threading.Lock()
_DELEGATION_TTL = 600  # 10 minutes


def _admin_chat_key(platform: str, chat_id: str) -> str:
    """Build the lookup key for the delegation map."""
    return f"{str(platform).strip().lower()}:{str(chat_id).strip()}"


def register_delegation(
    *,
    admin_platform: str,
    admin_chat_id: str,
    session_key: str,
    user_platform: str,
    user_chat_id: str,
    user_chat_meta: Any = None,
    command: str = "",
    description: str = "",
    request_id: Optional[str] = None,
) -> None:
    """Register a pending delegation: admin_chat → original session.

    Called when an approval is redirected to an admin.  Supports multiple
    concurrent delegations to the same admin (keyed by session_key).
    ``request_id`` binds the entry to the exact approval it routes, so
    :func:`is_session_delegated_away` can keep the self-approve gate closed for
    as long as that approval is still pending even after ``_DELEGATION_TTL``.
    """
    key = _admin_chat_key(admin_platform, admin_chat_id)
    rid = str(request_id or "")
    entry = {
        "session_key": session_key,
        "user_platform": user_platform,
        "user_chat_id": user_chat_id,
        "user_chat_meta": user_chat_meta,
        "command": command,
        "description": description,
        "request_id": rid,
        "request_ids": {rid} if rid else set(),
        "created_at": time.monotonic(),
    }
    with _delegation_lock:
        sessions = _delegation_map.setdefault(key, {})
        # One entry per (admin chat, session): a second pending approval in the same
        # session REPLACES the entry, so carry the earlier request ids forward —
        # otherwise settling the newer approval would drop the older one from the
        # gate's view while it is still pending and still delegated away.
        previous = sessions.get(session_key)
        if previous:
            carried = previous.get("request_ids") or (
                {str(previous["request_id"])} if previous.get("request_id") else set())
            entry["request_ids"] = set(carried) | entry["request_ids"]
        sessions[session_key] = entry
    logger.info(
        "[approval-delegation] Registered: admin=%s → session=%s cmd=%s",
        key, session_key[:16], command[:60],
    )


def _bound_request_ids(entry: dict[str, Any]) -> set[str]:
    """The approval request ids this delegation entry binds (legacy: the single one)."""
    bound = entry.get("request_ids")
    if bound:
        return set(bound)
    return {str(entry["request_id"])} if entry.get("request_id") else set()


def _bound_pending(entry: dict[str, Any], session_key: str) -> bool:
    """Whether an approval this entry binds is still in *session_key*'s live queue.

    Expiry must never *prune* such an entry: ``is_session_delegated_away`` keeps
    the self-approve gate closed on exactly this evidence, so deleting it on a
    stale lookup (any message in the admin's chat runs ``resolve_delegation``)
    would re-open the gate while the delegated approval is still pending.
    """
    bound = _bound_request_ids(entry)
    if not bound:
        return False
    try:
        from approval.gate import list_gateway_approvals
        pending = {str(p.get("request_id")) for p in list_gateway_approvals(session_key) if p.get("request_id")}
    except Exception:
        return False
    return bool(bound & pending)


def resolve_delegation(platform: str, chat_id: str) -> Optional[dict[str, Any]]:
    """Look up a pending delegation for the given admin chat.

    Returns the most recent delegation entry dict, or None if no pending
    delegation.  Automatically prunes stale entries.
    """
    key = _admin_chat_key(platform, chat_id)
    now = time.monotonic()
    with _delegation_lock:
        sessions = _delegation_map.get(key)
        if not sessions:
            return None
        # Prune stale entries (unless an approval they bind is still pending) and
        # find the most recent.
        stale = [sk for sk, e in sessions.items()
                 if now - e["created_at"] > _DELEGATION_TTL and not _bound_pending(e, sk)]
        for sk in stale:
            del sessions[sk]
        if not sessions:
            _delegation_map.pop(key, None)
            return None
        # Return the most recent entry (safe: empty-sessions guard above)
        return max(sessions.values(), key=lambda e: e["created_at"])


def resolve_delegation_for_session(platform: str, chat_id: str, session_key: str) -> Optional[dict[str, Any]]:
    """Look up a specific delegation entry by admin chat + session_key."""
    key = _admin_chat_key(platform, chat_id)
    with _delegation_lock:
        sessions = _delegation_map.get(key)
        if not sessions:
            return None
        entry = sessions.get(session_key)
        if entry is None:
            return None
        if time.monotonic() - entry["created_at"] > _DELEGATION_TTL:
            # Only drop it when nothing it binds is still pending (see _bound_pending).
            if not _bound_pending(entry, session_key):
                del sessions[session_key]
                if not sessions:
                    _delegation_map.pop(key, None)
            return None
        return entry


def is_session_delegated_away(session_key: str) -> bool:
    """True when a live delegation entry routes *session_key*'s approval to an
    admin chat.

    The redirect only re-routes the *notification* — the agent thread keeps
    blocking on its local queue entry — so without this check a non-admin could
    type ``/approve`` in their own chat and resolve the very approval that was
    delegated away from them (the delegation map is keyed by the ADMIN's chat,
    so the delegation path never looks at the user's session).  The gateway
    approve handler consults this to keep approval authority with the admin
    while a delegation is live; ``/deny`` stays allowed (refusing is always
    safe) and a session whose redirect failed (no entry) keeps the normal
    self-approve UX.

    Liveness is TTL-or-pending: an entry is "away" while it is inside
    ``_DELEGATION_TTL`` OR — even after the TTL — while any approval it binds
    (by ``request_id``) is still in this session's pending queue.  The second
    clause closes a self-approve window when ``approvals.timeout`` is configured
    larger than ``_DELEGATION_TTL``: without it the entry would look expired
    (gate open) while the approval it delegated is still pending.  An entry
    accumulates a *set* of request ids, because a session can have several
    approvals pending at once and the map keeps one entry per (admin chat,
    session): settling the newer one must not drop the older one from the gate.
    An entry with no recorded ``request_id`` (older card paths) falls back to the
    TTL alone, so it can never false-block a newer, unrelated approval.
    """
    if not session_key:
        return False
    now = time.monotonic()
    candidates: list[set[str]] = []
    with _delegation_lock:
        for sessions in _delegation_map.values():
            entry = sessions.get(session_key)
            if entry is None:
                continue
            if now - entry["created_at"] <= _DELEGATION_TTL:
                return True  # within TTL — live
            bound = _bound_request_ids(entry)
            if bound:
                candidates.append(bound)
    if not candidates:
        return False
    # Past TTL: still "away" only if a bound request id is in the live queue.
    try:
        from approval.gate import list_gateway_approvals
        pending_ids = {str(p.get("request_id")) for p in list_gateway_approvals(session_key) if p.get("request_id")}
    except Exception:
        return False
    return any(rid in pending_ids for bound in candidates for rid in bound)


def clear_delegation(platform: str, chat_id: str, session_key: Optional[str] = None) -> None:
    """Remove a delegation entry after it's been resolved.

    If session_key is given, only that entry is removed.  Otherwise all
    entries for the admin chat are removed.
    """
    key = _admin_chat_key(platform, chat_id)
    with _delegation_lock:
        if session_key:
            sessions = _delegation_map.get(key)
            if sessions:
                sessions.pop(session_key, None)
                if not sessions:
                    _delegation_map.pop(key, None)
        else:
            _delegation_map.pop(key, None)


def clear_all_delegations() -> None:
    """Clear all delegation state (e.g. on gateway shutdown)."""
    with _delegation_lock:
        _delegation_map.clear()


def _pending_ids_in_order(session_key: str) -> list[str]:
    """Pending approval request ids for *session_key*, oldest first."""
    try:
        from approval.gate import list_gateway_approvals
        return [str(p.get("request_id")) for p in list_gateway_approvals(session_key) if p.get("request_id")]
    except Exception:
        return []


def pending_delegations_for_admin(
    platform: str, chat_id: str,
) -> list[tuple[str, dict[str, Any], list[str]]]:
    """Live delegated approvals routed to this admin chat.

    Returns ``(session_key, entry, pending_request_ids)``, oldest request first,
    for sessions whose delegation entry still binds at least one *pending*
    request.  ``pending_request_ids`` is the intersection of the entry's
    recorded ``request_ids`` with the session's live approval queue, so a typed
    ``/approve`` / ``/deny`` from the admin can only ever resolve requests that
    were actually delegated to them — never an unrelated pending approval in the
    same session (e.g. one whose redirect fell back to the user's own chat).
    Entries whose bound requests all settled are dropped here (a button answer
    never runs the typed path), and legacy entries with no bound id are kept
    for the TTL like :func:`resolve_delegation` does.
    """
    key = _admin_chat_key(platform, chat_id)
    now = time.monotonic()
    out: list[tuple[str, dict[str, Any], list[str]]] = []
    with _delegation_lock:
        sessions = _delegation_map.get(key)
        if not sessions:
            return []
        for sk in list(sessions):
            entry = sessions[sk]
            bound = _bound_request_ids(entry)
            pending = _pending_ids_in_order(sk)
            if bound:
                targets = [rid for rid in pending if rid in bound]
                if not targets:
                    del sessions[sk]
                    continue
                out.append((sk, entry, targets))
            else:
                if now - entry["created_at"] > _DELEGATION_TTL or not pending:
                    del sessions[sk]
                    continue
                out.append((sk, entry, list(pending)))
        if not sessions:
            _delegation_map.pop(key, None)
    return out


def release_delegation_request(
    platform: str, chat_id: str, session_key: str, request_id: Optional[str] = None,
) -> None:
    """Drop one settled request from a delegation entry (entry removed once empty).

    A session can have several delegated approvals bound to one entry; settling
    one (button click, typed answer, timeout) must not clear the entry while
    another bound approval is still pending — that would open the self-approve
    gate and lose the admin's typed resolution for the rest.
    """
    key = _admin_chat_key(platform, chat_id)
    rid = str(request_id or "")
    with _delegation_lock:
        sessions = _delegation_map.get(key)
        if not sessions:
            return
        entry = sessions.get(session_key)
        if entry is None:
            return
        bound = set(entry.get("request_ids") or ())
        if rid:
            bound.discard(rid)
            if str(entry.get("request_id") or "") == rid:
                entry["request_id"] = next(iter(bound), "")
            if bound:
                entry["request_ids"] = bound
                return
        sessions.pop(session_key, None)
        if not sessions:
            _delegation_map.pop(key, None)


def register_delegation_settle(
    *,
    runner: Any,
    admin_platform: str,
    admin_chat_id: str,
    session_key: str,
    request_id: Optional[str],
    admin_adapter: Any,
    card_message_id: Optional[str] = None,
    command: str = "",
    description: str = "",
    timeout_s: Optional[int] = None,
) -> None:
    """Tie a delegation entry to its approval's lifecycle.

    On ANY settlement (admin button/typed answer, timeout, withdrawal) the
    settled request is released from the delegation entry so
    ``is_session_delegated_away`` stops gating the session and typed resolution
    stops seeing it.  On a timeout the admin's chat gets the same "did not run"
    notice the in-session prompt path sends (``register_timeout_notice``).
    """
    if not session_key or not request_id:
        return
    try:
        from approval.gate import observe_gateway_settle, register_gateway_settle

        def _release(_reason: str = "") -> None:
            release_delegation_request(admin_platform, admin_chat_id, session_key, request_id)

        def _settle(reason: str) -> None:
            _release(reason)
            if reason != "timeout":
                return
            try:
                _schedule_admin_timeout_notice(
                    runner, admin_adapter, admin_chat_id, card_message_id,
                    command, description, timeout_s)
            except Exception:
                logger.debug("[approval-delegation] timeout notice failed", exc_info=True)

        register_gateway_settle(session_key, request_id, _settle)
        observe_gateway_settle(session_key, request_id, _release)
    except Exception:
        logger.debug("[approval-delegation] settle registration failed", exc_info=True)


def _schedule_admin_timeout_notice(
    runner: Any, adapter: Any, chat_id: str, card_message_id: Optional[str],
    command: str, description: str, timeout_s: Optional[int],
) -> None:
    """Post the 'timed out — did not run' notice into the ADMIN's chat."""
    from gateway.platforms.base_exec_approval import approval_timeout_seconds, ea_default_reason_text
    from gateway.run_turn_runner_approval_settle import _post_timeout_notice

    class _AdminNoticeCtx:
        _status_adapter = adapter
        _status_chat_id = chat_id
        _status_thread_metadata = None
        source = None  # not a bot: automatic notices allowed

    ts = approval_timeout_seconds() if timeout_s is None else timeout_s
    flagged = description or ea_default_reason_text()
    runner._schedule(
        _post_timeout_notice(_AdminNoticeCtx(), command, card_message_id, int(ts), flagged),
        "Delegation approval timeout notice scheduling error",
    )
