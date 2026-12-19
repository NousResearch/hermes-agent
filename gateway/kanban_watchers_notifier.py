"""Kanban notifier: claim terminal task events per subscription and deliver them.

``GatewayKanbanWatchersMixin._kanban_notifier_watcher`` owns the loop and
the GC cadence; the per-tick claim (``_notifier_collect``) and the
per-subscription delivery (``_KanbanNotification``) live here.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from functools import partial
from pathlib import Path
import weakref
from typing import Any, Callable, Optional

from agent.i18n import t

from gateway.kanban_watchers_common import _list_boards, _to_thread_process_service, logger
from gateway.wake import session_owned_by_profile


def _kbc():
    from hermes_cli import kanban_db_connect
    return kanban_db_connect


def _kbn():
    from hermes_cli import kanban_db_notify
    return kanban_db_notify


def _pin_first():
    """Machine-flow board resolution: env pins outrank the enumerated slug.

    The slug here came from ``list_boards()``, not from a user — on a box whose
    env pins ``HERMES_KANBAN_DB`` every board must resolve to the pinned file
    or the notifier reads per-slug DBs nobody writes (see
    ``kanban_db.pin_first_board_resolution``)."""
    from hermes_cli import kanban_db
    return kanban_db.pin_first_board_resolution()

# "status" covers dashboard drag-drop and `_set_status_direct()`.
# ``review_requested`` wakes the origin like a block but is not one;
# the task is not archived so later review cycles keep notifying.
TERMINAL_KINDS = ("completed", "blocked", "gave_up", "crashed", "timed_out", "status", "archived", "unblocked", "block_loop_detected", "review_requested", "changes_requested")
# Kinds that hand a decision back to the origin, which must take a turn.
# status/archived/unblocked are bookkeeping.
_WAKE_KINDS = ("completed", "gave_up", "crashed", "timed_out", "blocked", "review_requested", "changes_requested", "block_loop_detected")


def diagnostic_event(ev) -> bool:
    """Infrastructure attention is distinct from an explicit owner decision."""
    if ev.kind in {"crashed", "timed_out", "gave_up"}:
        return True
    if ev.kind in {"blocked", "block_loop_detected"}:
        return (ev.payload or {}).get("kind") != "needs_input"
    return ev.kind == "status" and (ev.payload or {}).get("status") in {"blocked", "triage"}
# Consecutive send failures (adapter raised OR reported SendResult(success=False))
# before a sub is dropped as a dead chat. 12 ≈ 60s at the 5s cadence: a transient
# API outage must not permanently unsubscribe a live review-gate channel.
# Subscriptions are removed only when the task reaches the irreversible archived status. ``done`` is
# reversible in review/controller flows, so removing its subscription would silence a later reopen. We used
# to also unsub on any terminal event kind (gave_up / crashed / timed_out / blocked), but that silently
# dropped the user out of the loop whenever the dispatcher respawned the task: a worker that crashes, gets
# reclaimed, runs again, and crashes a second time would only notify on the first crash because the
# subscription was deleted after the first event. Same shape as the reblock-after-unblock cycle that PR
# #22941 fixed for `blocked`. Keeping the subscription alive until the task is archived lets the cursor
# (advanced atomically by claim_unseen_events_for_sub) handle dedup, and any retry-loop event reaches the
# user. Per-subscription send-failure counter. Adapter.send raising means the chat is dead (deleted, bot
# kicked, etc.) — after N consecutive send failures the sub is dropped so we don't spin against a dead chat
# every 5 seconds forever. A genuinely dead chat still drops, just ~60s later — a fine trade for an
# unattended gate where a false drop means silent work pileup.
MAX_SEND_FAILURES = 12

_LOCAL_PATH_RE = re.compile(r"(?<![\w:/])(?:/(?:Users|home|private|tmp|var|etc|workspace)/[^\s,;]+|" r"[A-Za-z]:\\[^\s,;]+)")


def _safe_review_reason(value: Any, limit: int = 160) -> str:
    """Return a mobile-friendly review reason safe for external delivery."""
    from agent.redact import redact_sensitive_text

    reason = redact_sensitive_text("" if value is None else str(value), force=True, redact_url_credentials=True)
    reason = " ".join(_LOCAL_PATH_RE.sub("[local path]", reason).split())
    if len(reason) > limit:
        reason = reason[: limit - 1].rstrip() + "…"
    return reason


def _wake_scope_id(adapter: Any, sub: dict) -> Optional[str]:
    """Return the tenant scope (Slack workspace) a subscription's wake keys to.

    ``build_session_key()`` includes ``scope_id`` on multi-tenant platforms,
    so the wake must carry the same scope as inbound messages. Persisted
    ``delivery_metadata`` wins (it records the creating scope); the adapter's
    live chat → scope map only covers rows without metadata. ``None`` means
    unscoped, matching an unscoped platform's key.
    """
    delivery_meta = sub.get("delivery_metadata")
    if isinstance(delivery_meta, dict):
        for key in ("scope_id", "guild_id", "slack_team_id", "team_id"):
            value = delivery_meta.get(key)
            if value:
                return str(value)
    resolver = getattr(adapter, "scope_id_for_chat", None)
    if not callable(resolver):
        return None
    try:
        resolved = resolver(str(sub.get("chat_id") or ""))
    except Exception as exc:
        # An adapter-side lookup failure yields no scope, never an error.
        logger.debug("kanban notifier: scope lookup failed for chat %s: %s", sub.get("chat_id"), exc, exc_info=True)
        return None
    return str(resolved) if resolved else None


_ANCHORLESS_WARNED: set[tuple] = set()

# Chat types whose ``chat_id`` is the thread's own id, not the conversation it lives in: only those
# rows need a recorded ``parent_chat_id`` to be placed under a channel-level route.
_THREAD_CHAT_TYPES = frozenset({"thread", "forum", "forum_post", "forum-post", "topic"})


def _chat_type_of(sub: dict, metadata: dict) -> str:
    """The subscription's chat type, normalized; ``""`` when the row records none."""
    return str(sub.get("chat_type") or metadata.get("chat_type") or "").strip().lower()


def _warn_anchorless_thread_sub_once(sub: dict, platform: str) -> None:
    """A thread-shaped subscription without ``parent_chat_id`` cannot match a channel-level
    ``profile_routes`` entry, so the fail-closed route gate skips it on every tick. Say so ONCE per
    row at WARNING — a subscription that can never deliver was invisible below DEBUG (#110919)."""
    metadata = sub.get("delivery_metadata") or {}
    thread_like = bool(sub.get("thread_id")) or _chat_type_of(sub, metadata) in _THREAD_CHAT_TYPES
    if not thread_like or metadata.get("parent_chat_id"):
        return
    key = (sub.get("task_id"), platform, sub.get("chat_id"), sub.get("thread_id") or "")
    if key in _ANCHORLESS_WARNED:
        return
    _ANCHORLESS_WARNED.add(key)
    logger.warning(
        "kanban notifier: subscription for %s on %s thread %s has no parent_chat_id anchor and matched no "
        "profile route; it will not be delivered. Re-subscribe with `hermes kanban notify-subscribe ... "
        "--parent-chat-id <channel id> [--guild-id <guild id>]`.",
        sub.get("task_id"), platform, sub.get("chat_id"),
    )


_UNROUTABLE_WARNED: set[tuple] = set()


def _warn_unroutable_sub_once(sub: dict, platform: Any, message: str, *extra_args: Any) -> None:
    """A routed subscription the credential gate fail-closes is a permanent dead-end: delivery
    rewinds every tick with only a DEBUG line. Say so ONCE per row at WARNING, mirroring
    ``_warn_anchorless_thread_sub_once`` (#115460)."""
    key = (sub.get("task_id"), platform, sub.get("chat_id"), sub.get("thread_id") or "")
    if key in _UNROUTABLE_WARNED:
        return
    _UNROUTABLE_WARNED.add(key)
    logger.warning(message, sub.get("task_id"), getattr(platform, "value", platform),
                   sub.get("chat_id"), *extra_args)


def _platform_names(mapping: Any) -> set[str]:
    """Lower-cased platform names of an adapters mapping (Platform enums or strings)."""
    return {getattr(platform, "value", str(platform)).lower() for platform in mapping}


def _adapter_for_subscription(runner: Any, platform: Any, sub: dict, owner_profile: Optional[str]) -> Any:
    """Resolve a durable route without turning a missing secondary bot into primary authority."""
    adapter = runner._authorization_adapter(platform, owner_profile)
    config = getattr(runner, "config", None)
    if not getattr(config, "multiplex_profiles", False):
        return adapter
    primary = runner.adapters.get(platform)
    if adapter is not None and adapter is not primary:
        return adapter
    profile = owner_profile or getattr(runner, "_kanban_notifier_profile", None)
    primary_profile = getattr(runner, "_primary_profile_name", None) or runner._active_profile_name()
    profile = profile or primary_profile
    # A profile holding its OWN adapter for this platform is an independent credential boundary —
    # ``_authorization_adapter`` already answered for it, so the primary never stands in. Adapters
    # on OTHER platforms do not gate this one: the primary bot is the only credential serving the
    # pinned chat, for inbound turns and for these notifications alike (#115460).
    own_adapters = (getattr(runner, "_profile_adapters", {}) or {}).get(profile) or {}
    if getattr(platform, "value", str(platform)).lower() in _platform_names(own_adapters):
        return None
    metadata = sub.get("delivery_metadata") or {}
    guild = metadata.get("scope_id") or metadata.get("guild_id")
    parent = metadata.get("parent_chat_id")
    chat, thread = sub.get("chat_id"), sub.get("thread_id") or None
    user_id = sub.get("user_id") or None
    chat_type = _chat_type_of(sub, metadata)
    thread_like = bool(thread) or chat_type in _THREAD_CHAT_TYPES
    # The anchor a channel route may stand in for. Only a KNOWN non-thread ``chat_type`` proves
    # ``chat`` is the conversation a thread lives in: a DM or a channel carries its own parent, so
    # only a route that really names that chat may claim it — standing the ROUTE's chat in instead
    # let any channel route on the platform match itself and refuse a DM thread the default profile
    # owns (#151520). Known means supplied by the subscriber (``add_notify_sub`` copies it into the
    # metadata): the row column defaults to 'dm' when none was given, so a CLI Discord thread row
    # storing the thread's own id in ``chat_id`` would read as hosted. Such a row, and an untyped
    # legacy one, has no knowable parent and the ordered gate keeps its historical assumption: an
    # earlier channel route is never skipped (#110919).
    stated_type = str(metadata.get("chat_type") or "").strip().lower()
    hosted_parent = chat if thread_like and stated_type and stated_type not in _THREAD_CHAT_TYPES else None
    # Preserve canonical route order, including equal-specificity ties. An older
    # row missing an anchor must not skip a potentially winning route. Reuse the
    # route's matcher (including platform-specific identity aliases), not a second
    # hand-maintained equality implementation.
    for route in getattr(config, "profile_routes", None) or []:
        if route.matches(platform.value, guild_id=guild, chat_id=chat,
                         thread_id=thread, parent_chat_id=parent, user_id=user_id):
            if route.profile != profile:
                _warn_unroutable_sub_once(
                    sub, platform,
                    "kanban notifier: subscription for %s on %s chat %s is stamped with profile %s but a "
                    "profile_routes entry pins that chat to profile %s; it will not be delivered. "
                    "Re-subscribe with `hermes kanban notify-subscribe ... --notifier-profile %s`.",
                    profile, route.profile, route.profile)
                return None
            from gateway.run import _multiplex_profile_homes
            served = {name for name, _home in _multiplex_profile_homes(config)}
            return primary if profile in served else None
        if route.matches(platform.value, guild_id=guild or route.guild_id, chat_id=chat,
                         thread_id=thread,
                         parent_chat_id=parent or hosted_parent or (route.chat_id if thread_like else None),
                         user_id=user_id or route.user_id):
            return None
    # A stateless (api_server) subscription carries a RAW session id, not a routable chat, so no
    # profile_routes entry can anchor it — and a platform-wide api_server route would deny the
    # default profile's own api_server destinations. The shared listener mirrors /p/<profile>/ for
    # every served profile, so the owner's own session store is the proof: authorize exactly the
    # session that lives in the served profile's state.db, never the platform. The default profile
    # keeps the historical fallthrough below (no store read).
    if profile != primary_profile and getattr(platform, "value", platform) == "api_server" \
            and session_owned_by_profile(config, profile, chat):
        return primary
    return primary if profile == primary_profile else None


# --- Collection (runs in a worker thread) ---


class _Collector:
    """One tick's claim state: which profiles/platforms this gateway serves and the GC gate."""

    def __init__(self, runner: Any, kb: Any, *, notifier_profile: Optional[str], gc_due: bool, gc_retention_days: int) -> None:
        self.runner = runner
        self.kb = kb
        self.notifier_profile = notifier_profile
        self.gc_due = gc_due
        self.gc_retention_days = gc_retention_days
        self.deliveries: list[dict] = []
        self.include_unowned = runner._owns_kanban_dispatcher_lock()
        self.profile_adapters = getattr(runner, "_profile_adapters", {})
        self.notifier_profiles = {notifier_profile}
        self.notifier_profiles.update(str(p).strip() for p in self.profile_adapters if str(p).strip())
        config = getattr(runner, "config", None)
        if getattr(config, "multiplex_profiles", False):
            self.notifier_profiles.update(
                route.profile for route in config.profile_routes
                if route.enabled and route.platform in _platform_names(runner.adapters)
            )
        # Include every platform any secondary profile has live. This is only a
        # coarse pre-filter; exact destination authorization runs before claim
        # and again at delivery, rewinding if the route or adapter changed.
        self.active_platforms = _platform_names(runner.adapters).union(
            *(_platform_names(m) for m in self.profile_adapters.values()))

    def collect(self) -> list[dict]:
        if not self.active_platforms:
            logger.debug("kanban notifier: no connected adapters; skipping tick")
            return self.deliveries
        # Poll each resolved DB path once: several slugs can map to one DB when
        # HERMES_KANBAN_DB pins the board path. The whole tick resolves pin-first:
        # on a dispatcher-pinned box each enumerated slug must map to the pinned
        # DB, never to that slug's own (empty) physical file.
        kb = self.kb
        with _pin_first():
            seen_db_paths: set[str] = set()
            for board_meta in _list_boards(kb):
                slug = board_meta.get("slug") or kb.DEFAULT_BOARD
                db_path = board_meta.get("db_path")
                try:
                    resolved_db_path = str(Path(db_path).expanduser().resolve()) if db_path else str(kb.kanban_db_path(slug).resolve())
                except Exception:
                    resolved_db_path = f"slug:{slug}"
                if resolved_db_path in seen_db_paths:
                    logger.debug("kanban notifier: skipping duplicate board slug %s for DB %s", slug, resolved_db_path)
                    continue
                seen_db_paths.add(resolved_db_path)
                self.collect_board(slug)
        return self.deliveries

    def _board_has_subs(self, slug: str) -> bool:
        """Cheap read-only probe before the writable connect() (schema init, WAL
        sidecars, checkpoints); a probe failure falls back to the writable open."""
        try:
            count = _kbn().count_notify_subs(
                board=slug, notifier_profiles=self.notifier_profiles, include_unowned=self.include_unowned)
        except Exception as exc:
            logger.debug("kanban notifier: read-only subscription probe failed "
                         "for board %s (%s); falling back to writable open", slug, exc)
            return True
        if count == 0:
            logger.debug("kanban notifier: board %s has no subscriptions owned by %s; skipping open",
                         slug, sorted(self.notifier_profiles))
        return count != 0

    def _gc_stale_subs(self, conn: Any, slug: str) -> None:
        """Best-effort stale-sub sweep: a failed sweep never blocks delivery; the next hourly gate retries."""
        try:
            _purged = _kbn().purge_stale_done_notify_subs(conn, max_age_days=self.gc_retention_days)
            if _purged:
                logger.info("kanban notifier: purged %d stale done/blocked-task subscription(s) on board %s (retention %dd)",
                            _purged, slug, self.gc_retention_days)
        except Exception as _gc_exc:
            logger.debug("kanban notifier: stale-sub GC failed for board %s: %s", slug, _gc_exc)

    def _claim_for_sub(self, conn: Any, slug: str, sub: dict) -> Optional[dict]:
        """Claim one subscription's unseen events; None when skipped or nothing new."""
        owner_profile = sub.get("notifier_profile") or None
        platform = (sub.get("platform") or "").lower()
        if platform not in self.active_platforms:
            logger.debug("kanban notifier: subscription for %s on %s skipped; adapter not connected",
                         sub.get("task_id"), platform or "<missing>")
            return None
        from gateway.config import Platform
        if _adapter_for_subscription(self.runner, Platform(platform), sub, owner_profile or self.notifier_profile) is None:
            _warn_anchorless_thread_sub_once(sub, platform)
            return None
        old_cursor, cursor, events = _kbn().claim_unseen_events_for_sub(
            conn, task_id=sub["task_id"], platform=sub["platform"], chat_id=sub["chat_id"],
            thread_id=sub.get("thread_id") or "", kinds=TERMINAL_KINDS,
        )
        if not events:
            return None
        task = self.kb.get_task(conn, sub["task_id"])
        logger.debug("kanban notifier: claimed %d event(s) for %s on board %s cursor %s→%s",
                     len(events), sub["task_id"], slug, old_cursor, cursor)
        return {"sub": sub, "old_cursor": old_cursor, "cursor": cursor, "events": events, "task": task, "board": slug}

    def collect_board(self, slug: str) -> None:
        """Claim events on one board, appending delivery dicts to ``deliveries``."""
        if not self._board_has_subs(slug):
            return
        try:
            conn = _kbc().connect(board=slug)
        except Exception as exc:
            logger.debug("kanban notifier: cannot open board %s: %s", slug, exc)
            return
        try:
            if self.gc_due:
                self._gc_stale_subs(conn, slug)
            # No explicit init_db(): connect() already runs the migration once per
            # process, and init_db() would re-run it on a second connection racing
            # the first.
            subs = _kbn().list_notify_subs(conn, notifier_profiles=self.notifier_profiles, include_unowned=self.include_unowned)
            if not subs:
                logger.debug("kanban notifier: board %s has no subscriptions", slug)
            for sub in subs:
                try:
                    claimed = self._claim_for_sub(conn, slug, sub)
                    if claimed is not None:
                        self.deliveries.append(claimed)
                except Exception as sub_exc:
                    # One bad subscription must not block the rest of the tick.
                    logger.warning("kanban notifier: subscription for %s on board %s failed: %s",
                                   sub.get("task_id"), slug, sub_exc)
        finally:
            conn.close()


def _notifier_collect(runner: Any, kb: Any, *, notifier_profile: Optional[str], gc_due: bool, gc_retention_days: int) -> list[dict]:
    """Claim unseen terminal events for every owned subscription on every board.

    Each gateway polls only subscriptions owned by profiles whose adapters it
    hosts; legacy rows without a profile stamp are visible only to the process
    holding the singleton dispatcher lock.
    """
    return _Collector(
        runner, kb, notifier_profile=notifier_profile, gc_due=gc_due, gc_retention_days=gc_retention_days,
    ).collect()


# --- Per-event message formatting: kind -> (msg, wake_handoff, wake_review_detail) ---
# ``None`` for handoff / review_detail leaves the accumulated wake value untouched.


def _payload(ev: Any, key: str) -> Any:
    """Shared "payload present and truthy" read."""
    return ev.payload.get(key) if ev.payload and ev.payload.get(key) else None


def _clip(ev: Any, key: str, msg_key: str, limit: int) -> str:
    """Catalog message ``msg_key`` (``{value}`` placeholder) rendered with the truncated payload
    value, or ``""`` when absent."""
    value = _payload(ev, key)
    return t(msg_key, value=str(value)[:limit]) if value else ""


_NL = "\n{}"


def _first_line(text: str, limit: int) -> str:
    lines = text.strip().splitlines()
    return lines[0][:limit] if lines else text[:limit]


# A worker's handoff is often wrapped in a shell/JSON envelope (``bash`` tool
# output, ``cat`` of a file, a JSON dump). The live chat must carry the RESULT,
# not the envelope, so pick the first line that is not machine bookkeeping.
_SERVICE_LINE = re.compile(
    r"^\s*(\$|>|#!|```|~~~|\{|\[|\"|'|"
    # ``key: value`` only when the key looks machine-made (has _ . or -):
    # a bare ``PR: <url>`` or ``Готово: …`` is a human result line.
    r"[A-Za-z_][\w.-]*[_\.-][\w.-]*\s*[:=]\s*\S*$|"
    r"exit(_code)?\s*[:=]|stdout\s*[:=]|stderr\s*[:=]|output\s*[:=]|"
    r"total_lines|file_size|bytes_written|verified|lint\s*:|"
    r"ran `|exit code|process exited|command:|cwd:|"
    r"Traceback \(most recent call last\)|\s+File \"|\^\^\^)"
)

# …and sometimes the worker's RESULT is the envelope itself: a step log of
# ``SHELL_PID=…, TASK=…, WS=…`` lines. Those never carry the human outcome.
_SERVICE_TOKEN = re.compile(
    r"SHELL_PID|WS=|pwd=|hostname=|TASK=|workspace|run_id|HERMES_|"
    r"\bpid\s*[:=]|exit(_code)?\s*[:=]|stdout|stderr|command\s*[:=]|cwd\s*[:=]|"
    r"Traceback \(most recent call last\)|^\s*Шаг\s*\d|^\s*Step\s*\d",
    re.IGNORECASE,
)

# Absolute filesystem paths (and bare card ids) are service detail: the live
# chat gets the essence, «Логи» gets the raw text. The lookbehind keeps URLs
# (``https://host/path``) and relative paths intact.
_PATH = re.compile(r"(?<![:\w/])/(?:[\w.\-]+/)+[\w.\-]*")
_CARD_ID = re.compile(r"\b[ts]_[0-9a-f]{6,}\b")


def _human_essence(text: Any, limit: int = 200) -> str:
    """First human-readable line of a handoff, or ``""`` when it is all service noise."""
    if not text:
        return ""
    for line in str(text).splitlines():
        line = line.strip()
        if not line or _SERVICE_LINE.match(line) or _SERVICE_TOKEN.search(line):
            continue
        return _CARD_ID.sub("[card]", _PATH.sub("[path]", line))[:limit]
    return ""


# ``resolve_profile_env`` reads a file; cache it per mtime so a batch of cards
# does not re-read the profile ``.env`` once per message.
_PROFILE_ENV_CACHE: dict[str, tuple] = {}


def _group_deliveries(deliveries: list) -> list:
    """Fold one tick's claims into ``[(primary, [members, ...]), ...]``.

    Cards that land in the same tick for the same destination are ONE batch for
    the human: a single digest and a single wake, not one message per card.
    The primary is the oldest claim (it carries the batch's wake target); the
    rest ride along and only settle their own cursors.
    """
    groups: dict = {}
    for d in deliveries:
        sub = d["sub"]
        key = (sub["platform"], sub["chat_id"], sub.get("thread_id") or "",
               sub.get("notifier_profile") or "", d.get("board"))
        groups.setdefault(key, []).append(d)
    out = []
    for members in groups.values():
        members.sort(key=lambda d: d["cursor"])
        out.append((members[0], members[1:]))
    return out


def _fmt_completed(ev, n) -> tuple:
    # Prefer the run summary from the event payload; fall back to task.result for legacy rows.
    wake_handoff = None
    payload_summary = _payload(ev, "summary")
    if payload_summary:
        wake_handoff = _first_line(str(payload_summary), 200)
    elif n.task and n.task.result:
        wake_handoff = _first_line(n.task.result, 160)
    handoff = f"\n{wake_handoff}" if wake_handoff is not None else ""
    return t("gateway.kanban.ping.completed", head=n.head, title=n.title, handoff=handoff), wake_handoff, None


def _fmt_review_requested(ev, n) -> tuple:
    # Implementation done; task moved to the review lane. Carry the handoff
    # into the wake turn like ``completed`` so the reviewer needn't re-read the board.
    handoff = ""
    wake_handoff = None
    summary = _payload(ev, "summary")
    if summary:
        summary = str(summary)
        handoff = f"\n{summary[:200]}"
        wake_handoff = _first_line(summary, 200)
    return t("gateway.kanban.ping.review_requested", head=n.head, title=n.title, handoff=handoff), wake_handoff, None


def _fmt_changes_requested(ev, n) -> tuple:
    payload = ev.payload or {}
    reason = _safe_review_reason(payload.get("reason"))
    reviewer = _safe_review_reason(payload.get("reviewer"), 48)
    implementer = _safe_review_reason(payload.get("implementer"), 48)
    reason_text = reason or t("gateway.kanban.ping.changes_default_reason")
    provenance = t("gateway.kanban.ping.reviewer_suffix", reviewer=reviewer) if reviewer else ""
    if implementer:
        provenance += t("gateway.kanban.ping.implementer_suffix", implementer=implementer)
    msg = t("gateway.kanban.ping.changes_requested",
            board_tag=n.board_tag, task_id=n.task_id, reason=reason_text, provenance=provenance)
    return msg, None, reason_text


def _fmt_block_loop_detected(ev, n) -> tuple:
    """Re-blocked for the same cause past the limit and routed to `triage`.

    It emits no blocked/status event, so ping loudly here. A repeated-block
    circuit breaker establishes that orchestration attention is needed; it
    does NOT establish that a human decision or owner input exists. Use
    neutral orchestration wording unless the block was typed as a genuine
    owner-input request (`needs_input`, the only kind that carries a concrete
    question for the owner).
    """
    kind = _payload(ev, "kind")
    decision = kind == "needs_input"
    msg = t(
        "gateway.kanban.ping.triage", head=n.head,
        why=t("gateway.kanban.ping.triage_decision" if decision else "gateway.kanban.ping.triage_attention"),
        recurrences=_clip(ev, "recurrences", "gateway.kanban.ping.triage_recurrences", 200),
        reason=_clip(ev, "reason", "gateway.kanban.ping.reason_suffix", 160),
    )
    return msg, None, None


def _fmt_gave_up(ev, n) -> tuple:
    # The dispatcher auto-blocked the task after ``failures`` consecutive non-success attempts
    # (spawn failure, crash, or timeout alike): it is now Blocked and waiting for a human.
    failures = _payload(ev, "failures")
    count = (t("gateway.kanban.ping.failed_n_times", count=int(failures)) if failures
             else t("gateway.kanban.ping.kept_failing"))
    last = _clip(ev, "error", "gateway.kanban.ping.last_error", 160)
    return t("gateway.kanban.ping.gave_up", head=n.head, count=count, last=last, task_id=n.task_id), None, None


def _fmt_timed_out(ev, n) -> tuple:
    limit = int(_payload(ev, "limit_seconds") or 0)
    minutes = max(1, round(limit / 60)) if limit else 0
    span = t("gateway.kanban.ping.limit_minutes", minutes=minutes) if minutes else t("gateway.kanban.ping.limit_generic")
    return t("gateway.kanban.ping.timed_out", head=n.head, span=span), None, None


# archived / unblocked are claimed (so the cursor advances past them) but
# intentionally silent (no formatter), and excluded from _WAKE_KINDS so they
# never wake the creator.
_EVENT_FORMATTERS: dict[str, Callable[[Any, _KanbanNotification], tuple]] = {
    "completed": _fmt_completed,
    "blocked": lambda ev, n: (
        t("gateway.kanban.ping.blocked", head=n.head, reason=_clip(ev, "reason", "gateway.kanban.ping.reason_suffix", 160)),
        None, None,
    ),
    "gave_up": _fmt_gave_up,
    "crashed": lambda ev, n: (t("gateway.kanban.ping.crashed", head=n.head), None, None),
    "timed_out": _fmt_timed_out,
    "status": lambda ev, n: (t("gateway.kanban.ping.status", head=n.head, status=_payload(ev, "status") or ""), None, None),
    "review_requested": _fmt_review_requested,
    "changes_requested": _fmt_changes_requested,
    "block_loop_detected": _fmt_block_loop_detected,
}


# --- Delivery of one claimed batch (one subscription, N events) ---


class _KanbanNotification:
    """Deliver one subscription's claimed events, then settle the cursor.

    Both legs of notify+wake must succeed before settling. Sent pings have a
    separate durable checkpoint so wake retries do not resend them. Admission
    is at-least-once queueing, not an execution or final-response receipt.
    """

    def __init__(self, runner: Any, d: dict, *, platform_cls: Any, sub_fail_counts: dict,
                 group: Optional[list] = None, skip_ping: bool = False, skip_wake: bool = False) -> None:
        self.runner = runner
        self.d = d
        self.platform_cls = platform_cls
        self.sub_fail_counts = sub_fail_counts
        # Cards claimed in the same tick for the same destination are ONE batch:
        # one human digest, one wake, one set of cursors to settle.
        self.group: list = list(group or [])
        self.batch: list = [d, *self.group]
        self.skip_ping = skip_ping
        self.skip_wake = skip_wake
        self.group_ok = True
        self._group_pending = True
        # Which card claimed each event, so a member's events format with the
        # member's own head/title instead of the primary's.
        self._event_owner: dict = {}
        for _d in self.batch:
            for _ev in _d.get("events") or ():
                self._event_owner.setdefault(_ev.id, _d)
        self.sub = sub = d["sub"]
        self.task = task = d["task"]
        self.board_slug = d.get("board")
        self.platform_str = (sub["platform"] or "").lower()
        self.task_id = sub["task_id"]
        self.sub_profile = sub.get("notifier_profile") or ""
        self.title = (task.title if task else sub["task_id"])[:120]
        self.board_tag = t("gateway.kanban.ping.board_tag", board=self.board_slug) if self.board_slug else ""
        # Attribute the ping to the worker that did the work.
        tag = t("gateway.kanban.ping.assignee_tag", assignee=task.assignee) if task and task.assignee else ""
        self.head = t("gateway.kanban.ping.head", board_tag=self.board_tag, assignee_tag=tag, task_id=self.task_id)
        # The wake self-post path needs the key even when every event was skipped.
        self.sub_key = (sub["task_id"], sub["platform"], sub["chat_id"], sub.get("thread_id") or "")
        mode = sub.get("delivery_mode") or "notify"
        self.wake_agent = mode in ("notify+wake", "wake")
        self.send_passive = mode != "wake"
        # Worker handoff carried into the synthetic wake turn so the woken
        # creator doesn't re-decompose work already on the board.
        self.wake_handoff = self.wake_review_detail = self.session_key = self.synth = ""
        self.plat: Any = None
        self.adapter: Any = None
        self.is_push_adapter = True
        self.wake_kinds: set = set()

    # -- cursor / subscription ops (blocking, run in a fresh-context thread) --

    async def _rewind_group(self) -> None:
        """Undo the claim of every other card in this batch: their events went out with ours."""
        self.group_ok = False
        for md in self.group:
            await _to_thread_process_service(
                self.runner._kanban_rewind, md["sub"], md["cursor"], md.get("old_cursor", 0), md.get("board"),
            )

    async def rewind(self) -> None:
        await _to_thread_process_service(
            self.runner._kanban_rewind, self.sub, self.d["cursor"], self.d.get("old_cursor", 0), self.board_slug,
        )
        if self._group_pending:
            await self._rewind_group()

    async def advance(self) -> None:
        await _to_thread_process_service(self.runner._kanban_advance, self.sub, self.d["cursor"], self.board_slug)
        self._group_pending = False

    async def unsub(self) -> None:
        await _to_thread_process_service(self.runner._kanban_unsub, self.sub, self.board_slug)

    def clear_failures(self) -> None:
        self.sub_fail_counts.pop(self.sub_key, None)

    async def delivery_failed(self, fmt: str, prefix: tuple, drop_fmt: str, exc: Exception, exc_info: bool) -> None:
        """Bump the failure counter; drop the sub past the limit, else rewind the claim so the next tick retries."""
        fails = self.sub_fail_counts.get(self.sub_key, 0) + 1
        self.sub_fail_counts[self.sub_key] = fails
        logger.warning(fmt, *prefix, fails, MAX_SEND_FAILURES, exc, exc_info=exc_info)
        if fails >= MAX_SEND_FAILURES:
            logger.warning(drop_fmt, self.task_id, self.platform_str, fails)
            await self.unsub()
            self.clear_failures()
            if self._group_pending:
                await self._rewind_group()
        else:
            await self.rewind()

    async def _wake_failed(self, fmt: str, exc: Exception) -> None:
        drop_fmt = "kanban notifier: dropping subscription %s on %s after %d consecutive wake failures"
        await self.delivery_failed(fmt, (self.task_id,), drop_fmt, exc, True)

    # -- formatting --

    def _apply_context(self, d: dict) -> None:
        """Point the formatters at another card of the same batch."""
        sub, task = d["sub"], d.get("task")
        self.task = task
        self.task_id = sub["task_id"]
        self.title = (task.title if task else sub["task_id"])[:120]
        board = d.get("board")
        self.board_tag = t("gateway.kanban.ping.board_tag", board=board) if board else ""
        tag = t("gateway.kanban.ping.assignee_tag", assignee=task.assignee) if task and task.assignee else ""
        self.head = t("gateway.kanban.ping.head", board_tag=self.board_tag, assignee_tag=tag, task_id=self.task_id)

    def format_event(self, ev: Any) -> Optional[str]:
        """Render one event; accumulates wake handoff/review detail. None → silent kind."""
        formatter = _EVENT_FORMATTERS.get(ev.kind)
        if formatter is None:
            return None
        owner = self._event_owner.get(ev.id)
        saved_ctx = None
        if owner is not None and owner["sub"] is not self.sub:
            saved_ctx = (self.task, self.title, self.head, self.task_id, self.board_tag)
            self._apply_context(owner)
        try:
            msg, handoff, review_detail = formatter(ev, self)
        finally:
            if saved_ctx is not None:
                self.task, self.title, self.head, self.task_id, self.board_tag = saved_ctx
        if handoff is not None:
            self.wake_handoff = handoff
        if review_detail is not None:
            self.wake_review_detail = review_detail
        return msg

    def _wake_status(self, d: dict) -> str:
        """Joined ``gateway.kanban.wake.<kind>`` phrases for one card's events."""
        kinds = {ev.kind for ev in d.get("events") or () if ev.kind in _WAKE_KINDS}
        parts = [t(f"gateway.kanban.wake.{k}") for k in _WAKE_KINDS if k in kinds]
        return t("gateway.kanban.wake.status_joiner").join(parts) or t("gateway.kanban.wake.status_default")

    def build_wake_text(self) -> None:
        """Set ``wake_kinds`` / ``session_key`` / ``synth`` for the wake paths."""
        task, sub = self.task, self.sub
        # A batch's wake must consider every card's events, not just the
        # primary's — otherwise a member-only completion never wakes anyone.
        _wake_src = self._batch_events() if self.group else self.d["events"]
        self.wake_kinds = {ev.kind for ev in _wake_src if ev.kind in _WAKE_KINDS} if self.wake_agent else set()
        self.wake_diagnostic = all(diagnostic_event(ev) for ev in _wake_src if ev.kind in self.wake_kinds)
        if not self.wake_kinds:
            return
        if self.is_push_adapter:
            self.session_key = getattr(task, "session_id", None) or ""
        else:
            # Non-push wakes target sub["chat_id"] (the raw session id the
            # subscriber registered). task.session_id may be a WORKER session
            # for child tasks; use it only for legacy rows.
            self.session_key = sub["chat_id"] or getattr(task, "session_id", None) or ""
        if self.group:
            # One wake for the whole batch: every card listed, not just the primary's.
            _lines = []
            for _d in self.batch:
                _task = _d.get("task")
                _lines.append(t(
                    "gateway.kanban.wake.batch_line", status=self._wake_status(_d),
                    task_id=_d["sub"]["task_id"],
                    title=(_task.title if _task else _d["sub"]["task_id"])[:120],
                ))
            synth = t("gateway.kanban.wake.batch_header", count=len(self.batch)) + "\n" + "\n".join(_lines)
        else:
            # i18n keys: gateway.kanban.wake.<kind> for each _WAKE_KINDS entry.
            synth = t(
                "gateway.kanban.wake.message",
                task_id=sub["task_id"], status=self._wake_status(self.d), title=self.title,
                assignee=task.assignee if task else "", board=self.board_slug,
            )
        # Label as an automatic notification and carry the handoff so the
        # creator inspects the board instead of re-decomposing.
        if self.wake_handoff:
            synth += "\n" + t("gateway.kanban.wake.handoff", summary=self.wake_handoff)
        if self.wake_review_detail:
            synth += "\n" + t("gateway.kanban.wake.review_detail", reason=self.wake_review_detail)
        self.synth = synth + "\n\n" + t("gateway.kanban.wake.guidance")

    def _log_woke(self) -> None:
        logger.info("kanban notifier: woke agent for %s on %s/%s profile=%s events=%s",
                    self.task_id, self.platform_str, self.sub["chat_id"], self.sub_profile or "default", self.wake_kinds)

    def _served_wake_profile(self) -> Optional[str]:
        """The subscription's profile when THIS gateway is a multiplexer serving it, else ``None``.

        ``None`` keeps the historical path: a standalone ``hermes -p <name>`` gateway owns its own
        listener and key, so its api_server wakes keep using the HTTP self-post.
        """
        if not self.sub_profile:
            return None
        if not getattr(getattr(self.runner, "config", None), "multiplex_profiles", False):
            return None
        return self.sub_profile

    def _owner_scope(self):
        """Runtime scope of the subscription's profile under multiplex, else a no-op context."""
        runner = self.runner
        served_profile = self._served_wake_profile()
        if not served_profile:
            return contextlib.nullcontext()
        from gateway.run import _async_profile_runtime_scope
        from gateway.session import SessionSource
        source = SessionSource(platform=self.plat, chat_id=self.sub["chat_id"], profile=served_profile)
        return _async_profile_runtime_scope(runner._resolve_profile_home_for_source(source))

    async def wake(self) -> None:
        """Wake the creator session (raises on failure): push adapters get a full SessionSource, non-push a raw self-post."""
        from gateway.wake import deliver_wake
        sub = self.sub
        if not self.is_push_adapter:
            # A served profile's raw-session wake runs in THAT profile's scope, in-process: the
            # shared listener's /p/<profile>/ self-post would need the profile's own
            # API_SERVER_KEY, which a route-only profile legitimately does not have, and an
            # unprefixed self-post would resume the session in the DEFAULT profile's store.
            async with self._owner_scope():
                await deliver_wake(self.adapter, text=self.synth, session_id=self.session_key,
                                   profile=self._served_wake_profile(),
                                   notification_category="diagnostic" if self.wake_diagnostic else "result")
            self._log_woke()
            return
        from gateway.session import SessionSource
        # Rebuild the creator's real session scope from the persisted chat_type:
        # build_session_key() keys DMs differently from group/thread, so a
        # hardcoded "group" mis-routed DM/thread creators into a fresh session.
        # Legacy rows may carry chat_type in delivery_metadata; last resort is
        # "group". A mismatch only degrades to a fresh session.
        # Legacy rows written before the column existed may still carry chat_type in delivery_metadata
        # (#60600 rows) — fall back to that, then to "group" (the historical default that suits the
        # dashboard/group flows). handle_message() get_or_create_session's the target, so a mismatch only
        # ever degrades to a fresh session, never an exception.
        _delivery_meta = sub.get("delivery_metadata") or {}
        _chat_type = str(sub.get("chat_type") or _delivery_meta.get("chat_type") or "").strip()
        _source = SessionSource(
            platform=self.plat, chat_id=sub["chat_id"], chat_type=_chat_type or "group",
            thread_id=sub.get("thread_id") or None, user_id=sub.get("user_id"), user_id_alt=sub.get("user_id_alt"),
            profile=self.sub_profile or None, scope_id=_wake_scope_id(self.adapter, sub),
            parent_chat_id=_delivery_meta.get("parent_chat_id"),
        )
        _source._transport_adapter_ref = weakref.ref(self.adapter)
        from gateway.run import _async_profile_runtime_scope
        if self.sub_profile and getattr(getattr(self.runner, "config", None), "multiplex_profiles", False):
            from hermes_cli.profiles import profile_exists
            if not profile_exists(self.sub_profile):
                raise RuntimeError(f"Kanban wake profile {self.sub_profile!r} no longer exists")
        async with _async_profile_runtime_scope(self.runner._resolve_profile_home_for_source(_source)):
            await deliver_wake(self.adapter, text=self.synth, session_id=self.session_key, source=_source,
                               notification_category="diagnostic" if self.wake_diagnostic else "result",
                               display_text=self.synth.partition("\n")[0])
        self._log_woke()

    # -- one human digest for the batch, full service detail in «Логи» --

    @staticmethod
    def _sub_key_of(d: dict) -> tuple:
        sub = d["sub"]
        return (sub["task_id"], sub["platform"], sub["chat_id"], sub.get("thread_id") or "")

    def _batch_events(self) -> list:
        """Every event in the batch, oldest first, deduped by id."""
        seen, out = set(), []
        for d in self.batch:
            for ev in d.get("events") or ():
                if ev.id not in seen:
                    seen.add(ev.id)
                    out.append(ev)
        out.sort(key=lambda ev: ev.id)
        return out

    def _pending_events(self) -> list:
        """``(delivery, event)`` pairs not yet checkpointed as sent, oldest first."""
        out, seen = [], set()
        for d in self.batch:
            last = d["sub"].get("last_ping_event_id", 0) or 0
            for ev in d.get("events") or ():
                if ev.id > last and ev.id not in seen:
                    seen.add(ev.id)
                    out.append((d, ev))
        out.sort(key=lambda pair: pair[1].id)
        return out

    @staticmethod
    def _send_metadata(sub: dict) -> dict:
        delivery_metadata = sub.get("delivery_metadata")
        metadata: dict[str, Any] = dict(delivery_metadata) if isinstance(delivery_metadata, dict) else {}
        if sub.get("thread_id") and not metadata.get("thread_id"):
            metadata["thread_id"] = sub["thread_id"]
        return metadata

    def _profile_env(self) -> dict:
        """The subscriber profile's ``.env`` — where ``TELEGRAM_HOME_CHANNEL_THREAD_ID`` lives."""
        try:
            from hermes_cli.profiles import resolve_profile_env
            env_path = Path(resolve_profile_env(self.sub_profile or "default")) / ".env"
            mtime = env_path.stat().st_mtime
        except Exception:
            return {}
        cached = _PROFILE_ENV_CACHE.get(str(env_path))
        if cached is not None and cached[0] == mtime:
            return cached[1]
        values: dict = {}
        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                values[key.strip()] = value.strip().strip("\"'")
        except OSError:
            return {}
        _PROFILE_ENV_CACHE[str(env_path)] = (mtime, values)
        return values

    def _detail_target(self) -> Optional[tuple]:
        """``(chat_id, metadata)`` of the profile's «Логи» topic; ``None`` when it isn't configured."""
        env = self._profile_env()
        thread = str(env.get("TELEGRAM_HOME_CHANNEL_THREAD_ID") or "").strip()
        if not thread:
            return None
        raw_chat = str(env.get("TELEGRAM_HOME_CHANNEL") or "").strip()
        chat_id = raw_chat if raw_chat.lstrip("-").isdigit() else self.sub["chat_id"]
        if str(chat_id) == str(self.sub["chat_id"]) and thread == str(self.sub.get("thread_id") or ""):
            return None  # the live chat IS the log topic; one message is enough
        metadata = self._send_metadata(self.sub)
        metadata["thread_id"] = thread
        return chat_id, metadata

    def _digest_line(self, d: dict, ev: Any) -> Optional[str]:
        """One live-chat line: status + title + the essence of the result. No ids, no paths."""
        if ev.kind == "status":
            return t("gateway.kanban.digest.status", status=_payload(ev, "status") or "")
        status = t(f"gateway.kanban.digest.{ev.kind}")
        task = d.get("task")
        title = (task.title if task else d["sub"]["task_id"])[:120]
        essence = _human_essence(_payload(ev, "summary") or (task.result if task else None))
        if not essence:
            # For a block / crash / triage the REASON is the human outcome.
            essence = _safe_review_reason(_payload(ev, "reason"), 160)
        if essence:
            return t("gateway.kanban.digest.line_essence", status=status, title=title, essence=essence)
        return t("gateway.kanban.digest.line", status=status, title=title)

    def _build_digest(self, pending: list) -> str:
        """The single human message for the whole batch."""
        lines, seen = [], set()
        for d, ev in pending:
            if _EVENT_FORMATTERS.get(ev.kind) is None:
                continue
            key = (d["sub"]["task_id"], ev.id)
            if key in seen:
                continue
            seen.add(key)
            line = self._digest_line(d, ev)
            if line:
                lines.append(line)
        if not lines:
            return ""
        return t("gateway.kanban.digest.header", count=len(lines)) + "\n" + "\n".join(lines)

    def _build_detail(self, pending: list) -> str:
        """The full service-shaped record (head, task id, handoff) — for «Логи» only."""
        blocks = []
        for d, ev in pending:
            msg = self.format_event(ev)
            if msg is None:
                continue
            summary = _payload(ev, "summary") or (d.get("task").result if d.get("task") else None)
            if summary and str(summary).strip() and str(summary).strip() not in msg:
                msg += "\n" + str(summary).strip()
            blocks.append(msg)
        if not blocks:
            return ""
        return t("gateway.kanban.detail.header", count=len(blocks)) + "\n\n" + "\n\n".join(blocks)

    async def _send_text(self, msg: str, *, diagnostic: bool, chat_id: Optional[str] = None,
                         metadata: Optional[dict] = None) -> bool:
        """Send one message; ``False`` when notification policy suppressed it. Raises on a failed send."""
        from gateway.warning_notifications import present_notification
        sub = self.sub
        meta = dict(metadata) if metadata is not None else self._send_metadata(sub)
        target = sub["chat_id"] if chat_id is None else chat_id
        _send_res = None
        async def send_text():
            nonlocal _send_res
            _send_res = await self.adapter.send(target, msg, metadata=meta)
        if not await present_notification(send_text, platform=self.platform_str, diagnostic=diagnostic):
            return False
        # SendResult(success=False) without an exception is a FAILED delivery
        # (else the message is lost); None / non-SendResult keeps the
        # "no exception == delivered" contract.
        if getattr(_send_res, "success", True) is False:
            raise RuntimeError(f"adapter send() reported failure: {getattr(_send_res, 'error', None) or 'unknown error'}")
        return True

    async def _send_pings(self) -> bool:
        """ONE human digest for the batch + its full detail in «Логи»; False when a send failed."""
        if self.skip_ping:
            return True
        pending = self._pending_events()
        if not pending:
            return True
        # Non-push adapters (api_server) always report SendResult(success=False)
        # from send(); treating that as failure would drop the sub forever and
        # make the wake path unreachable. Skip the doomed send; the self-post
        # IS the delivery and resolves the failure counter.
        if not self.is_push_adapter and self.wake_agent:
            logger.debug(
                "kanban notifier: adapter %s has no push channel; skipping text ping for %s, relying "
                "on wake self-post instead", self.platform_str, self.task_id,
            )
            return True
        if not self.send_passive:
            # Wake-only: the wake path is the sole delivery and resolves the counter.
            return True
        try:
            digest = self._build_digest(pending)
            if digest and not await self._send_text(
                    digest, diagnostic=all(diagnostic_event(ev) for _, ev in pending)):
                return True  # suppressed by notification policy; the next tick retries
            detail = self._build_detail(pending)
            if detail:
                target = self._detail_target()
                if target:
                    # Best-effort: a dead log topic must not fail a live delivery.
                    try:
                        await self._send_text(detail, diagnostic=True, chat_id=target[0], metadata=target[1])
                    except Exception as detail_exc:
                        logger.debug("kanban notifier: detail message to the log topic failed for %s: %s",
                                     self.task_id, detail_exc)
            for d in self.batch:
                ids = [ev.id for dd, ev in pending if dd is d]
                if ids:
                    await _to_thread_process_service(partial(
                        self.runner._kanban_sub_op, d.get("board") or self.board_slug,
                        "record_notify_ping", d["sub"], event_id=max(ids),
                    ))
                self.sub_fail_counts.pop(self._sub_key_of(d), None)
        except Exception as exc:
            await self.delivery_failed(
                "kanban notifier: send failed for %s on %s (attempt %d/%d): %s", (self.task_id, self.platform_str),
                "kanban notifier: dropping subscription %s on %s after %d consecutive send failures", exc, False,
            )
            return False
        # Upload artifact paths from the handoff payload / legacy result as native
        # files. Both handoff kinds stage files for exactly this: a review-bound
        # card's files exist precisely so the human sees them at handoff time.
        # The primary delivers them for the whole batch so a member's skip_ping
        # cannot lose a handoff's files.
        for d, ev in pending:
            if ev.kind not in ("completed", "review_requested"):
                continue
            try:
                await self.runner._deliver_kanban_artifacts(
                    adapter=self.adapter, chat_id=d["sub"]["chat_id"], metadata=self._send_metadata(d["sub"]),
                    event_payload=getattr(ev, "payload", None), task=d.get("task"),
                )
            except Exception as art_exc:
                logger.debug("kanban notifier: artifact delivery for %s failed: %s", d["sub"]["task_id"], art_exc)
        return True

    async def deliver(self) -> None:
        try:
            self.plat = self.platform_cls(self.platform_str)
        except ValueError:
            await self.advance()
            return
        # Recheck the exact route after claiming: config/adapters can change between ticks. The
        # recheck reads the served profile's session store for a stateless destination, so it runs
        # off the event loop (the claim path already collects in a worker thread).
        adapter = await asyncio.to_thread(
            _adapter_for_subscription, self.runner, self.plat, self.sub, self.sub_profile or None)
        if adapter is None:
            logger.debug("kanban notifier: adapter %s disconnected before delivery for %s; rewinding claim",
                         self.platform_str, self.task_id)
            await self.rewind()
            return
        self.adapter = adapter
        from gateway.wake import adapter_supports_push
        self.is_push_adapter = adapter_supports_push(adapter)

        # Pings, artifact uploads (media policy) and the wake text (display.language) all read the
        # SUBSCRIBER profile's config; the notifier thread itself runs in the launch profile's scope.
        from gateway.profile_routing import ProfileRouteRejected
        try:
            owner_scope = self._owner_scope()
        except ProfileRouteRejected as exc:
            # Never ping/wake under the launch profile. A parked profile may be served again; a
            # deleted one counts as a failure so its subscription is eventually dropped.
            from hermes_cli.profiles import profile_exists
            if profile_exists(self.sub_profile):
                await self.rewind()
            else:
                await self.delivery_failed(
                    "kanban notifier: profile of %s on %s is not served (attempt %d/%d): %s",
                    (self.task_id, self.platform_str),
                    "kanban notifier: dropping subscription %s on %s after %d refusals", exc, False)
            return
        async with owner_scope:
            if not await self._send_pings():
                return
            # All text pings delivered (or skipped for non-push / wake-only).
            original_events = self.d["events"]
            # A batch wakes once: every card's events ride the primary's single wake.
            batch_events = self._batch_events() if self.group else original_events
            from gateway.warning_notifications import warning_notifications_enabled
            # A batch must stay one wake, so it never splits into two.
            split = not self.group and not warning_notifications_enabled(self.platform_str)
            wake_groups = ([batch_events] if not split else [
                [ev for ev in batch_events if diagnostic_event(ev)],
                [ev for ev in batch_events if not diagnostic_event(ev)],
            ])
            wake_payloads = []
            for events in wake_groups:
                if not events:
                    continue
                self.d = {**self.d, "events": events}
                self.wake_handoff = self.wake_review_detail = ""
                for ev in events:
                    self.format_event(ev)
                self.build_wake_text()
                if self.wake_kinds:
                    wake_payloads.append((self.synth, self.wake_diagnostic, self.wake_kinds))
            self.d = {**self.d, "events": original_events}
        is_push = self.is_push_adapter
        from gateway.wake import WakeNotAccepted

        # A requested wake is required even when its passive ping already landed.
        if wake_payloads and not self.skip_wake:
            try:
                for self.synth, self.wake_diagnostic, self.wake_kinds in wake_payloads:
                    await self.wake()
                self.clear_failures()
            except WakeNotAccepted:
                # Startup / full queue is not a dead destination. Keep the durable
                # subscription alive regardless of how long admission takes.
                await self.rewind()
                return
            except Exception as _wk_err:
                await self._wake_failed(
                    "kanban notifier: wake-only delivery failed for %s (attempt %d/%d): %s" if is_push
                    else "kanban notifier: wake self-post failed for %s (attempt %d/%d): %s",
                    _wk_err,
                )
                return

        # Delivery complete: advance the cursor (the dedup mechanism).
        await self.advance()
        if not is_push:
            self.clear_failures()
        # Unsubscribe only on archive; ``done`` is reversible.
        if self.task and self.task.status == "archived":
            await self.unsub()
