"""Gateway slash commands that rotate, switch, fork or rewrite the session transcript:
/new, /resume, /branch, /title, /save, /undo, /retry, /topic, /compress.
Split out of ``gateway/slash_commands.py``; bound onto ``GatewayRunner`` through
``GatewaySlashCommandsMixin``.  Origin internals are imported lazily inside the bodies to avoid
the import cycle."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import os
import shlex
from typing import TYPE_CHECKING, Any, Literal, Optional, Union

from agent.i18n import t
from approval import preapproved
from agent.compaction.modes.prepared import hand_over
from agent.redact_phone_policy import redact_for_chat_egress
from agent.session_activity import compaction_persists_session_activity
from session_rules.api_content import extract_api_content_sidecar
from gateway.config import Platform
from gateway.platforms.base import EphemeralReply
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run_topics import TopicLinkedElsewhere
from gateway.session import SessionSource, build_session_key, is_shared_multi_user_session
from gateway.session_transcript import TranscriptReadError
from gateway.telegram_identity import known_chat_ids
from gateway.session_usage import publish_compacted_context
from gateway.slash_commands_branch_thread import (
    BRANCH_THREAD_PLATFORMS, branch_dest_source, branch_thread_parent, format_thread_ref, parse_branch_args,
)
from gateway.slash_commands_status import history_unreadable

logger = logging.getLogger("gateway.run")  # log-record parity with gateway/run.py

# Bound on the off-loop agent cleanup during /new; past it the reset proceeds and the teardown
# finishes (or leaks) in its worker thread rather than blocking the event loop.
_RESET_CLEANUP_TIMEOUT_S = 30.0
# chat_type values whose session key is per-user (DM-like). A blank chat_type is NOT here: it could
# be either scope, so ownership proofs require both the DM and the non-DM reading to hold.
_DM_CHAT_TYPES = {"dm", "direct", "private"}

_BRANCH_COPIED_FIELDS = ("content", "tool_calls", "tool_call_id", "finish_reason", "reasoning",
                         "reasoning_content", "reasoning_details", "codex_reasoning_items",
                         "codex_message_items", "timestamp", "data_use")


def _sattr(obj, name: str) -> str:
    """``str(getattr(obj, name) or "")`` — normalized identity field for origin comparisons."""
    return str(getattr(obj, name, "") or "")


def _telegram_private_chat_owner(platform, chat_type, chat_id, user_id) -> tuple:
    """``(chat_id, user_id)`` of a Telegram private chat with both ids known, else ``()``."""
    platform = getattr(platform, "value", platform)
    if str(platform or "") != Platform.TELEGRAM.value or str(chat_type or "").lower() != "dm":
        return ()
    chat_id, user_id = str(chat_id or ""), str(user_id or "")
    return (chat_id, user_id) if chat_id and user_id else ()


def _private_topic_lanes_of_one_chat(current, origin) -> bool:
    """Whether two sources are topic lanes of ONE Telegram private chat (maintainer ruling on
    #57821): the same person's own DM, so /resume may cross its topics. Groups, forums, other
    platforms' threads and chats with an unknown owner keep strict thread scoping."""
    mine = _telegram_private_chat_owner(current.platform, _sattr(current, "chat_type"),
                                        _sattr(current, "chat_id"), _sattr(current, "user_id"))
    theirs = _telegram_private_chat_owner(origin.platform, _sattr(origin, "chat_type"),
                                          _sattr(origin, "chat_id"), _sattr(origin, "user_id"))
    return bool(mine) and mine == theirs


def _same_dm_origin(current, origin) -> bool:
    """DM-key match: an equal non-empty chat_id IS the DM key. build_session_key falls back to the
    participant (``user_id_alt or user_id`` — Signal/Feishu key on alt) only without a chat_id;
    mirror that and fail closed on a missing/different participant."""
    if _sattr(current, "chat_id"):
        return True
    cur_pid = str(current.user_id_alt or current.user_id or "")
    org_pid = str(origin.user_id_alt or origin.user_id or "")
    return bool(cur_pid) and cur_pid == org_pid


def _manual_compression_reply_lines(summary: dict, compression_state, focus_topic) -> list[str]:
    """Manual /compress confirmation lines, surfacing summariser/aux-model failures.
    *compression_state* is the attempt's ``CompactionOutcome`` (``engine_outcome``; an engine is read
    through the same builder). ``aborted`` = no usable summary, messages unchanged.  Provider exception
    text is force-redacted at this UI boundary even when global redaction is off; an aux model recovered
    via main is an info note so the user can fix their config."""
    from agent.compaction.facts import CompactionOutcome
    from agent.compaction.ui.display import engine_outcome
    from agent.redact import redact_sensitive_text
    facts = (compression_state if isinstance(compression_state, CompactionOutcome)
             else engine_outcome(compression_state))
    lines = [f"🗜️ {summary['headline']}"]
    if focus_topic:
        lines.append(t("gateway.compress.focus_line", topic=focus_topic))
    lines.append(summary["token_line"])
    if summary["note"]:
        lines.append(summary["note"])
    summary_err = redact_sensitive_text(facts.failure_text, force=True) if facts.failure_text else None
    if facts.aborted:
        lines.append(t("gateway.compress.aborted", error=(summary_err or t("gateway.shared.unknown_error"))))
    elif facts.aux_fallback_model:
        aux_err = redact_for_chat_egress(facts.aux_fallback_error or t("gateway.shared.unknown_error"))
        lines.append(t("gateway.compress.aux_failed", model=facts.aux_fallback_model, error=aux_err))
    return lines


def _compress_preview_reply(history, partial: bool, keep_last, focus_topic, agg_note: str) -> str:
    """``/compress --preview``: report what WOULD be compressed — no agent, no writes."""
    from agent.model_metadata import estimate_request_tokens_rough
    from hermes_cli.partial_compress import summarize_compress_preview

    pv_msgs = [{"role": m.get("role"), "content": m.get("content")} for m in history
               if m.get("role") in {"user", "assistant"} and m.get("content")]
    report = summarize_compress_preview(pv_msgs, partial, keep_last, focus_topic,
                                        estimate_request_tokens_rough(pv_msgs))
    lines = [f"🗜️ {line}" for line in report["lines"]]
    if agg_note:
        lines.append(agg_note)
    return "\n".join(lines)


def _reset_process_scoped_tool_state() -> None:
    """Drop env-passthrough and credential-file state at a conversation boundary (best-effort)."""
    with contextlib.suppress(Exception):
        from terminal_backends.env_passthrough import clear_env_passthrough
        clear_env_passthrough()
    with contextlib.suppress(Exception):
        from terminal_backends.credential_files import clear_credential_files
        clear_credential_files()


def _branch_message(msg: dict):
    """/branch child row; keeps the api_content sidecar so the branch's first turn replays the
    parent's exact wire bytes (warm provider prompt cache) instead of a cold prefill."""
    from persistence.conversation.messages import NewMessage
    row: dict[str, Any] = {k: msg.get(k) for k in _BRANCH_COPIED_FIELDS}
    row["tool_calls"] = tuple(row["tool_calls"] or ())
    row["data_use"] = tuple(row["data_use"] or ())
    return NewMessage(role=msg.get("role", "user"), tool_name=msg.get("tool_name") or msg.get("name"),
                      api_content=extract_api_content_sidecar(msg), **row)


def _parse_resume_args(raw: str) -> tuple[bool, bool, bool, str, str | None]:
    """``(allow_all, include_unnamed, cross_room, target, search_query)`` for ``/resume`` args.

    ``--all``/``--cross-room`` count anywhere; ``all``/``full``/``list``/``search <q>`` lead (the
    listing words shared with the CLI); the rest is the target, with literal ``<...>``/``[...]``/
    quotes typed from the usage hint stripped (mirrors the CLI). Raises ``ValueError`` on bad quoting.
    """
    from hermes_cli.session_listing import parse_session_listing_parts
    parts = shlex.split(raw)
    include_all, include_unnamed, name, search_query = parse_session_listing_parts(
        [p for p in parts if p not in {"--all", "--cross-room"}])
    if len(name) >= 2 and (name[0], name[-1]) in {("<", ">"), ("[", "]"), ('"', '"'), ("'", "'")}:
        name = name[1:-1].strip()
    return include_all or "--all" in parts, include_unnamed, "--cross-room" in parts, name, search_query


def _authority_store(authority):
    """*authority*'s storage interface handle; ``StoreUnavailable`` when it has none."""
    from gateway.session_persistence import authority_persistence
    from persistence.core.errors import StoreUnavailable
    store = authority_persistence(authority)
    if store is None:
        raise StoreUnavailable(f"no storage handle for the {authority.profile_id} session authority")
    return store


async def discard_lost_turns(authority, session_id) -> str:
    """Messaging ``/discard`` (#134889 GW-10): acknowledge every ``unknown`` (lost-in-restart) turn
    of this chat's FIFO through the owner's fenced ``resolve_unknown``, the path Desktop's Discard,
    the TUI queue and ``hermes sessions discard`` use. Never replays the input; the saved
    followers run once it commits."""
    from gateway.session_contract import SessionRef
    from persistence.core.errors import AuthorityRefusal
    rows = await asyncio.to_thread(_authority_store(authority).admissions.list, session_id=session_id)
    lost = [row for row in rows if row.status == 'unknown']
    if not lost:
        return t("gateway.discard.nothing")
    ref = SessionRef(authority.profile_id, session_id)
    done = 0
    for row in lost:
        try:
            await authority.resolve_unknown_as_owner(ref, row.admission_id, row.generation)
        except AuthorityRefusal as exc:
            logger.warning("/discard of %s refused: %s", row.admission_id, exc.reason)
            continue
        done += 1
    return t("gateway.discard.done", count=done) if done else t("gateway.discard.nothing")


async def paused_followers(runner, session_id) -> int:
    """How many chat messages are saved behind a turn lost in a restart on *session_id*, else 0.
    ``/new`` leaves them saved there (the pause notice promised so), so its reply names them and the
    way back: ``/resume`` that id, then ``/discard`` (#145177). Telegram and the other chats have no
    resume button, so unsaid they look lost. Counted after the route rotated: nothing can join the
    old queue from then on, so the count includes a message admitted while the reset ran."""
    from gateway.session_authorities import active_authority
    from gateway.session_persistence import authority_persistence
    authority = active_authority(runner)
    if authority is None or not session_id:
        return 0
    rows = await asyncio.to_thread(authority_persistence(authority).admissions.list,
                                   session_id=authority.logical_owner(session_id))
    if not any(row.status == 'unknown' for row in rows):
        return 0
    return sum(row.status == 'queued' and row.principal_id.startswith('messaging:') for row in rows)


def discard_command_for(source) -> str:
    """The lost-turn discard command this chat can send: Slack registers no native ``/discard``."""
    return '/hermes discard' if getattr(getattr(source, 'platform', None), 'value', None) == 'slack' else '/discard'


@dataclasses.dataclass(frozen=True)
class ManualCompressionOutcome:
    """Result of a gateway manual ``/compress`` run: user-facing reply text and outcome status."""
    text: str
    status: Literal["compressed", "noop", "no_provider", "failed"]
    message_count: Optional[int] = None


def _failed_recovery() -> ManualCompressionOutcome:
    from gateway.session_compression_pause import pause_notice
    return ManualCompressionOutcome("Compaction committed, but routing recovery failed. " + pause_notice(), "failed")


async def _recover_after_compress(runner, source, entry, outcome, *, evict=True):
    from gateway.session_compression_pause import clear_after_compress, is_paused, settle_pause
    if not is_paused(entry):
        return outcome
    try:
        await settle_pause(clear_after_compress(runner, source, entry, evict=evict))
    except Exception:
        logger.warning("Compaction committed but route recovery failed", exc_info=True)
        return _failed_recovery()
    return outcome


async def _compress_codex_app_server_outcome(
    runner, session_key: str, session_id: str, trigger: Optional[str] = None
) -> ManualCompressionOutcome:
    """Codex /compress: compact the LIVE cached agent's app-server thread (``force=True`` bypasses
    the ``codex_app_server_auto`` gate), keeping it cached; a temporary agent cannot shrink the
    server-side thread (#73503). ``trigger`` keeps background compaction off durable recency."""
    from gateway.run import _AGENT_PENDING_SENTINEL

    agent = runner._cached_agent_for(session_key, lockless_fallback=True)
    if agent is None or agent is _AGENT_PENDING_SENTINEL or getattr(agent, "_codex_session", None) is None:
        return ManualCompressionOutcome(t("gateway.compress.codex_nothing"), "noop")
    from agent.compaction.host_views import agent_engine
    from agent.compaction.ui.display import engine_outcome
    compressor = agent_engine(agent)
    count_before = engine_outcome(compressor).compression_count or 0
    try:
        await runner._run_in_executor_with_context(
            lambda: agent._compress_context([], "", force=True, task_id=session_id or "default", trigger=trigger))
    except Exception as exc:
        logger.warning("Codex app-server /compress failed: %s", exc, exc_info=True)
        return ManualCompressionOutcome(t("gateway.compress.failed", error=redact_for_chat_egress(str(exc))), "failed")
    if (engine_outcome(compressor).compression_count or 0) > count_before:
        return ManualCompressionOutcome(t("gateway.compress.codex_compacted"), "compressed")
    return ManualCompressionOutcome(t("gateway.compress.codex_incomplete"), "noop")


def _is_per_user_matrix_key(key: str, lane: SessionSource) -> bool:
    """Whether *key* is the lane of *lane*'s user alone: ``...:<room>[:<thread>]:<user>``. The key
    is what the session was last used under; the sharing settings may have changed since. ``system:*``
    opened a /handoff or cron thread and is no member."""
    room, thread, user = (_sattr(lane, name) for name in ("chat_id", "thread_id", "user_id"))
    return bool(room and user) and not user.startswith("system:") and key.endswith(
        ":" + ":".join(filter(None, (room, thread, user))))


class GatewaySessionCommandsMixin:
    """Session-transcript slash commands (/new, /resume, /branch, /title, /save, /undo, /retry, /topic, /compress)."""

    if TYPE_CHECKING:  # supplied by GatewayRunner and its sibling mixins
        session_store: Any
        async_session_store: Any
        persistence: Any
        def _invalidate_session_run_generation(self, session_key: str, *, reason: str = "") -> int: ...
        def _release_running_agent_state(self, session_key: str, *, run_generation: Optional[int] = None) -> bool: ...
        def _evict_cached_agent(self, session_key: str, *, commit_memory: bool = False,
                                release_after_turn: bool = False) -> None: ...
        def _clear_conversation_scope(self, session_key: str, *, reason: str) -> None: ...
        def _reset_notice_session_info(self, source: SessionSource) -> str: ...
        def _telegram_topic_new_header(self, source: SessionSource) -> Optional[str]: ...
        async def _rename_telegram_topic_after_switch(self, source: SessionSource, session_entry, title: str) -> None: ...

    # ------------------------------------------------------------------ /new, /reset

    async def _cleanup_old_agent_for_reset(self, session_key: str) -> None:
        """Close the old agent's tool resources (sandboxes, browsers, subprocesses) before eviction.
        Blocking work on the event loop (confirm-button click) → offloaded with a bounded timeout.
        wait_for cancels the await, not the worker thread: a wedged teardown keeps running (or
        leaks); the reset proceeds either way."""
        _old_agent = self._cached_agent_for(session_key)
        if _old_agent is None:
            return
        try:
            # The teardown fires the memory-provider lifecycle hooks (``flush_pending`` ->
            # ``on_session_end`` -> ``shutdown``), which read the caller profile from the
            # context at call time. The reset path runs on the main loop with no scope
            # installed, so under multiplexing ``on_session_end`` failed closed and the old
            # session's transcript was never extracted (#151672). ``_run_release_in_profile_scope``
            # enters the OWNING profile's scope from ``session_key``, exactly like the
            # shutdown path (run_shutdown) and cache eviction.
            await asyncio.wait_for(
                self._run_housekeeping_in_executor(
                    self._run_release_in_profile_scope, self._cleanup_agent_resources, (_old_agent,), session_key),
                timeout=_RESET_CLEANUP_TIMEOUT_S)
        except TimeoutError:
            logger.warning(
                "Agent resource cleanup for session %s exceeded %ss during /new reset; proceeding with "
                "reset (the worker thread is left to finish on its own). (#35994)",
                session_key, _RESET_CLEANUP_TIMEOUT_S)
        except Exception as cleanup_exc:
            logger.warning(
                "Agent resource cleanup for session %s failed during /new reset: %s (#35994)",
                session_key, cleanup_exc)

    async def _fire_session_reset_hooks(self, source: SessionSource, session_key: str, old_sid,
                                        new_sid) -> None:
        """Session-boundary hooks: plugin finalize (off-loop + bounded — trace exports can block
        arbitrarily), then session:end and session:reset."""
        platform_value = source.platform.value if source.platform else ""
        with contextlib.suppress(Exception):
            # session_key: the reset runs unscoped (confirm button, main loop), so finalize enters the
            # OWNING profile's scope, like the old agent's cleanup above (#151672).
            messages = await self._finalize_session_off_loop(
                session_id=old_sid, platform=platform_value, reason="new_session",
                old_session_id=old_sid, new_session_id=new_sid, session_key=session_key)
            await self._deliver_session_end_messages(messages, source=source, session_key=session_key)
        hook_payload = {"platform": platform_value, "user_id": source.user_id, "session_key": session_key}
        # Gateway event-hook registries resolve from the ambient profile home. /new can arrive on an
        # unscoped callback, so bind the owner of the session that ended: the key names it, like the
        # old agent's cleanup; a key with no named owner falls back to the source's routed profile.
        from gateway.run import _async_profile_runtime_scope
        store = getattr(self, "session_store", None)
        owner = store._profile_home_for_key(session_key) if store is not None else None
        async with _async_profile_runtime_scope(owner) if owner else self._async_profile_scope_for_source(source):
            await self.hooks.emit("session:end", dict(hook_payload))
            await self.hooks.emit("session:reset", dict(hook_payload))

    async def _fire_plugin_session_reset(self, source: SessionSource, session_key: str, old_sid, new_sid) -> None:
        """Plugin ``on_session_reset`` for the session /new opened: off-loop, bounded, and under the
        profile owning ``session_key`` (#151672), as the viewer-close /new path does."""
        await self._reset_session_off_loop(
            session_key=session_key, session_id=new_sid, reason="new_session",
            platform=source.platform.value if source.platform else "",
            old_session_id=old_sid, new_session_id=new_sid)

    async def _handle_discard_command(self, event: MessageEvent) -> str:
        """``/discard``: drop this chat's turn lost in a gateway restart so its queue runs again."""
        from gateway.session_authorities import active_authority
        if not await self._authorize_source_prepared(event.source):  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            return t("gateway.discard.nothing")
        authority = active_authority(self)
        session_key = self._session_key_for_source(event.source)
        sid = authority.logical_owner(self.session_store.peek_session_id(session_key)) if authority else None
        if not sid:
            return t("gateway.discard.nothing")
        if sid not in authority.sessions:
            # A conversation /resume brought back after a restart is the chat's route but not yet
            # live: publish the peeked conversation on its route (review #141357). Never through
            # get-or-create: a suspended route would rotate to a new session and strand the lost turn.
            authority._publish_route(event.source, sid, session_key)
        return await discard_lost_turns(authority, sid)

    async def _teardown_for_reset(self, session_key, old_entry=None):
        """Clean up the departing conversation. A paused reset calls this only after commit."""
        self._invalidate_session_run_generation(session_key, reason="session_reset")
        # Evict the running-agent slot now that the generation is bumped: the in-flight run's own
        # guarded release (old generation) returns False and would leave a zombie slot that silently
        # drops all later messages. Idempotent, so the run's finally calling it again is harmless.
        self._release_running_agent_state(session_key)
        if old_entry is None:
            old_entry = self.session_store._entries.get(session_key)
        # The user ended this chat: its prepared summary must not be saved for it as the agent closes.
        from agent.compaction.modes.prepared import forget_for_agent, forget_saved
        from gateway.run import _cached_agent_for_hygiene
        forget_for_agent(_cached_agent_for_hygiene(self, session_key))
        stores = getattr(self, "session_store", None)
        if old_entry is not None and stores is not None:  # an idle eviction may already have saved it: delete it
            _sid = old_entry.session_id                    # in the owning profile's store
            await asyncio.to_thread(lambda: forget_saved(stores._persistence_for_session_id(_sid), _sid))
        await self._cleanup_old_agent_for_reset(session_key)
        self._evict_cached_agent(session_key)
        # Conversation boundary: ALL conversation-scoped per-session state + security state in one
        # funnel call (see _CONVERSATION_SCOPED_STATE in gateway/run.py).
        self._clear_conversation_scope(session_key, reason="session_reset")
        # In-flight async delegations end WITH the conversation: once the id rotates their
        # completions have no live owner. Expire by durable id, routing key as legacy fallback.
        with contextlib.suppress(Exception):
            from agent.subagents.background import interrupt_for_session
            interrupt_for_session(session_key=session_key, reason="session_reset",
                                  parent_session_id=str(getattr(old_entry, "session_id", "") or ""))
        _reset_process_scoped_tool_state()
        return old_entry

    async def _handle_fallback_command(self, event: MessageEvent) -> str:
        from gateway.session_fallback import command
        return await command(self, event)

    async def _handle_reset_command(self, event: MessageEvent) -> str | EphemeralReply:
        """Handle /new or /reset command."""
        from gateway.session_compression_pause import is_paused, settle_pause
        from gateway.slash_commands_session_recovery import reset_paused
        source = event.source
        session_key = self._session_key_for_source(source)
        entry = await self.async_session_store.lookup_by_session_key(session_key)
        if is_paused(entry):
            return await settle_pause(reset_paused(self, event, entry))
        from gateway.session_fallback import protected_reset, selected
        if selected(entry):
            return await settle_pause(protected_reset(self, event, entry))

        event.accept_interrupt()  # past admission and slash access: the adapter may cancel the turn
        await self._hm_stop_owner_turn(session_key, arrival=getattr(event, '_relay_arrival', None))
        old_entry = await self._teardown_for_reset(session_key)
        _old_sid = old_entry.session_id if old_entry else None
        from gateway.session_automation import move_route_wakes, route_owner_lock
        # Telegram DM topic lane: the binding follows the route at once, inside the publication, so a message
        # arriving meanwhile does not switch the topic back. The guarded bind is serialized with a handoff's:
        # one that checked its route before this switch cannot write after it (#156538).
        with self._telegram_topic_publication(source):  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            async with route_owner_lock(self, _old_sid):
                new_entry = await self.async_session_store.reset_session(session_key)
                await move_route_wakes(self, session_key, _old_sid)  # main #114456: a parked wake survives /new
                paused_count = await paused_followers(self, _old_sid)
            had_session = new_entry is not None
            if new_entry is None:  # no existing session: create one
                new_entry = await self.async_session_store.get_or_create_session(source, force_new=True)
            await self._bind_topic_after_reset(source, new_entry)
        return await self._reset_reply(event, session_key, _old_sid, new_entry, had_session, paused_count)

    async def _reset_reply(self, event, session_key, _old_sid, new_entry, had_session, paused_count):
        source = event.source
        await self._fire_session_reset_hooks(source, session_key, _old_sid,
                                             new_entry.session_id if had_session else None)
        # Scoped to the profile serving this source so a multiplexed /new banner reports the
        # profile's model, not the base config's.
        try:
            session_info = await asyncio.to_thread(self._reset_notice_session_info, source)
        except Exception:
            logger.debug("Reset notice could not load session details", exc_info=True)
            session_info = ""
        default_header = t("gateway.reset.header_default" if had_session else "gateway.reset.header_new")
        header = await asyncio.to_thread(self._telegram_topic_new_header, source) or default_header
        _title_arg = event.get_command_args().strip()
        if _title_arg and self.persistence is not None and new_entry:
            header = await self._reset_titled_header(header, new_entry.session_id, _title_arg)
        _new_sid = new_entry.session_id if new_entry else None
        # Plugin on_session_reset hook (new session guaranteed to exist); best-effort.
        await self._fire_plugin_session_reset(source, session_key, _old_sid, _new_sid)
        try:
            from hermes_cli.tips import get_random_tip
            _tip_line = t("gateway.reset.tip", tip=get_random_tip())
        except Exception:
            logger.debug("Reset notice could not load a tip", exc_info=True)
            _tip_line = ""
        body = f"{header}\n\n{session_info}" if session_info else header
        if paused_count:
            from gateway.session_authorities import active_authority
            body += t("gateway.reset.paused_left", count=paused_count, discard=discard_command_for(source),
                      session_id=active_authority(self).logical_owner(_old_sid))
        return EphemeralReply(f"{body}{_tip_line}")

    async def _bind_topic_after_reset(self, source: SessionSource, new_entry) -> None:
        """/new's topic-binding write; best-effort, and nothing when a newer switch already took the topic."""
        try:
            await asyncio.to_thread(
                self._bind_telegram_topic_if_route_holds,  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                source, new_entry, reason="/new")
        except Exception:
            logger.warning("Failed to rebind Telegram topic after /new", exc_info=True)

    async def _reset_titled_header(self, header: str, session_id: str, title_arg: str) -> str:
        """``/new <title>``: titled header on success, else the header plus a rejection note."""
        from persistence.conversation.sessions import sanitize_title
        note = ""
        try:
            sanitized = sanitize_title(title_arg)
        except ValueError as e:
            sanitized = None
            note = t("gateway.reset.title_rejected", error=str(e))
        if sanitized:
            try:
                await self.persistence.aio.sessions.set_title(session_id, sanitized)
                header = t("gateway.reset.header_titled", title=sanitized)
            except ValueError as e:
                note = t("gateway.reset.title_error_untitled", error=str(e))
            except Exception:
                pass
        elif not note:  # sanitize_title returned empty (whitespace-only / unprintable)
            note = t("gateway.reset.title_empty_untitled")
        return header + note

    # ------------------------------------------------------- origin / ownership guards

    def _gateway_session_origin_for_id(self, session_id: str) -> Optional[SessionSource]:
        """Best-effort origin lookup for gateway session IDs."""
        lookup = getattr(type(self.session_store), "lookup_by_session_id", None)
        if callable(lookup):
            entry = lookup(self.session_store, session_id)
            return getattr(entry, "origin", None) if entry is not None else None
        # Test doubles / older stores lack the public lookup; fail closed when nothing resolves.
        entries = getattr(self.session_store, "_entries", {}) or {}
        return next((getattr(e, "origin", None) for e in entries.values()
                     if getattr(e, "session_id", None) == session_id), None)

    def _same_origin_chat(self, current: SessionSource, origin: Optional[SessionSource]) -> bool:
        """Whether *origin* is the caller's own lane on every adapter (Matrix rooms included).
        Per-participant sessions must be participant-scoped here too, else a co-member could
        resume another member's live session (IDOR); only an explicitly shared group/thread shares."""
        if origin is None or current is None:
            return False
        if origin.platform != current.platform or origin.chat_id not in known_chat_ids(current.platform, current.chat_id):
            return False
        # Topic lanes of one Telegram private chat are the same person's own DM: /resume may move
        # a conversation between them (#57821). Every other thread is a different session.
        if _private_topic_lanes_of_one_chat(current, origin):
            return True
        # thread_id is part of every session key: threads of one chat are DIFFERENT sessions.
        if _sattr(current, "thread_id") != _sattr(origin, "thread_id"):
            return False
        chat_type = _sattr(current, "chat_type").lower()
        if chat_type in _DM_CHAT_TYPES:
            # A Matrix room that shrank to two members reads as a DM now: its group-era sessions keep
            # the key they were created under.
            if current.platform == Platform.MATRIX and _sattr(origin, "chat_type").lower() not in _DM_CHAT_TYPES:
                return self._same_non_dm_origin(current, origin)
            return _same_dm_origin(current, origin)
        # A blank chat_type could be either scope: both readings must match.
        return self._same_non_dm_origin(current, origin) and (
            bool(chat_type.strip()) or _same_dm_origin(current, origin))

    def _same_non_dm_origin(self, current: SessionSource, origin: SessionSource) -> bool:
        """Same-chat, same-thread *origin* check for a group/channel/thread caller."""
        # Non-DM: a shared key is one session for everyone; a per-user key compares the participant
        # it is built from, failing closed when either side lacks one. The TARGET's key decides: a
        # caller on a shared key (Telegram observe-mode commands) may still not take over another
        # member's per-user session in the same chat (#151756). A participant-less origin (observe
        # sessions stored before ``shared_session`` existed) is the shared key for a shared caller,
        # as ``_row_is_shared_session`` rules for stored rows; a per-user caller still fails closed.
        if self._is_shared_session_source(origin):
            return True
        cur_pid = current.user_id_alt or current.user_id
        org_pid = origin.user_id_alt or origin.user_id
        if not org_pid and getattr(current, "shared_session", False):
            return True
        return bool(cur_pid and org_pid) and cur_pid == org_pid

    def _is_shared_session_source(self, source: SessionSource) -> bool:
        """Whether *source*'s session key is shared by every participant (not per-user); mirrors
        build_session_key's isolation rules so the guards stay in lock-step with the key."""
        return is_shared_multi_user_session(
            source, group_sessions_per_user=getattr(self.config, "group_sessions_per_user", True),
            thread_sessions_per_user=getattr(self.config, "thread_sessions_per_user", False))

    def _row_is_shared_session(self, source: SessionSource, row: dict) -> bool:
        """Whether a same-chat persisted *row* is on a shared key. The caller's own ``shared_session``
        flag (Telegram observe-mode commands) says nothing about the row: the chat can still hold
        members' per-user rows. The row is shared when the config shares this chat shape, its stored
        origin carries the flag, or a shared caller meets a participant-less row (the observe source
        stores none)."""
        if self._is_shared_session_source(dataclasses.replace(source, shared_session=False)):
            return True
        try:
            origin = json.loads(row.get("origin_json") or "{}")
        except (TypeError, ValueError):
            origin = {}
        if isinstance(origin, dict) and origin.get("shared_session"):
            return True
        return not row.get("user_id") and bool(getattr(source, "shared_session", False))

    def _resume_caller_is_admin(self, source: SessionSource) -> bool:
        """Whether *source* is an EXPLICITLY-configured admin (cross-origin /resume).
        Stricter than ``SlashAccessPolicy.is_admin()``, which is True for every caller when slash
        gating is DISABLED — the default config would make everyone cross-origin-capable (IDOR)."""
        try:
            from gateway.slash_access import policy_for_runner_source
            policy = policy_for_runner_source(self, source)
            uid = getattr(source, "user_id", None)
            return bool(policy.enabled and uid and policy.is_admin(uid))
        except Exception:
            return False

    def _persisted_row_proves_owner(self, source: SessionSource, row: dict) -> bool:
        """Whether a persisted (inactive) session *row* provably belongs to *source*'s session key.
        Rows once stored only source + user_id, so the persisted chat/thread origin is compared too
        and legacy NULL rows fail closed.  The table has no user_id_alt column, so an alt-keyed
        (Signal/Feishu) caller is never proven by user_id alone (CWE-639)."""
        caller_src = source.platform.value if source.platform else None
        row_src = row.get("source")
        caller_uid = _sattr(source, "user_id")
        if not caller_uid:
            return False
        row_thread = str(row.get("thread_id") or "")
        caller_dm = _telegram_private_chat_owner(source.platform, _sattr(source, "chat_type"),
                                                 _sattr(source, "chat_id"), caller_uid)
        if caller_dm and caller_dm == _telegram_private_chat_owner(
                row_src, row.get("chat_type"), row.get("chat_id"), row.get("user_id")):
            return True  # another topic lane of the caller's own Telegram DM (#57821)
        if not (row_src and caller_src and str(row_src) == str(caller_src)
                and row_thread == _sattr(source, "thread_id")):
            return False  # blank/legacy source cannot prove the platform; other thread = other session
        row_uid = str(row.get("user_id") or "")
        row_chat = str(row.get("chat_id") or "")
        caller_chat = _sattr(source, "chat_id")
        caller_keys_on_alt = bool(_sattr(source, "user_id_alt"))
        # A no-chat_id DM is keyed PURELY on the participant (alt-keyed caller fails closed).
        dm_proven = (not (caller_keys_on_alt and not (row_chat and caller_chat))
                     and bool(row_uid) and row_uid == caller_uid and row_chat == caller_chat)
        chat_type = _sattr(source, "chat_type").lower()
        if chat_type in _DM_CHAT_TYPES:
            return dm_proven
        # A blank chat_type could be either scope: the DM reading must hold too.
        if not (chat_type.strip() or dm_proven):
            return False
        # Non-DM: both sides must carry chat_id and match (legacy NULL-chat rows fail closed).
        if not (row_chat and caller_chat and row_chat == caller_chat):
            return False
        # A SHARED group/thread is one session for everyone: same-chat proof suffices (a user-id
        # check would block co-members). A per-user key still requires the same owner. The ROW's key
        # decides, not the caller's: an observe-mode caller is shared but the chat still holds
        # members' per-user rows (#151756).
        if self._row_is_shared_session(source, row):
            return True
        if caller_keys_on_alt:
            return False
        return bool(row_uid) and row_uid == caller_uid

    async def _resume_target_allowed(self, source: SessionSource, target_id: str,
                                     allow_override: bool = False) -> bool:
        """Whether *source* may resume session *target_id* (IDOR guard for every adapter).  The live
        origin decides when the target is active; otherwise the DB row must PROVE ownership or fail
        closed.  Admin ``--all`` bypasses."""
        if allow_override and self._resume_caller_is_admin(source):
            return True
        # Only a real SessionSource origin decides; unresolvable/error falls through to DB scoping.
        try:
            origin = self._gateway_session_origin_for_id(target_id)
        except Exception:
            origin = None
        if isinstance(origin, SessionSource):
            return self._same_origin_chat(source, origin)
        if (store := self.persistence) is None:
            return False
        try:
            record = await store.aio.sessions.get(target_id)
        except Exception:
            return False
        row = record.as_session_row() if record is not None else {}
        return self._persisted_row_proves_owner(source, row)

    async def _stored_matrix_lane(self, target_id: str) -> Optional[tuple[SessionSource, str]]:
        """The Matrix lane *target_id* was last used on, and its session key; None when there is none.
        Read from the row, which a finished turn and a switch rewrite: an older route to the same
        session can stay in the routing table ahead of the current one."""
        if (store := self.persistence) is None:
            return None
        try:
            record = await store.aio.sessions.get(target_id)
        except Exception:
            logger.debug("Failed to read session %s for a Matrix resume", target_id, exc_info=True)
            return None
        row = record.as_session_row() if record is not None else {}
        if str(row.get("source") or "") != Platform.MATRIX.value:
            return None
        # A thread of a shared room is shared too, whatever ``thread_sessions_per_user`` says: build_session_key.
        config = self.config  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        return SessionSource(
            platform=Platform.MATRIX, chat_id=str(row.get("chat_id") or ""), user_id=row.get("user_id"),
            chat_type=str(row.get("chat_type") or ""), thread_id=row.get("thread_id"),
            shared_session=not getattr(config, "group_sessions_per_user", True)), str(row.get("session_key") or "")

    def _same_matrix_lane(self, source: SessionSource, stored: Optional[tuple[SessionSource, str]]) -> bool:
        """``_same_origin_chat`` for a :meth:`_stored_matrix_lane`, except that another member's
        per-user session stays theirs after the room was switched to shared sessions."""
        if stored is None or not self._same_origin_chat(source, stored[0]):
            return False
        lane, key = stored
        return _sattr(lane, "user_id") == _sattr(source, "user_id") or not _is_per_user_matrix_key(key, lane)

    async def _matrix_cross_room_allowed(self, source: SessionSource, origin: Optional[SessionSource],
                                         stored: Optional[tuple[SessionSource, str]]) -> bool:
        """Whether ``--cross-room`` may bring a session (its live *origin* and *stored* lane) onto the
        caller's Matrix lane: the flag lifts the ROOM/thread boundary, not the participant one.
        Allowed for a configured admin, the caller's own Matrix session in any room they are still
        joined to, or a session of THIS room keyed on the room rather than on a participant (a DM
        room, a shared room or thread): its stored user is only who opened it, or ``system:*`` for a
        /handoff or cron thread.  A room's DM-era sessions stay
        out of reach once it is a group: members who joined later were not part of them."""
        if self._resume_caller_is_admin(source):
            return True
        caller = _sattr(source, "user_id")
        if not caller or stored is None:
            return False
        lane, key = stored
        # A caller whose own route still names the session opened it as well.
        opened = caller in (_sattr(lane, "user_id"), _sattr(origin, "user_id"))
        if _is_per_user_matrix_key(key, lane) and _sattr(lane, "user_id") != caller:
            return False
        if not lane.chat_id or lane.chat_id != source.chat_id:
            # It can hold what the room's members wrote after the opener left. Asked for a per-user
            # key too: the key does not say what the session held under an earlier one.
            adapter = self._delivery_adapter_for(source)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            is_joined = getattr(adapter, "is_joined_member", None)
            return bool(opened and lane.chat_id and is_joined) and await is_joined(lane.chat_id, caller)
        if opened:
            return True
        if _sattr(lane, "chat_type").lower() in _DM_CHAT_TYPES:
            return _sattr(source, "chat_type").lower() in _DM_CHAT_TYPES
        return self._is_shared_session_source(lane)

    async def _resume_row_visible(self, source: SessionSource, row: dict, allow_all: bool) -> bool:
        """Whether a listing *row* belongs to the caller's origin (blocks cross-origin enumeration of
        ids/previews); Matrix is room-scoped (participant-scoped on a per-user room key), ``--all``
        needs a configured admin everywhere."""
        if allow_all and self._resume_caller_is_admin(source):
            return True
        sid = str(row.get("id") or "")
        if source.platform == Platform.MATRIX:
            return self._gateway_session_origin_for_id(sid) is not None and self._same_matrix_lane(
                source, await self._stored_matrix_lane(sid))
        return await self._resume_target_allowed(source, sid, allow_override=False)

    # ------------------------------------------------------------------ /retry, /undo

    async def _handle_retry_command(self, event: MessageEvent) -> str:
        """Handle /retry command - re-send the last user message."""
        from gateway.session_compression_pause import route_paused, pause_notice
        if route_paused(self.session_store, self._session_key_for_source(event.source)):  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            return pause_notice()
        # The canonical projection skips bookkeeping rows (role=user + display_kind) and pure
        # handoffs while still recognizing a real ask embedded in a compaction carrier.
        from session_rules.turns import (
            history_before_user_originated_turn, retryable_user_text, split_user_originated_turn,
            user_originated_turn_view,
        )

        source = event.source
        session_entry = await self.async_session_store.get_or_create_session(source)
        # Under a session authority the rewrite commits in the re-send's own admission, fenced on
        # the active rows read here (before the transcript, so any later write fails the fence).
        owned = self._retry_owned_store(session_entry.session_id)
        try:
            pinned = owned and await asyncio.to_thread(
                _authority_store(owned).messages.active_message_ids, session_entry.session_id)
            history = await self.async_session_store.load_transcript(session_entry.session_id)
        except TranscriptReadError:
            return history_unreadable()
        except Exception:
            logger.debug("/retry could not read the active rows of %s", session_entry.session_id, exc_info=True)
            return history_unreadable()
        last_user_idx = next((i for i in range(len(history) - 1, -1, -1)
                              if user_originated_turn_view(history[i]) is not None), None)
        if last_user_idx is None:
            return t("gateway.retry.no_previous")
        # Resolve text + scaffold-preserving prefix BEFORE any write; messaging retries cannot
        # reconstruct attachments, so media/unknown content is rejected with the session untouched.
        try:
            truncated, live_view = history_before_user_originated_turn(history, last_user_idx)
            last_user_msg = retryable_user_text(live_view.get("content"))
            handoff, _ = split_user_originated_turn(history[last_user_idx])
        except ValueError as exc:
            return t("gateway.retry.unsafe", error=exc)
        note = "[The user sent an image"  # run_inbound._enrich_message_with_vision
        if note in str(history[last_user_idx].get("api_content") or "") and note not in last_user_msg:
            # A text-mode image turn keeps its vision note only in the sidecar (durable_user_text): a TEXT
            # re-send would carry neither the image nor the description the model was given.
            return t("gateway.retry.unsafe", error="retry does not support media content")
        # Answer the refusals the re-sent turn would hit BEFORE the transcript rewrite: /retry
        # passes the post-command gates as a canonical command, the plain-text re-send does not,
        # and a refusal after the rewrite leaves the transcript shorter and loses the user's turn.
        readmission_reply = self._retry_readmission_reply(source, last_user_msg)
        if readmission_reply is not None:
            return readmission_reply

        if owned:
            return (await self._retry_in_admission(
                event, session_entry, owned, pinned, truncated, last_user_msg, handoff is not None)) or ""
        if handoff is not None:
            # Composite carrier (one row = retained summary + live ask): the carrier-aware rewind
            # archives it and inserts the pure scaffold atomically, reselecting the latest carrier
            # on the same snapshot so a concurrent newer turn is never removed for stale text.
            try:
                # Plain turns take the rewrite path below.
                rewind_result = await self.async_session_store.rewind_session(
                    session_entry.session_id, 1, require_retryable_composite=True)
            except ValueError as exc:
                return t("gateway.retry.unsafe", error=exc)
            if rewind_result is None:
                return t("gateway.retry.failed_unchanged")
            last_user_msg = rewind_result["target_text"]
        # active_only preserves the active=0/compacted=1 archive left by in-place compaction and marks the
        # replaced rows removed, so their archived or parent copies stay hidden.
        elif not await self.async_session_store.rewrite_transcript(
            session_entry.session_id, truncated, active_only=True, reject_active_turn_lease=True):
            return t("gateway.retry.failed_unchanged")
        else:  # Composite retries already reset reads through rewind_session.
            from agent.tool_guardrails import _reset_read_dedup_caches
            _reset_read_dedup_caches(session_entry.session_id, session_id=session_entry.session_id)
        session_entry.last_prompt_tokens = 0  # transcript was truncated
        self._record_model_friction("retry", source, session_entry.session_id)
        # The re-sent turn is the /retry event's own turn, built on its authenticated source: carry
        # that event's native callback to it, or admission refuses it under multiplex (#139040).
        from gateway.session_ingress_context import carry_callback
        turn = MessageEvent(
            text=last_user_msg, message_type=MessageType.TEXT, source=source,
            raw_message=event.raw_message, channel_prompt=event.channel_prompt)
        carry_callback(event, turn)
        return await self._handle_message(turn)

    def _retry_owned_store(self, session_id: str):
        """The routed authority when its store holds both *session_id*'s transcript and its admission
        ledger, or None (no authority: the rewrite-then-send path). One store means one write
        transaction can carry the rewrite and the admission (#139257 step 2)."""
        from gateway.session_authorities import active_authority
        from gateway.session_persistence import authority_persistence
        authority = active_authority(self)
        if authority is None:
            return None
        owner = authority_persistence(authority)
        store = self.session_store._persistence_for_session_id(session_id)
        return authority if owner is not None and store is not None and store.scope == owner.scope else None

    async def _retry_in_admission(self, event, session_entry, authority, pinned, truncated, resend_text,
                                  composite: bool) -> Optional[str]:
        """Plan the rewrite, bind it to the re-send and let ``admit_native`` commit both in one write
        (``gateway.session_retry_admission``). A refusal leaves the transcript as it was; a
        transcript changed since the read refuses both."""
        from gateway import session_retry_admission as retry_admission
        from gateway.session_ingress_context import carry_callback
        from persistence.authority.admissions import ActiveReplace, CarrierRewind, RetryRewriteRefused
        from persistence.conversation.messages import RewindTargetUnavailable
        from persistence.core.errors import AuthorityRefusal
        session_id = session_entry.session_id
        store = _authority_store(authority)
        if composite:
            # The carrier-aware rewind, planned on the same snapshot: archive the carrier, keep its scaffold.
            try:
                plan = await asyncio.to_thread(store.messages.plan_user_turn_rewind, session_id,
                                               -1, require_retryable=True, require_composite=True)
            except ValueError as exc:
                if isinstance(exc, RewindTargetUnavailable):
                    return t("gateway.retry.failed_unchanged")
                return t("gateway.retry.unsafe", error=exc)
            except RuntimeError:  # the history changed under the plan, or the target has no row id
                logger.debug("/retry carrier plan refused for %s", session_id, exc_info=True)
                return t("gateway.retry.failed_unchanged")
            if plan.expected_active_ids != pinned:
                return t("gateway.retry.failed_unchanged")
            resend_text = plan.live_text
            planned = CarrierRewind(session_id, plan.target_row_id, tuple(plan.expected_active_ids),
                                    plan.expected_target_content)
        else:
            from session_rules.recovery import without_projected_orphans
            planned = ActiveReplace(
                session_id, tuple(dict(m) for m in without_projected_orphans(truncated)), tuple(pinned),
            )

        def committed():
            from agent.tool_guardrails import _reset_read_dedup_caches
            _reset_read_dedup_caches(session_id, session_id=session_id)
            self.session_store._clear_dirty_transcript(session_id, session_entry.session_key)
            session_entry.last_prompt_tokens = 0  # transcript was truncated
            self._record_model_friction("retry", event.source, session_id)
        rewrite = retry_admission.RetryRewrite(store=store, rewrite=planned, source=event.source, on_commit=committed)
        turn = MessageEvent(
            text=resend_text, message_type=MessageType.TEXT, source=event.source,
            raw_message=event.raw_message, channel_prompt=event.channel_prompt)
        carry_callback(event, turn)
        token = retry_admission.bind(rewrite)
        try:
            return await self._handle_message(turn)
        except RetryRewriteRefused as exc:
            logger.info("/retry refused with the transcript unchanged for %s: %s", session_id, exc)
            return t("gateway.retry.failed_unchanged")
        except AuthorityRefusal as exc:
            if not rewrite.applied and exc.reason == 'runtime_draining':
                # The drain began after the pre-check: the re-send was refused, nothing rewritten.
                return t("gateway.busy.drain_rejected", action=self._status_action_gerund())
            raise
        finally:
            retry_admission.unbind(token)

    def _retry_readmission_reply(self, source: SessionSource, resend_text: str) -> Optional[str]:
        """Refusal the /retry re-send would meet in ``_handle_message``, if any — checked before the
        transcript rewrite so a refused /retry leaves the transcript untouched.  Mirrors the gates
        the re-sent plain-text turn passes after canonical command dispatch: the emergency-stop
        pause (canonical commands pass it, plain turns do not), the external-drain new-turn refusal
        and the active-session cap.  Not race-free — a drain can engage or the cap can fill between
        this check and the re-send — but every refusal known up front is answered with the
        transcript intact."""
        resend = MessageEvent(text=resend_text, message_type=MessageType.TEXT, source=source)
        paused_notice = self._hm_estop_gate(resend, source, False)
        if paused_notice is not None:
            return paused_notice
        if getattr(self, "_external_drain_active", False):
            return t("gateway.busy.draining_maintenance")
        authority_reply = self._retry_authority_refusal(source)
        if authority_reply is not None:
            return authority_reply
        return self._active_session_limit_message(self._session_key_for_source(source))

    def _retry_authority_refusal(self, source: SessionSource) -> Optional[str]:
        """The routed authority's own admission refusals for the re-send (#139257): a draining or
        retiring runtime (``runtime_draining``) and a full FIFO (``queue_full``), the gates
        ``admit_native`` applies. Same not-race-free caveat as the caller."""
        from gateway.session_authorities import active_authority
        authority = active_authority(self)
        if authority is None:
            return None
        from persistence.authority.vocabulary import ADMISSION_QUEUE_MAX
        from persistence.core.errors import AuthorityRefusal
        try:
            authority._require_admission_open()
        except AuthorityRefusal:
            return t("gateway.busy.drain_rejected", action=self._status_action_gerund())
        entry = self.session_store.lookup_by_session_key(self._session_key_for_source(source))
        if entry is None:
            return None
        rows = _authority_store(authority).admissions.list(session_id=authority.logical_owner(entry.session_id))
        if sum(row.status == "queued" for row in rows) >= ADMISSION_QUEUE_MAX:
            from gateway.session_ingress import QUEUE_FULL_REPLY
            return QUEUE_FULL_REPLY
        return None

    def _record_model_friction(self, signal: str, source, session_id: str, turns: int = 1) -> None:
        """Slash dispatch does not install the routed profile's scope, so a multiplexed runner
        names the owning home explicitly."""
        from hermes_cli.observability.shared_metrics_model import record_model_friction
        home = None
        if getattr(getattr(self, "config", None), "multiplex_profiles", False):
            with contextlib.suppress(Exception):
                home = self._resolve_profile_home_for_source(source)
        record_model_friction(signal, session_id=session_id, hermes_home=home, turns=turns)

    async def _handle_undo_command(self, event: MessageEvent) -> str:
        """Handle /undo [N] — back up N user turns (default 1), soft-deleting the truncated rows and
        echoing the backed-up text; evicts the cached agent so the next turn rebuilds from the
        active-only transcript."""
        source = event.source
        n = 1
        raw_args = event.get_command_args().strip()
        if raw_args:
            try:
                n = max(1, int(raw_args.split()[0]))
            except ValueError:
                return t("gateway.undo.invalid_count", arg=raw_args.split()[0])
        session_entry = await self.async_session_store.get_or_create_session(source)
        result = await self.async_session_store.rewind_session(session_entry.session_id, n)
        if result is None:
            return t("gateway.undo.nothing")
        session_entry.last_prompt_tokens = 0  # transcript was truncated
        self._record_model_friction("undo", source, session_entry.session_id, result.get("turns_undone") or 1)
        try:
            # The cache is keyed by the profile-namespaced key; a bare build_session_key(source)
            # yields ``agent:main:…`` and misses for every secondary profile.
            self._evict_cached_agent(self._session_key_for_source(source))
        except Exception as e:
            logger.debug("undo: cached-agent eviction skipped: %s", e)
        target_text = result["target_text"]
        preview = target_text[:200] + "..." if len(target_text) > 200 else target_text
        reply = t("gateway.undo.removed", turns=result["turns_undone"],
                  count=result["rewound_count"], preview=preview)
        if (mgr := self._checkpoint_manager(source)) is not None:
            # Same manager and cwd /rollback lists.
            from agent.checkpoints.undo_hint import format_undo_rollback_hint, undo_changed_files
            files = await asyncio.to_thread(undo_changed_files, mgr, self._terminal_cwd(), result.get("undo_since"))
            if line := format_undo_rollback_hint(files):
                reply += "\n" + line
        return reply

    # --------------------------------------------------------------------- /compress

    async def _handle_compress_command(self, event: MessageEvent) -> str:
        """Profile-scoping wrapper around manual /compress: multiplexed gateways resolve credentials
        through the fail-closed per-profile secret scope, which slash dispatch (unlike ``_run_agent``)
        does not install — unscoped, /compress would raise ``UnscopedSecretError``."""
        if not getattr(getattr(self, "config", None), "multiplex_profiles", False):
            return await self._handle_compress_command_inner(event)
        from gateway.run import _profile_runtime_scope
        with _profile_runtime_scope(self._resolve_profile_home_for_source(event.source)):
            return await self._handle_compress_command_inner(event)

    async def _compress_codex_app_server_session(self, session_key: str, session_id: str,
                                                 trigger: Optional[str] = None) -> str:
        return (await _compress_codex_app_server_outcome(self, session_key, session_id, trigger=trigger)).text

    async def _handle_compress_command_inner(self, event: MessageEvent) -> str:
        """Handle /compress -- manually compress conversation context; ``/compress <focus>`` tells
        the summariser what to preserve. Flags/positional forms are parsed by the shared core."""
        from agent.compaction.modes.manual import MIN_MESSAGES, parse_compress_args

        source = event.source
        session_entry = await self.async_session_store.get_or_create_session(source)
        try:
            history = await self.async_session_store.load_transcript(session_entry.session_id)
        except TranscriptReadError:
            return history_unreadable()
        if not history or len(history) < MIN_MESSAGES:
            return t("gateway.compress.not_enough")
        request = parse_compress_args(event.get_command_args() or "")
        _agg_note = t("gateway.compress.aggressive_unsupported") if request.aggressive else ""
        if request.aggressive and not request.preview:
            return _agg_note
        if request.preview:
            return _compress_preview_reply(history, request.partial, request.keep_last, request.focus_topic, _agg_note)
        try:
            return await self._run_manual_compression(source, session_entry, history, request)
        except Exception as e:
            logger.warning("Manual compress failed: %s", e)
            return t("gateway.compress.failed", error=redact_for_chat_egress(str(e)))

    async def _run_manual_compression(self, source, session_entry, history: list, request, *,
                                      trigger: Optional[str] = None, session_agent=None) -> str:
        """Build a temporary agent, run the shared compress core, persist, and describe the outcome."""
        return (await self._run_manual_compression_outcome(
            source, session_entry, history, request, trigger=trigger, session_agent=session_agent)).text

    async def _run_manual_compression_outcome(self, source, session_entry, history: list, request, *,
                                              trigger: Optional[str] = None,
                                              session_agent=None) -> ManualCompressionOutcome:
        """Build a temporary agent, run the shared compress core, persist, and return text + status."""
        from agent.compaction.conversation_compression import finalize_context_engine_compression_notification
        from agent.compaction.modes.manual import compress_now, render_compress_result
        from agent.compaction.ui.display import engine_outcome
        from gateway.run_turn_hygiene import compaction_agent_scope
        from gateway.session_compression_pause import is_paused

        session_key = self._session_key_for_source(source)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        model, runtime_kwargs = self._resolve_session_agent_runtime(source=source, session_key=session_key)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        if str(runtime_kwargs.get("api_mode") or "").lower() == "codex_app_server":
            # Context lives in the server-side thread of the LIVE cached agent; a temporary agent
            # has none (and finally-eviction would destroy the real context).
            outcome = await _compress_codex_app_server_outcome(
                self, session_key, session_entry.session_id, trigger=trigger)
            if trigger is None and outcome.status == "compressed":
                return await _recover_after_compress(self, source, session_entry, outcome, evict=False)
            return outcome
        from gateway.run_manual_fallback import has_auth
        if not has_auth(runtime_kwargs):
            return ManualCompressionOutcome(t("gateway.compress.no_provider"), "no_provider")
        # FULL transcript (tool results included), like auto-compress: user/assistant-only starves
        # tool-result pruning and can trip the protect-first/last early-return.
        msgs = [m for m in history if m.get("role") in {"user", "assistant", "tool"}]
        # Assign, not setdefault (a resolver value would be a stale placeholder). Platform + stable
        # gateway session key bind this agent (context engines, memory provider) to the original
        # conversation, not a default "cli" host; the provider also learns it is a "flush" helper.
        runtime_kwargs.update(compaction_agent_scope(source, session_key))
        # Same reasoning setting as a live turn (session ``/reasoning`` > per-model > global): without it
        # the transport applies its default effort — a 400 on non-reasoning models.
        runtime_kwargs["reasoning_config"] = self._resolve_session_reasoning_config(source=source, model=model)  # ty: ignore[missing-attribute]  # GatewayRunner mixin

        tmp_agent = await self._build_manual_compression_agent(session_entry.session_id, model, runtime_kwargs)
        started_id, tell_viewers, result = session_entry.session_id, None, None
        # The live agent is evicted below: this compaction splices (or waits for) what it prepared ahead, as
        # hygiene does, instead of paying for a second summary. Another session's agent keeps its own.
        live = self._cached_agent_for(session_key, lockless_fallback=True)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        if getattr(live, "session_id", None) == started_id:
            hand_over(live, tmp_agent)
        try:
            # Not a bare run_in_executor: the profile secret scope is a contextvar the default
            # executor hop would drop, failing aux-client credential resolution closed.
            result = await self._run_in_executor_with_context(  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                lambda: compress_now(tmp_agent, msgs, request, system_message="", skip_without_window=True,
                                     task_id=session_entry.session_id or "default", trigger=trigger))
            if result.status == "nothing_to_do":
                return ManualCompressionOutcome(t("gateway.compress.nothing_to_do"), "noop")
            if result.status != "compressed":
                return ManualCompressionOutcome("\n".join(render_compress_result(result)), "noop")
            reply_text = "\n".join(_manual_compression_reply_lines(
                result.summary, engine_outcome(tmp_agent.context_compressor), request.focus_topic))
            if not result.committed:
                status = "failed" if (result.summary or {}).get("aborted") else "noop"
                return ManualCompressionOutcome(reply_text, status)
            compacted_id = session_entry.session_id  # the persist below moves it to a rotation's child
            adopted = await self._persist_manual_compression(
                tmp_agent, session_entry, source, result.after_messages,
                touch_activity=compaction_persists_session_activity(tmp_agent, trigger))
            if not adopted:
                return ManualCompressionOutcome(reply_text, "noop")
            finalize_context_engine_compression_notification(tmp_agent, committed=True)
            # Off the viewer's turn (cache edge, idle, a messaging /compress): its bar still shows the
            # pre-compaction context until told, since no turn of its own publishes usage.
            tell_viewers = await asyncio.to_thread(publish_compacted_context, self, session_key, compacted_id,
                                                   tmp_agent, result.after_messages, session_agent)
            after_count = len([m for m in result.after_messages if m.get("role") in {"user", "assistant", "tool"}])
        except Exception:
            if is_paused(session_entry) and result is not None and result.committed:
                return _failed_recovery()
            raise
        finally:
            finalize_context_engine_compression_notification(tmp_agent, committed=False)
            cached = self._cached_agent_for(session_key, lockless_fallback=True)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            if not is_paused(session_entry) and (cached is None or getattr(cached, "session_id", None) in {started_id, tmp_agent.session_id}):
                self._evict_cached_agent(session_key)  # next turn rebuilds the prompt from current files
            # else a /resume or /new took the key mid-summary: the cached agent is the new session's
            if tell_viewers is not None:  # after the evict: a snapshot then answers the size the frame shows
                tell_viewers()
            # Off-loop + bounded: teardown can block on subprocess/network/SQLite.
            await self._cleanup_agent_resources_off_loop(tmp_agent, context="manual compression",  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                                                         session_key=session_key)
        outcome = ManualCompressionOutcome(reply_text, "compressed", message_count=after_count)
        if trigger is None:
            return await _recover_after_compress(self, source, session_entry, outcome)
        return outcome

    async def _build_manual_compression_agent(self, session_id: str, model, runtime_kwargs: dict):
        """Build the throwaway AIAgent that performs a manual /compress rewrite of *session_id*."""
        from run_agent import AIAgent
        from gateway.run import _GATEWAY_HYGIENE_PLATFORM, _seed_hygiene_system_prompt
        from agent.prompt_caching import refresh_auto_cache_ttl
        from hermes_cli.config import load_config as _load_cfg
        from utils import is_truthy_value as _is_truthy

        # _compress_context may persist its cached system prompt, and this agent runs outside the
        # live session's prompt environment — restore the exact live prompt so provider blocks stay.
        session_row = None
        if (store := self.persistence) is not None:
            try:
                record = await store.aio.sessions.get(session_id)
                session_row = {"system_prompt": record.system_prompt} if record is not None else None
            except Exception as exc:
                logger.warning(
                    "Manual compression could not restore the system prompt for session %s: %s. "
                    "Preserving an empty prompt so the live turn rebuilds it with its configured "
                    "providers.", session_id, exc, exc_info=True)

        # compression.checkpoint_required needs the memory provider loaded so _compress_context()
        # can write the pre-compression checkpoint; otherwise keep the fast path (no provider init).
        _checkpoint_required = _is_truthy(
            ((_load_cfg() or {}).get("compression") or {}).get("checkpoint_required"),
            default=False)
        from gateway.run_manual_fallback import constructor_kwargs
        tmp_agent = AIAgent(**constructor_kwargs(runtime_kwargs, compression=True), model=model, max_iterations=4, quiet_mode=True,
                            skip_memory=not _checkpoint_required, enabled_toolsets=["memory"],
                            session_id=session_id, persistence=getattr(self, "persistence", None))
        _seed_hygiene_system_prompt(tmp_agent, session_row)
        # Real platform during construction (context engines bind correctly); the stamp afterwards
        # only marks this agent as no real surface. Since #104414 Platform is not a restore-identity
        # field, so it no longer forces the next live turn to rebuild; the seed's retain flag is what
        # keeps the reduced-toolset build out of the session row (#122822).
        tmp_agent.platform = _GATEWAY_HYGIENE_PLATFORM
        refresh_auto_cache_ttl(tmp_agent)
        tmp_agent._print_fn = lambda *a, **kw: None
        # close() must not end the rotated session the gateway entry now points at.
        tmp_agent._end_session_on_close = False
        return tmp_agent

    async def _persist_manual_compression(self, tmp_agent, session_entry, source, compressed, *, touch_activity=True) -> bool:
        """Commit a manual /compress result to the session store.  Rotation (new continuation id)
        makes the NEW session durable (already published, else rewritten) so the original stays searchable;
        persist BEFORE repointing so a failed write is fatal and old history stays reachable.
        In-place compaction already archived + inserted rows, and a rewrite would DELETE the
        archive; an unchanged id without in-place means rotation FAILED.
        Returns True when adopted/committed, False when an attached route moved on mid-summary."""
        from gateway.session_detached import detached_route_of

        new_session_id, sessions = tmp_agent.session_id, self.async_session_store
        detached = detached_route_of(source) is not None
        if new_session_id != session_entry.session_id:
            if detached:
                # Register the owner hint BEFORE persisting so secondary-profile by-id writes/reads
                # resolve to the secondary profile's store rather than the launch home.
                self.session_store._lazy("_session_owner_hints", dict)[new_session_id] = session_entry.session_key
            # Published child is already durable; a rewrite would drop rows cloned at publish.
            if not await sessions.persist_rotated_compression_child(
                    session_entry.session_id, new_session_id, compressed):
                raise RuntimeError(f"failed to persist compressed transcript for session {new_session_id}")
            if detached:
                # Detached sessions have no entry in SessionStore._entries (detached_entry() reads
                # persistence.lineage.tip() directly) and must never retarget the chat's topic binding.
                session_entry.session_id = new_session_id
            else:
                if not await sessions.adopt_compression_child(
                        session_entry.session_key, session_entry.session_id, new_session_id):
                    # A /resume or /new moved the route while the summary ran: the child stays a durable
                    # continuation of the old session, but repointing the route or the topic binding to
                    # it would undo that switch (the next message's binding heal follows the binding).
                    logger.info("Manual /compress: route %s moved off %s during compaction; child %s not adopted",
                                session_entry.session_key, session_entry.session_id, new_session_id)
                    return False
                session_entry.session_id = new_session_id
                await asyncio.to_thread(self._sync_telegram_topic_binding, source, session_entry,
                                        reason="compress-command")
        elif not getattr(tmp_agent, "_last_compaction_in_place", False):
            logger.warning(
                "Manual /compress: session rotation did not occur (session_id unchanged) and in-place "
                "mode is off — preserving original transcript instead of overwriting it (#44794).")
        if not detached:
            await sessions.update_session(session_entry.session_key, last_prompt_tokens=0, touch_activity=touch_activity,
                                          expected_session_id=session_entry.session_id)
        return True

    # ------------------------------------------------------------------------ /topic

    async def _handle_topic_command(self, event: MessageEvent, args: str = "") -> str:
        """Handle /topic for Telegram DM user-managed topic sessions."""
        source = event.source
        if source.platform != Platform.TELEGRAM or source.chat_type != "dm":
            return t("gateway.topic.not_telegram_dm")
        if (store := self.persistence) is None:
            return self._session_db_unavailable_reply()

        # Defense in depth: /topic mutates SQLite side tables, so re-check the allowlist here.
        try:
            if not await self._authorize_source_prepared(source):  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                return t("gateway.topic.unauthorized")
        except Exception:
            logger.debug("Topic auth check failed", exc_info=True)

        args = event.get_command_args().strip()
        if args.lower() in {"help", "?", "-h", "--help"}:
            return self._telegram_topic_help_text()
        if args.lower() in {"off", "disable", "stop"}:
            return await self._disable_telegram_topic_mode_for_chat(source)
        if args:
            if not source.thread_id:
                return t("gateway.topic.restore_needs_topic")
            return await self._restore_telegram_topic_session(event, args)

        capabilities = await self._get_telegram_topic_capabilities(source)
        if capabilities.get("checked"):
            blocked_key = None
            if capabilities.get("has_topics_enabled") is False:
                blocked_key = "gateway.topic.topics_disabled"
            elif capabilities.get("allows_users_to_create_topics") is False:
                blocked_key = "gateway.topic.topics_user_disallowed"
            if blocked_key:  # debounced BotFather screenshot
                if self._should_send_telegram_capability_hint(source):
                    await self._send_telegram_topic_setup_image(source)
                return t(blocked_key)

        profile_name = self._telegram_topic_profile_name(source)
        try:
            await store.aio.routing.enable_topic_mode(
                chat_id=str(source.chat_id), user_id=str(source.user_id), profile_name=profile_name,
                has_topics_enabled=capabilities.get("has_topics_enabled"),
                allows_users_to_create_topics=capabilities.get("allows_users_to_create_topics"))
        except Exception as exc:
            logger.exception("Failed to enable Telegram topic mode")
            return t("gateway.topic.enable_failed", error=exc)

        if not source.thread_id:
            return await self._telegram_topic_root_status_message(source)
        try:
            binding = await store.aio.routing.get_topic_binding(
                chat_id=str(source.chat_id), thread_id=str(source.thread_id),
                profile_name=profile_name)
        except Exception:
            logger.debug("Failed to read Telegram topic binding", exc_info=True)
            binding = None
        if not binding:
            return t("gateway.topic.thread_ready")
        session_id = str(binding.session_id or "")
        try:
            title = await store.aio.sessions.get_title(session_id)
        except Exception:
            title = None
        return t("gateway.topic.bound_status", label=title or t("gateway.topic.untitled_session"),
                 session_id=session_id)

    # ------------------------------------------------------------------ /save, /title

    async def _handle_save_command(self, event: MessageEvent) -> str:
        """Handle /save — export the current session and send it as a document."""
        import tempfile
        from hermes_cli.session_export import (
            SAVE_USAGE, default_save_filename, load_save_snapshot, normalize_save_format, render_session_for_save)

        parts = event.get_command_args().split()
        redact = bool(parts) and parts[-1].lower() in ("redact", "--redact")
        if redact:
            parts = parts[:-1]
        if not parts:
            return SAVE_USAGE
        try:
            fmt = normalize_save_format(parts[0])
        except ValueError as e:
            return f"{e}\n\n{SAVE_USAGE}"

        source = event.source
        session_entry = await self.async_session_store.get_or_create_session(source)
        session_id = session_entry.session_id
        store = getattr(self, "persistence", None)
        if store is None:
            return t("gateway.shared.session_db_unavailable")
        # Never trust path separators from chat input; the filename is only echoed to the platform.
        filename = parts[1] if len(parts) > 1 else default_save_filename(session_id, fmt)
        filename = os.path.basename(filename) or default_save_filename(session_id, fmt)
        from persistence.core.errors import ExportTooLarge
        try:
            # One off-loop hop for the cap check + read; the helper is shared with the CLI and TUI /save.
            export_data = await asyncio.to_thread(load_save_snapshot, store, session_id, fmt, persistence=store)
        except ExportTooLarge as e:
            return str(e)
        if not export_data:
            return t("gateway.save.no_messages", session_id=session_id)
        if redact:
            from hermes_cli.session_export_md import redact_session_data
            export_data = redact_session_data(export_data)
        temp_dir = tempfile.mkdtemp(prefix="hermes_save_")
        temp_path = os.path.join(temp_dir, filename)
        try:
            # Off-loop: render + write scale with transcript size (multi-MB) and would stall the loop.
            def _render_and_write() -> None:
                rendered = render_session_for_save(export_data, fmt)
                with open(temp_path, "w", encoding="utf-8") as f:
                    f.write(rendered)

            await asyncio.to_thread(_render_and_write)
            # Profile-aware: under multiplex the requester's bot lives in _profile_adapters, not self.adapters.
            adapter = self._delivery_adapter_for(source)
            if not adapter:
                return t("gateway.save.no_adapter")
            await adapter.send_document(chat_id=source.chat_id, file_path=temp_path,
                                        caption=t("gateway.save.caption", filename=filename), file_name=filename)
            return t("gateway.save.complete")
        except Exception as e:
            logger.warning("Session /save failed: %s", e)
            return t("gateway.save.failed", error=e)
        finally:
            with contextlib.suppress(Exception):
                os.remove(temp_path)
                os.rmdir(temp_dir)

    async def _handle_title_command(self, event: MessageEvent) -> str:
        """Handle /title command — set or show the current session's title."""
        source = event.source
        session_entry = await self.async_session_store.get_or_create_session(source)
        session_id = session_entry.session_id
        if (store := self.persistence) is None:
            return self._session_db_unavailable_reply()
        from persistence.conversation.sessions import NewSession, sanitize_title

        # The session may only exist in session_store so far (first command in a new session).
        # The messaging origin is persisted so a later /resume of this titled-but-inactive session
        # can prove it belongs to the caller's chat/thread (IDOR scoping).
        if await store.aio.sessions.get_title(session_id) is None:
            with contextlib.suppress(Exception):  # may already exist
                await store.aio.sessions.create(NewSession(
                    session_id=session_id,
                    source=source.platform.value if source.platform else "unknown",
                    user_id=source.user_id, chat_id=source.chat_id, chat_type=source.chat_type,
                    thread_id=source.thread_id))
        title_arg = event.get_command_args().strip()
        if not title_arg:
            title = await store.aio.sessions.get_title(session_id)
            if title:
                return t("gateway.title.current_with_title", session_id=session_id, title=title)
            return t("gateway.title.current_no_title", session_id=session_id)
        try:
            sanitized = sanitize_title(title_arg)
        except ValueError as e:
            return t("gateway.shared.warn_passthrough", error=e)
        if not sanitized:
            return t("gateway.title.empty_after_clean")
        try:
            if not await store.aio.sessions.set_title(session_id, sanitized):
                return t("gateway.title.not_found")
        except ValueError as e:
            return t("gateway.shared.warn_passthrough", error=e)
        # Mirror the title onto the Telegram forum topic name (auto titles already do this).
        try:
            await asyncio.to_thread(self._schedule_telegram_topic_title_rename, source, session_id, sanitized)
        except Exception:
            logger.debug("Failed to rename Telegram topic from /title", exc_info=True)
        return t("gateway.title.set_to", title=sanitized)

    # -------------------------------------------------------------- /resume

    async def _resume_listing_rows(self, source, session_key: str, allow_all: bool, include_unnamed: bool,
                                   search_query: str | None) -> tuple[list[dict], bool, str | None]:
        """``(rows, cross_origin, scope_notice)`` behind ``/resume``'s listing and its numbers.

        Named sessions of this chat (``full`` adds unnamed, ``search`` filters), the current one
        marked, ranked by lineage activity (#114271); ``all`` widens to every origin for an admin
        only (else any caller could enumerate other origins' ids/titles/previews), and a non-admin
        gets an explicit note instead of a silent narrowing.
        """
        from hermes_cli.session_listing import query_session_listing
        store = self.persistence
        cross_origin = allow_all and self._resume_caller_is_admin(source)
        scope_notice = t("gateway.sessions.all_requires_admin") if allow_all and not cross_origin else None
        current_entry = await self.async_session_store.get_or_create_session(source)
        rows = await asyncio.to_thread(
            query_session_listing, store, persistence=store,
            source=source.platform.value if source.platform else None,
            session_key=None if cross_origin else session_key,
            current_session_id=current_entry.session_id, include_current_session=True,
            include_all_sources=cross_origin, include_unnamed=include_unnamed,
            search_query=search_query, order_by_last_active=True,
            # Search filters in SQL: over-fetch so origin-invisible matches don't consume the page.
            # Cron runs mint a session per tick, so an active scheduler buries human rows in both the
            # browse and search pages; they have their own surface (/cron, CLI ``--source cron``).
            limit=50 if search_query else 10, exclude_sources=["tool", "cron"])
        if not cross_origin:
            rows = [row for row in rows if await self._resume_row_visible(source, row, allow_all=False)]
        return rows[:10], cross_origin, scope_notice

    async def _resolve_resume_target(self, source, session_key: str, name: str, allow_all: bool,
                                     include_unnamed: bool = False):
        """``(target_id, name)`` for a numbered row of the matching ``/resume`` listing, a session id
        or a title; else the error reply."""
        store = self.persistence
        if name.isdigit():
            try:
                rows, _, _ = await self._resume_listing_rows(source, session_key, allow_all, include_unnamed, None)
            except Exception as e:
                logger.debug("Failed to list sessions for numeric resume: %s", e)
                return t("gateway.resume.list_failed", error=e)
            picks = [row for row in rows if not row.get("is_current_session")]
            index = int(name)
            if index < 1 or index > len(picks):
                return t("gateway.resume.out_of_range", index=index)
            target = picks[index - 1]
            target_id, name = target.get("id"), target.get("title") or target.get("id") or name
        else:  # session id first, then title
            session = await store.aio.sessions.get(name)
            target_id = session.session_id if session else await store.aio.sessions.resolve_by_title(name)
        if not target_id:
            return t("gateway.resume.not_found", name=name)
        # Follow compression continuations to the live transcript (matches CLI /resume).
        try:
            # Follow that chain so gateway /resume matches CLI behavior (#15000).
            target_id = await store.aio.lineage.resolve_resume_target(target_id)
        except Exception as e:
            logger.debug("Failed to resolve resume continuation for %s: %s", target_id, e)
        return target_id, name

    def _resume_refused(self, source, name: str) -> str:
        """The reply for a session the caller may not resume: the same words as for one that does not
        exist, or any caller could learn which titles and ids other people's sessions have. A configured
        admin can list them all with ``/resume all`` and is told the real reason."""
        return t("gateway.resume.blocked_not_owner" if self._resume_caller_is_admin(source)
                 else "gateway.resume.not_found", name=name)

    async def _resume_access_denied_reply(self, source, target_id: str, name: str, allow_all: bool,
                                          allow_cross_room: bool) -> Optional[str]:
        """IDOR guard: a session id/title is a routing handle, not authority — bind /resume to the
        caller's own room (Matrix) or platform/user/chat (other adapters)."""
        if source.platform == Platform.MATRIX:
            target_origin = self._gateway_session_origin_for_id(target_id)
            stored = await self._stored_matrix_lane(target_id)
            if target_origin is not None and self._same_matrix_lane(source, stored):
                return None
            # Decided before the hints below: they name the target's room and suggest the flag.
            if not await self._matrix_cross_room_allowed(source, target_origin, stored):
                return self._resume_refused(source, name)
            if allow_cross_room:
                return None
            if target_origin is None or stored is None or stored[0].chat_id != target_origin.chat_id:
                return t("gateway.resume.matrix_blocked_no_origin", name=name)
            return t("gateway.resume.matrix_blocked_other_room", name=name,
                     room=target_origin.chat_name or target_origin.chat_id)
        if await self._resume_target_allowed(source, target_id, allow_override=(allow_all or allow_cross_room)):
            return None
        return self._resume_refused(source, name)

    async def _handle_resume_command(self, event: MessageEvent) -> str:
        """Handle /resume [all|full|search <q>|<number|id|title>] — list sessions or switch to one."""
        if (store := self.persistence) is None:
            return self._session_db_unavailable_reply()
        try:
            allow_all, include_unnamed, allow_cross_room, name, search_query = _parse_resume_args(
                event.get_command_args().strip())
        except ValueError as exc:
            return t("gateway.resume.parse_error", error=exc)
        if search_query == "":
            return t("gateway.sessions.usage_search")
        source = await asyncio.to_thread(self._normalize_source_for_session_key, event.source)
        session_key = self._session_key_for_source(source)
        if not name:
            try:
                return await self._resume_listing_reply(source, session_key, allow_all, include_unnamed, search_query)
            except Exception as e:
                logger.debug("Failed to list sessions: %s", e)
                return t("gateway.resume.list_failed", error=e)

        resolved = await self._resolve_resume_target(source, session_key, name, allow_all, include_unnamed)
        if isinstance(resolved, str):
            return resolved
        target_id, name = resolved
        # A local conversation moves onto this lane from its current head, as /handoff carries it: a
        # title naming its first segment (a local /new moved on) would strand the live one (#143286).
        from gateway.session_route_recovery import conversation_head, follow_hand_off
        authority, local_owner, head = await conversation_head(self, target_id)
        if local_owner is not None:
            target_id = head
        denied = await self._resume_access_denied_reply(source, target_id, name, allow_all, allow_cross_room)
        if denied is not None:
            return denied
        current_entry = await self.async_session_store.get_or_create_session(source)
        if current_entry.session_id == target_id:
            return t("gateway.resume.already_on", name=name)
        conflict = await self._telegram_topic_switch_conflict(source, target_id)
        if conflict is not None:
            return conflict
        from gateway.session_compression_pause import is_paused
        if is_paused(current_entry):
            from gateway.slash_commands_session_recovery import resume_paused
            from gateway.session_compression_pause import pause_notice, settle_pause
            new_entry = await settle_pause(resume_paused(self, source, current_entry, target_id, authority, local_owner))
            if new_entry is None:
                return "Recovery failed. " + pause_notice()
            return await self._resume_reply(store, source, new_entry, target_id, name, allow_cross_room, current_entry, 0)
        self._release_running_agent_state(session_key)
        with self._telegram_topic_publication(source):
            new_entry = await self.async_session_store.switch_session(
                session_key, target_id, preserve_prompt_pin=False,
            )
            if not new_entry:
                return t("gateway.resume.switch_failed")
            try:
                await self._follow_telegram_topic_switch(source, new_entry, reason="resume-command",
                                                         departed=current_entry)
            except TopicLinkedElsewhere as refused:  # bound elsewhere since the check: route put back
                return str(refused)
        # /resume also leaves the paused chat's queued messages on the departed conversation.
        # Count only after the route switched, as /new does, so fresh admissions use the new route.
        left_count = await paused_followers(self, current_entry.session_id)
        if local_owner is not None and authority is not None:  # a Desktop still viewing it follows it
            follow_hand_off(authority, source, session_key, authority.logical_owner(target_id), local_owner)
        # Conversation boundary: all conversation-scoped state + security state in one funnel call.
        # Conversation boundary: clear ALL conversation-scoped per-session state (model/reasoning overrides
        # #10702, one-turn restores, model notes, last-resolved cache #58403, /queue overflow) + security
        # state in one funnel call. See _CONVERSATION_SCOPED_STATE in gateway/run.py.
        self._clear_conversation_scope(session_key, reason="resume")
        from agent.shell_hooks import cancel_session
        # Its async_rewake hooks stop waiting, as on the CLI (off-loop: signalling walks the process tree).
        await asyncio.to_thread(cancel_session, (current_entry.session_id,))
        # switch_session keeps the route's persisted /model pin (a re-pin is not a boundary,
        # #119864); /resume IS one, and the funnel above clears only in-memory state — without this
        # the next turn's _rehydrate_session_model_override resurrects the pin it just cleared.
        await self.async_session_store.set_model_override(session_key, None)
        # Evict so the next turn rebuilds with the right session_id — the cached AIAgent's memory
        # provider cached _session_id at initialize() and would keep writing to the wrong session.
        self._evict_cached_agent(session_key)
        return await self._resume_reply(store, source, new_entry, target_id, name, allow_cross_room, current_entry, left_count)

    async def _resume_reply(self, store, source, new_entry, target_id, name, allow_cross_room, current_entry, left_count):
        title = await store.aio.sessions.get_title(target_id) or name
        await self._rename_telegram_topic_after_switch(source, new_entry, title)
        left_notice = (t("gateway.reset.paused_left", count=left_count,
                         session_id=current_entry.session_id, discard=discard_command_for(source))
                       if left_count else "")
        try:
            history = await self.async_session_store.load_transcript(target_id)
        except TranscriptReadError:
            # The resume itself succeeded; only the count is missing — say so rather than "empty".
            return t("gateway.resume.resumed_no_count", title=title) + "\n" + history_unreadable() + left_notice
        msg_count = len([m for m in history if m.get("role") == "user"]) if history else 0
        if source.platform == Platform.MATRIX and allow_cross_room:
            msg_part = t("gateway.resume.msg_count_one" if msg_count == 1 else "gateway.resume.msg_count_other",
                         count=msg_count) if msg_count else ""
            return t("gateway.resume.matrix_cross_room_success", title=title,
                     room=source.chat_name or source.chat_id, msg_part=msg_part) + left_notice
        if not msg_count:
            return t("gateway.resume.resumed_no_count", title=title) + left_notice
        if msg_count == 1:
            return t("gateway.resume.resumed_one", title=title, count=msg_count) + left_notice
        return t("gateway.resume.resumed_many", title=title, count=msg_count) + left_notice

    async def _resume_listing_reply(self, source, session_key: str, allow_all: bool, include_unnamed: bool,
                                    search_query: str | None) -> str:
        """The numbered ``/resume`` listing (Matrix rooms name each row's room when widened)."""
        from hermes_cli.session_listing import format_gateway_session_listing
        rows, cross_origin, scope_notice = await self._resume_listing_rows(
            source, session_key, allow_all, include_unnamed, search_query)
        if source.platform == Platform.MATRIX:
            if not rows and not (allow_all or include_unnamed or search_query):
                return t("gateway.resume.matrix_no_named_sessions")
            if cross_origin:
                for row in rows:
                    if origin := self._gateway_session_origin_for_id(str(row.get("id") or "")):
                        row["title"] = f"{row.get('title') or '—'} — {origin.chat_name or origin.chat_id}"
        if search_query:
            title = t("gateway.sessions.title_matching", query=search_query)
        else:
            title = t("gateway.sessions.title_all" if include_unnamed else "gateway.sessions.title_named")
        words = " ".join(word for word, on in (("all", allow_all), ("full", include_unnamed)) if on)
        return format_gateway_session_listing(
            rows, include_source=cross_origin, title=title, notice=scope_notice,
            resume_command=None if search_query else f"/resume {words}".rstrip())

    # ----------------------------------------------------------------------- /branch

    async def _handle_branch_command(self, event: MessageEvent) -> str:
        """Handle /branch [--here] [name] — fork the current session into an independent copy.

        Thread-capable platforms (Discord/Telegram/Slack/Matrix) open a NEW sibling thread bound
        to the clone and leave this chat on the original session; ``--here`` (and every platform
        without threads) switches the current chat onto the clone instead (#66023).
        """
        import json as _json
        import uuid as _uuid
        from datetime import datetime as _dt

        from persistence.conversation.sessions import NewSession, SessionLineageKind

        if (store := self.persistence) is None:
            return self._session_db_unavailable_reply()
        source = event.source
        session_key = self._session_key_for_source(source)
        current_entry = await self.async_session_store.get_or_create_session(source)
        try:
            history = await self.async_session_store.load_transcript(current_entry.session_id)
        except TranscriptReadError:
            return history_unreadable()
        if not history:
            return t("gateway.branch.no_conversation")
        new_session_id = f"{_dt.now().strftime('%Y%m%d_%H%M%S')}_{_uuid.uuid4().hex[:6]}"
        stay_here, branch_title = parse_branch_args(event.get_command_args())
        if not branch_title:
            current_title = await store.aio.sessions.get_title(current_entry.session_id)
            branch_title = await store.aio.sessions.next_title_in_lineage(current_title or "branch")
        parent_session_id = current_entry.session_id
        # The thread is created BEFORE the clone so a failed create never orphans a branch row;
        # ``None`` = branch in place (--here, no threads here, or the adapter could not open one).
        dest_source = None if stay_here else await self._branch_open_thread(source, branch_title)
        in_place = dest_source is None
        if in_place:
            dest_source = source
        dest_key = session_key if in_place else self._session_key_for_source(dest_source)
        # Full origin (same shape as the reset path in gateway/session.py); the live entry's origin
        # may hold richer metadata than the triggering event's source (#82633). A thread branch
        # is routed by the NEW thread, so its origin is the destination.
        _branch_origin = None
        with contextlib.suppress(Exception):
            _origin = (current_entry.origin or source) if in_place else dest_source
            _branch_origin = _json.loads(_json.dumps(_origin.to_dict()))
        # ``_branched_from`` keeps the branch visible in /resume after the parent is
        # reopened and re-ended. ALL routing columns go in at CREATE time: a crash before
        # switch_session() records the peer would otherwise leave the branch unroutable.
        # The child sends the parent's exact system prompt: a row without one makes the branch's
        # first turn rebuild (re-probing the workspace) and forfeits the warm cache the copied
        # transcript buys.
        try:
            parent = await store.aio.sessions.get(parent_session_id)
            await store.aio.sessions.create(NewSession(
                session_id=new_session_id,
                source=source.platform.value if source.platform else "gateway",
                model=(self.config.get("model", {}) or {}).get("default") if isinstance(self.config, dict) else None,
                parent_session_id=parent_session_id, lineage_kind=SessionLineageKind.BRANCH,
                user_id=dest_source.user_id, session_key=dest_key, chat_id=dest_source.chat_id,
                chat_type=dest_source.chat_type, thread_id=dest_source.thread_id, origin=_branch_origin,
                display_name=current_entry.display_name, system_prompt=(parent.system_prompt if parent else None) or None))
        except Exception as e:
            logger.error("Failed to create branch session: %s", e)
            return t("gateway.branch.create_failed", error=e)

        # Chunked transactions; best-effort — a failed copy still yields a usable (partial) branch.
        with contextlib.suppress(Exception):
            # Copy conversation history to the new session in bounded-chunk transactions (see #23254): one
            # txn per row was the removed write-amplification pattern, and a history can be hundreds of
            # rows.
            from session_rules.recovery import without_projected_orphans
            await store.aio.messages.append_batch(
                new_session_id, [_branch_message(msg) for msg in without_projected_orphans(history)], chunk_rows=500)
        with contextlib.suppress(Exception):
            await store.aio.sessions.set_title(new_session_id, branch_title)
        if not in_place:
            # Materialize the thread's own entry, then point IT at the clone; ``session_key`` (this
            # chat) is never touched, so the original conversation stays live here.
            await self.async_session_store.get_or_create_session(dest_source)
        with self._telegram_topic_publication(dest_source):
            new_entry = await self.async_session_store.switch_session(dest_key, new_session_id)
            try:
                if new_entry and in_place:
                    await self._follow_telegram_topic_switch(dest_source, new_entry, reason="branch-command",
                                                             departed=current_entry)
            except TopicLinkedElsewhere as refused:  # bound elsewhere since the switch: route put back
                return str(refused)
        if not new_entry:
            return t("gateway.branch.switch_failed")
        # A branch continues this conversation, so a preapproved-only chat stays one (in place or in the
        # new thread); the boundary clear below would otherwise drop it with the rest of the session state.
        carried = preapproved.held(session_key)
        self._clear_session_boundary_security_state(dest_key)
        preapproved.resume(dest_key, carried)
        self._evict_cached_agent(dest_key)
        if in_place:
            from agent.shell_hooks import cancel_session
            await asyncio.to_thread(cancel_session, (parent_session_id,))  # this chat left it: its hooks stop
            await self._rename_telegram_topic_after_switch(dest_source, new_entry, branch_title)
        msg_count = len([m for m in history if m.get("role") == "user"])
        if in_place:
            key = "gateway.branch.branched_one" if msg_count == 1 else "gateway.branch.branched_many"
            reply = t(key, title=branch_title, count=msg_count, parent=parent_session_id, new=new_session_id)
            if not stay_here and source.platform in BRANCH_THREAD_PLATFORMS:
                reply += "\n" + t("gateway.branch.thread_fallback")
            return reply
        key = "gateway.branch.branched_thread_one" if msg_count == 1 else "gateway.branch.branched_thread_many"
        return t(key, title=branch_title, count=msg_count, parent=parent_session_id, new=new_session_id,
                 thread=format_thread_ref(source.platform, dest_source.thread_id))

    async def _branch_open_thread(self, source: SessionSource, title: str) -> Optional[SessionSource]:
        """Open the sibling thread a plain ``/branch`` clones into; the destination source, or
        None when this chat cannot host one (in-place fallback)."""
        parent_id = branch_thread_parent(source)
        adapter = self._delivery_adapter_for(source) if parent_id else None
        if adapter is None:
            return None
        try:
            thread_id = await adapter.create_handoff_thread(parent_id, title)
        except Exception:
            logger.warning("Branch: create_handoff_thread failed on %s; branching in place",
                           source.platform.value, exc_info=True)
            return None
        if not thread_id:
            return None
        # Discord only answers un-mentioned follow-ups in threads it has participated in.
        threads = getattr(adapter, "_threads", None)
        if threads is not None:
            await threads.mark_async(str(thread_id))
        return branch_dest_source(source, parent_id=parent_id, thread_id=str(thread_id), title=title)
