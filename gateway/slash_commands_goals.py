"""Autonomy-loop gateway commands: /goal, /loop, /refine, /review.
Bound onto ``GatewayRunner`` through ``GatewaySlashCommandsMixin``."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from agent.i18n import t
from gateway.platforms.event import MessageEvent, MessageType
from gateway.slash_access import admin_only_reply, policy_for_runner_source

# Log-record parity with gateway/run.py and the origin module.
logger = logging.getLogger("gateway.run")


def _quiet_bool(fn) -> bool:
    try:
        return bool(fn())
    except Exception:
        return False


def _mgr_call(prefix: str, fn, *args, errors=(RuntimeError, ValueError)):
    """``(result, None)`` from ``fn(*args)``, or ``(None, "<prefix>: <exc>")`` on a manager error."""
    try:
        return fn(*args), None
    except errors as exc:
        return None, f"{prefix}: {exc}"


class GatewayGoalCommandsMixin:
    """Autonomy-loop gateway commands: /goal, /loop, /refine, /review."""

    async def _handle_goal_command(self, event: MessageEvent) -> str:
        from hermes_cli.goal_command import dispatch_goal_command, is_subgoal_form
        from hermes_cli.goals import last_user_message_from_db

        # The access gate admitted /goal; its criteria forms also need their own ``goal-add`` permission.
        if (event.source is not None and is_subgoal_form(event.get_command_args() or "")
                and (denied := self._check_slash_access(event.source, "goal-add"))):
            return denied

        mgr, _session_entry = await self._get_goal_manager_for_event(event)
        if mgr is None:
            return t("gateway.goal.unavailable")

        def authorize_gate():
            # A local session's owner is its admin: slash.exec admitted this command only after
            # authorize_local_source and the session:control capability (T7). Messaging stays
            # explicit-admin-only.
            from gateway.session_local import authorize_local_source
            if event.source is not None and authorize_local_source(self, event.source) is True:
                return None
            if not self._resume_caller_is_admin(event.source):
                return t("gateway.goal.gate_add_admin_only")
            return None

        def dispatch():
            return dispatch_goal_command(
                mgr, event.get_command_args() or "", authorize_gate=authorize_gate,
                render=lambda key, default, **values: t(key, **values),
                last_user_message=last_user_message_from_db(getattr(mgr, "session_id", None)),
            )

        # Drafting resolves profile-scoped credentials. Keep ContextVars across the
        # executor hop; manager I/O must also stay off the messaging event loop.
        result = await self._run_in_executor_with_context(dispatch)
        if result.clear_pending:
            self._clear_goal_continuations(event, result.clear_pending)
        if result.prompt:
            self._enqueue_goal_turn(event, result.prompt, label="command enqueue", kickoff=result.kickoff, state=mgr.state)
        return result.output

    def _clear_goal_continuations(self, event: MessageEvent, verb: str) -> None:
        try:
            adapter, quick_key = self._adapter_and_key_for(event)
            if adapter and quick_key:
                self._clear_goal_pending_continuations(quick_key, adapter)
        except Exception as exc:
            logger.debug("goal %s: pending continuation cleanup failed: %s", verb, exc)

    def _enqueue_goal_turn(
        self, event: MessageEvent, text: str, *, label: str, kickoff: bool, state=None
    ) -> None:
        """Enqueue *text* as the next turn through the adapter FIFO (the post-turn judge's path).

        A kickoff keeps the triggering message id / channel prompt / bound skills; a resume
        continuation carries none. Best-effort: failures only logged. A local ``slash.exec`` returns
        the turn to the client as its ``send`` directive instead (the client submits it with its own
        input id).
        """
        from gateway.session_command_sink import active_sink
        if (sink := active_sink()) is not None:
            sink.prompt = text
            if not kickoff:  # the resume as the user typed it (``/goal continue 30``)
                from hermes_cli.goal_command import resume_token
                sink.goal_resume = resume_token(state, text)
                sink.display = f"/goal {(event.get_command_args() or '').strip() or 'resume'}"
            return
        try:
            adapter, quick_key = self._adapter_and_key_for(event)
            if text and adapter and quick_key:
                # A kickoff keeps the files the /goal was sent with (a photo caption), as /queue does.
                media = kickoff and bool(event.media_urls)
                turn = MessageEvent(
                    text=text,
                    message_type=event.message_type if media else MessageType.TEXT,
                    source=event.source,
                    message_id=event.message_id if kickoff else None,
                    edit_revision=event.edit_revision if kickoff else None,  # an edited /goal: own admission id
                    channel_prompt=event.channel_prompt if kickoff else None,
                    auto_skill=event.auto_skill if kickoff else None,
                    attachment_note=event.attachment_note if kickoff else None,
                    inherit_channel_pin=not kickoff,
                    media_urls=list(event.media_urls) if media else [],
                    media_types=list(event.media_types) if media else [],
                    media_text_inlined=list(event.media_text_inlined) if media else [],
                    media_filenames=list(event.media_filenames) if media else [],
                )
                if kickoff:
                    turn.absorb_reply_context(event)
                    turn.media_origin = dict(event.media_origin)
                self._enqueue_fifo(quick_key, turn, adapter)
        except Exception as exc:
            logger.debug("goal %s failed: %s", label, exc)

    async def _command_agent_text(self, event: MessageEvent, quick_key, args: str, *, native_images: bool,
                                  native_media: bool = False):
        """The text a command's own agent (/review's reviewer, /refine's fork) reads for ``args`` plus the
        files the command carried: ``(text, images, carried, refusal)``. A local session's ``@`` references
        are expanded inline in its workspace, as its turns are (the fork has no file tools to read a path).
        Images go to ``images`` when the agent takes them natively, else, like audio and video, ride the
        text as the agent-readable path notes a text-mode turn gets (``steer_media_text``). ``carried``:
        the text holds content beyond ``args`` (media or expanded references). ``native_media`` (/refine,
        whose fork has no vision or transcription tools): every image, audio file and video goes to
        ``images`` as ``(path, mime)`` pairs for native parts; only other files become path notes."""
        media = list(zip(event.media_urls or [], (str(m or "").lower() for m in event.media_types or [])))
        if native_media:
            images = [(url, mime) for url, mime in media if mime.split("/", 1)[0] in ("image", "audio", "video")]
            native = {url for url, _m in images}
        else:
            images = [url for url, mime in media if native_images and mime.startswith("image/")]
            native = set(images)
        noted = [(url, mime) for url, mime in media if url not in native]
        text = args
        from gateway.config import Platform
        if "@" in args and getattr(event.source, "platform", None) == Platform.LOCAL:
            from gateway.session_context_refs import inbound_references
            text, refusal = await inbound_references(self, event.source, quick_key, args)
            if refusal is not None:
                return args, [], False, refusal
        if noted:
            from gateway.session_busy_controls import steer_media_text
            text = steer_media_text(text, [url for url, _m in noted], [mime for _u, mime in noted])
        from gateway.inbound_reply_context import with_reply_target
        return with_reply_target(event, text, isolated=True), images, bool(media) or text != args, None

    @staticmethod
    def _mark_attachments_used(carried: bool) -> None:
        """Tell a local ``slash.exec`` that the command's agent took what it carried (``attachments_used``)."""
        from gateway.session_command_sink import active_sink
        if carried and (sink := active_sink()) is not None:
            sink.attachments_used = True

    def _idle_cached_agent_or_error(self, event: MessageEvent, verb: str):
        """``(session_key, cached_agent, None)`` for /refine and /review, or ``(_, _, error_text)``:
        both need a cached agent from a completed turn and refuse while a run is in flight.
        ``verb`` is the command name (``refine`` / ``review``) and selects ``gateway.<verb>.*`` copy."""
        quick_key = self._session_key_for_source(event.source) if event.source else None
        if not quick_key:
            return None, None, t(f"gateway.{verb}.unavailable")
        if quick_key in self._running_agents:
            return quick_key, None, t("gateway.shared.agent_running_retry_later", command=verb)
        agent = self._cached_agent_for(quick_key)
        if agent is None:
            return quick_key, None, t(f"gateway.{verb}.nothing_yet")
        return quick_key, agent, None

    async def _handle_refine_command(self, event: MessageEvent) -> str:
        """Handle /refine — run the memory/skill review fork on demand, in a daemon thread against a
        snapshot of the cached AIAgent's conversation (live session and prompt cache untouched)."""
        args = (event.get_command_args() or "").strip()
        quick_key, agent, error = self._idle_cached_agent_or_error(event, "refine")
        snapshot = list(getattr(agent, "_session_messages", None) or [])
        session_id = None
        # The fork has no vision/transcription tools: images, audio and video ride its request natively,
        # and a route that cannot take them refuses before anything starts (the files stay attached).
        focus, evidence, carried, refusal = await self._command_agent_text(
            event, quick_key, args, native_images=False, native_media=True)
        if refusal is not None:
            return refusal
        from agent.background_review import prepare_review_media
        if not snapshot and quick_key and quick_key not in self._running_agents:
            # A local session's conversation is its stored transcript, not the cached agent: /moa
            # (and its settle) drop that agent, so /refine reads the session itself (T7).
            from gateway.session_refine import refine_local_session
            local = await refine_local_session(self, event.source, args, focus_text=focus, media=evidence,
                                               on_start=lambda: self._mark_attachments_used(carried))
            if local is not None:
                return local
            # A released cached agent (idle TTL, pressure, /moa), or one holding no messages, is not
            # an empty conversation: refine the stored transcript.
            from gateway.session_cold_review import stored_transcript
            from gateway.session_transcript import TranscriptReadError
            from gateway.slash_commands_status import history_unreadable
            try:
                session_id, snapshot = await stored_transcript(self, quick_key)
            except TranscriptReadError:
                return history_unreadable()
            error = None if snapshot else error
        if error:
            return error
        if not snapshot:
            return t("gateway.refine.empty")
        try:
            if agent is None:
                from gateway.session_cold_review import start_cold_refine
                await start_cold_refine(self, event.source, quick_key, session_id, snapshot, focus, media=evidence)
                from tools.context import host_feature_enabled
                self._mark_attachments_used(carried and host_feature_enabled("background_review"))
            else:
                if evidence:  # every part built before the reply says the files were used
                    evidence = await asyncio.to_thread(prepare_review_media, agent, evidence)
                running = getattr(agent, "_background_review_run", None)
                agent._spawn_background_review(
                    messages_snapshot=snapshot, review_memory=True,
                    review_skills="skill_manage" in getattr(agent, "valid_tool_names", set()), focus=focus or None,
                    explicit=True, **({"media": evidence} if evidence else {}),
                )
                # A review already in flight is joined, not restarted: this focus reached no agent.
                self._mark_attachments_used(carried and getattr(agent, "_background_review_run", None) is not running)
        except Exception as exc:  # ReviewMediaUnsupported names the route and the refused kinds
            return t("gateway.refine.start_failed", error=exc)
        tail = t("gateway.refine.focus_suffix", focus=args) if args else ""
        return t("gateway.refine.started", focus_suffix=tail)

    async def _handle_review_command(self, event: MessageEvent) -> str:
        """Handle /review — spawn an independent reviewer subagent. The approval session-key
        contextvar is only bound during agent turns, so bind it explicitly here or the completion
        event carries no gateway route and never re-enters this chat."""
        args = (event.get_command_args() or "").strip()
        quick_key, agent, error = self._idle_cached_agent_or_error(event, "review")
        snapshot = list(getattr(agent, "_session_messages", None) or [])
        cold_session_id = None
        if agent is None and quick_key and quick_key not in self._running_agents:
            # The cached agent was evicted (idle TTL, pressure, /moa): review the stored transcript.
            from gateway.session_cold_review import cold_review_history
            from gateway.session_transcript import TranscriptReadError
            from gateway.slash_commands_status import history_unreadable
            try:
                cold_session_id, snapshot = await cold_review_history(self, event.source)
            except TranscriptReadError:
                return history_unreadable()
            error = None
        if error:
            return error
        # Images go to the reviewer natively (delegate_task ``images``); audio/video as path notes.
        instructions, images, carried, refusal = await self._command_agent_text(
            event, quick_key, args, native_images=True)
        if refusal is not None:
            return refusal
        from approval.context import reset_current_session_key, set_current_session_key

        def _dispatch():
            from agent.review_engine import start_review
            from gateway.session_cold_review import cold_review_parent
            # Whoever sent /review, never the cached agent's user: in a shared thread that is the last speaker.
            sender = getattr(event.source, "user_id", None) or ""
            token = set_current_session_key(quick_key)
            try:
                if cold_session_id is None:
                    return start_review(agent, snapshot, instructions, images=images, sender_id=sender)
                with cold_review_parent(self, event.source, quick_key, cold_session_id) as parent:
                    return start_review(parent, snapshot, instructions, images=images, sender_id=sender)
            finally:
                reset_current_session_key(token)

        try:
            # _run_in_executor_with_context, not a bare hop: the reviewer subagent is spawned from
            # the worker and inherits its context; a bare hop would run it under the launch home.
            result = await self._run_in_executor_with_context(_dispatch)
        except ValueError as exc:
            return str(exc)
        except Exception as exc:
            return t("gateway.review.start_failed", error=exc)
        self._mark_attachments_used(carried)
        from agent.review_engine import format_dispatch_note
        return format_dispatch_note(result, args)

    def _loop_resume_denied(self, source: Any, state: Any) -> Optional[str]:
        """The refusal of ``/loop resume`` over a slash command somebody else set, else None. Its skill runs
        are judged by the member who set it (``_hm_skill_slash_denied``), so in a chat with an admin list only
        that member or an admin brings it back. A loop without a route was set by the operator, in the CLI."""
        if state is None or state.status == "cleared" or not state.prompt.lstrip().startswith("/"):
            return None
        policy = policy_for_runner_source(self, source)
        caller, setter = str(getattr(source, "user_id", None) or ""), (state.route or {}).get("user_id")
        if policy.bots_only or policy.is_admin(caller):
            return None
        # WhatsApp names one member by phone or by LID: ``same_principal`` knows both as the same account.
        if caller and setter and (caller == setter or (
                policy.same_principal is not None and policy.same_principal(caller, frozenset({setter})))):
            return None
        return admin_only_reply(policy, "loop resume")

    async def _handle_loop_command(self, event: MessageEvent) -> str:
        """Handle /loop — recurring in-session wakeups, via ``dispatch_loop_command`` (CLI mirror)."""
        try:
            from hermes_cli.loops import (
                LoopManager, dispatch_loop_command, goal_blocks_loop_tick, loop_takes_files)
        except Exception as exc:
            logger.debug("loops module unavailable: %s", exc)
            return t("gateway.loop.unavailable")

        # Warm the SessionDB cache off-loop: a cold cache drops the first /loop write while the
        # reply claims the loop was set (same class as the /goal false-ack fix).
        await self._warm_goals_session_db("loop manager")
        try:
            session_entry = await self.async_session_store.get_or_create_session(event.source)
        except Exception:
            session_entry = None
        sid = getattr(session_entry, "session_id", None) or ""
        if not sid:
            return t("gateway.loop.no_session")
        mgr = LoopManager(session_id=sid)
        args = (event.get_command_args() or "").strip()
        if args.lower() == "resume" and (denied := self._loop_resume_denied(event.source, mgr.state)) is not None:
            return denied

        # New loops capture the event's routing so the idle loop-wakeup watcher can inject ticks
        # here after a restart; best-effort, empty fields dropped. ``profile`` pins the wakeup to this
        # session's own bot under multiplex (the watcher must never fire it through the default bot).
        route: dict = {}
        try:
            src = event.source
            if src is not None:
                platform = getattr(src, "platform", "")
                route = {"platform": platform.value if hasattr(platform, "value") else str(platform or "")}
                for key in ("chat_id", "chat_type", "thread_id", "user_id", "user_name", "profile"):
                    route[key] = str(getattr(src, key, "") or "")
                route = {k: v for k, v in route.items() if v}
                if getattr(src, "is_bot", False) is True:
                    route["is_bot"] = "true"  # a slash-command tick runs with its setter's permissions
        except Exception:
            route = {}
        from hermes_cli.heartbeat import HeartbeatManager
        # Copied off the event loop (dispatch passes retained paths through): a chat's download is cleaned up
        # within a day, and the loop may run for longer.
        types = getattr(event, "media_types", None) or []
        files: list[tuple[str, str]] = [(url, types[i] if i < len(types) else "")
                                        for i, url in enumerate(getattr(event, "media_urls", None) or ())
                                        if event.media_origin.get(url) != "quoted"]  # not the replied-to photo
        in_executor = self._run_in_executor_with_context  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        if files and await in_executor(loop_takes_files, args):
            try:
                kept = await in_executor(mgr.keep_files, files)
                files = [(item["path"], item["mime"]) for item in kept]
            except (OSError, ValueError):
                logger.warning("/loop attachments could not be kept for %s", sid, exc_info=True)
                return "/loop: the attached files could not be read, so no loop was set. Send them again to retry."
        result = dispatch_loop_command(mgr, args, route=route,
                                       heartbeat=HeartbeatManager(session_id=sid), files=files)
        self._mark_attachments_used(bool(result.get("files_used")))
        quick_key = self._session_key_for_source(event.source) if event.source else None
        if quick_key and result.get("heartbeat") == "resume":
            self._register_heartbeat_watch(quick_key, event.source, sid)
        elif quick_key and result.get("heartbeat") in {"stop", "clear", "cancel", "off"}:
            self._unregister_heartbeat_watch(quick_key)
        output = result.get("output") or ""
        # Read-only: creating a /loop must not settle a due parked wait just to show this note — that
        # barrier is the goal's own wake to run.
        if result.get("created") and _quiet_bool(lambda: goal_blocks_loop_tick(mgr.session_id, settle=False)):
            output += t("gateway.loop.goal_defers_note")
        return output
