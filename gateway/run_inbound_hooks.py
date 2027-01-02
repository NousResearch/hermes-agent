"""Plugin and user extension points on the inbound pipeline (moved out of ``gateway/run_inbound.py``).

``pre_gateway_dispatch`` (before auth), ``post_gateway_admission`` (once per admitted inbound
message, #129958), ``pre_command`` / ``command:<name>`` hooks, user ``quick_commands`` and
plugin-registered slash commands. Bound onto ``GatewayRunner`` through ``GatewayInboundMixin``.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import inspect
import logging
import os
import signal
import subprocess
import sys
from typing import TYPE_CHECKING, Optional, Tuple

from agent.i18n import t
from gateway.platforms.event import MessageEvent
from gateway.run_compression_hold import detached_hygiene, hold_for_inflight_compression
from gateway.session import AsyncSessionStore, SessionSource, build_session_context
from gateway.session_claim_return import give_back_claim

if TYPE_CHECKING:
    from hermes_cli.commands import CommandDef

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.run")

# Seconds a ``type: exec`` quick command may run before its whole process tree is killed.
_EXEC_QUICK_COMMAND_TIMEOUT = 30


def _stop_exec_tree(proc: subprocess.Popen) -> None:
    """Kill an exec quick command's shell and everything it started.

    Killing only the shell leaves ``sleep 120 & wait``'s sleep running. ``kill_process_tree`` reaches
    descendants (``taskkill /T`` on Windows); on POSIX the group the shell led also catches members
    that already outlived it. Synchronous on purpose: a repeated cancel or a closing event loop
    (``asyncio.run`` cancels every task) cannot interrupt it. The reading thread reaps the shell."""
    if proc.poll() is None:
        from agent.deadline import kill_process_tree
        kill_process_tree(proc.pid)
    if sys.platform != "win32":
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)  # windows-footgun: ok — POSIX-only branch; start_new_session made pid the pgid


def _spawn_exec_shell(exec_cmd: str, cwd: Optional[str]) -> subprocess.Popen:
    """The command's shell, forked before this returns: sanitized env (the gateway process has every
    API key in os.environ), in its own process group so cleanup reaches what the shell starts
    (POSIX; Windows ignores it and _stop_exec_tree walks the tree with taskkill /T)."""
    from terminal_backends.local import build_subprocess_env
    return subprocess.Popen(  # noqa: S602 -- quick_commands are user-authored shell snippets from config, never model input
        exec_cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=build_subprocess_env(), cwd=cwd,
        start_new_session=True,  # detached-spawn: ok — awaited; the timeout/cancel path kills its group
    )


def _communicate_off_loop(proc: subprocess.Popen) -> asyncio.Future:
    """``proc.communicate()`` on a daemon thread, settled onto the running loop. Not the loop's
    executor, and bounded: a pipe a stray descendant still holds must hold neither the loop's
    shutdown nor the thread. The awaiting command times out first and kills the tree."""
    from agent.memory_provider import spawn_context_thread
    loop = asyncio.get_running_loop()
    done = loop.create_future()

    def _settle(result, error) -> None:
        if not done.done():
            done.set_exception(error) if error is not None else done.set_result(result)

    def _run() -> None:
        try:
            result, error = proc.communicate(timeout=_EXEC_QUICK_COMMAND_TIMEOUT + 5), None
        except Exception as exc:  # health: allow BLE001 -- handed to the awaiting command, never lost
            result, error = None, exc
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=5)  # reap the shell the timeout path killed
        with contextlib.suppress(RuntimeError):  # the loop closed first: nobody awaits the output
            loop.call_soon_threadsafe(_settle, result, error)

    spawn_context_thread(_run, name="exec-quick-command").start()
    return done


def _carry_replied_voice_answer(event, rewritten, new_text: str) -> None:
    """``dataclasses.replace`` drops the adapter's private typed-answer attribute, and without it a
    clarify reads the replied-to voice note's speech as the answer. Carry it: the plugin's rewritten
    text is the answer, or the typed text when the plugin returned the text unchanged."""
    attr = "_telegram_replied_voice_typed_text"  # read by _prepare_clarify_reply_text
    if (typed := getattr(event, attr, None)) is not None:
        setattr(rewritten, attr, typed if new_text == event.text else new_text.strip())
    if event.typed_text is not None and new_text != event.text:
        rewritten.typed_text = new_text.strip()


class GatewayInboundHooksMixin:
    """Hook, quick-command and plugin-command dispatch for ``GatewayInboundMixin``."""

    async_session_store: AsyncSessionStore

    async def _hm_post_admission_consume(
        self, event: MessageEvent, source: SessionSource, session_key: str
    ) -> tuple[bool, Optional[str]]:
        """``post_gateway_admission`` exactly once per inbound message: ``(consumed, reply)``.

        Never while an admitted row EXECUTES (first run or restart replay): the authority path
        already offered the message at ingress, before its commit, so a consumed message is never
        admitted and an admitted one is never offered twice."""
        from gateway.session_ingress import executing_admission
        if executing_admission.get():
            return False, None
        from gateway.run_inbound_consumer import run_post_admission_hook
        return await run_post_admission_hook(self, event, source, session_key)

    async def _hm_before_turn(
        self, event: MessageEvent, source: SessionSource, session_key: str, is_internal: bool,
        run_generation: int,
    ) -> tuple[bool, Optional[str]]:
        """The claimed slot's last gates before the turn starts: the post-admission consume (once
        per external message), then the in-flight compression hold. ``(True, reply)`` ends the
        message with ``reply``; ``(False, None)`` starts the turn."""
        if not is_internal:
            consumed, reply = await self._hm_post_admission_consume(event, source, session_key)
            if consumed:
                return True, reply
        # A live detached attempt can only defer this check to the freshly loaded history.
        job = detached_hygiene(self, session_key)
        if job is not None and job.marker.active():
            vars(event)["_pending_hygiene_holder"] = job
            return False, None
        if not await hold_for_inflight_compression(self, session_key, run_generation):
            return True, None
        return False, None

    async def _hm_pre_gateway_dispatch_hook(
        self, event: MessageEvent, source: SessionSource
    ) -> Optional[MessageEvent]:
        """Run the ``pre_gateway_dispatch`` plugin hook; None = drop, else the (maybe rewritten/routed) event.
        Results: ``{"action": "skip"}`` → drop; ``{"action": "rewrite", "text"}`` → replace ``event.text``;
        ``{"action": "route", "thread_id", ...}`` → override ``event.source.thread_id`` (and optionally
        ``event.text``) without touching authorization fields (``platform``, ``chat_id``, ``chat_type``,
        ``user_id``, ``profile``); ``allow``/None → normal dispatch. On the messaging path it runs BEFORE auth
        so plugins can handle unauthorized senders; on the producer path (webhook/relay, ``admit_producer``)
        it runs AFTER the delivery's authorization, which preparing its payload performs, so it never sees a
        refused sender.

        Once per inbound message, at ingress (here, or ``admit_producer`` for webhook/relay), never
        while an admitted row EXECUTES: a messaging turn already passed it before its commit, and a
        local CLI/TUI/Desktop turn never fired it on main, so a skip must not drop committed input."""
        from gateway.session_ingress import executing_admission
        if executing_admission.get():
            return event
        try:
            from hermes_cli.lifecycle import ainvoke_hook as _ainvoke_hook
            _hook_results = await _ainvoke_hook(
                "pre_gateway_dispatch", event=event, gateway=self,
                # getattr: bare-runner tests build GatewayRunner via object.__new__ without __init__.
                session_store=getattr(self, "session_store", None),
            )
        except Exception as _hook_exc:  # health: allow BLE001 -- moved unchanged from run_inbound.py (main has the same handler): a plugin hook must never stop dispatch
            logger.warning("pre_gateway_dispatch invocation failed: %s", _hook_exc)
            _hook_results = []

        for _result in _hook_results:
            if not isinstance(_result, dict):
                continue
            _action = _result.get("action")
            if _action == "skip":
                logger.info(
                    "pre_gateway_dispatch skip: reason=%s platform=%s chat=%s",
                    _result.get("reason"), source.platform.value if source.platform else "unknown",
                    source.chat_id or "unknown",
                )
                return None
            if _action == "rewrite":
                _new_text = _result.get("text")
                if isinstance(_new_text, str):
                    from gateway.session_ingress_context import carry_callback
                    if getattr(event, '_busy_observed', False):
                        # Its observer closes the hooks using this exact event. Replacing it loses
                        # the process-local admission handle assigned after this hook returns.
                        _carry_replied_voice_answer(event, event, _new_text)
                        event.text = _new_text
                    else:
                        rewritten = dataclasses.replace(event, text=_new_text)
                        carry_callback(event, rewritten)
                        rewritten._rewritten_from = event  # accept_interrupt reaches the adapter's event
                        _carry_replied_voice_answer(event, rewritten, _new_text)
                        event = rewritten
                break
            if _action == "route":
                _raw_thread_id = _result.get("thread_id")
                if not isinstance(_raw_thread_id, str) or not _raw_thread_id.strip():
                    logger.debug(
                        "pre_gateway_dispatch route ignored: invalid thread_id=%r", _raw_thread_id
                    )
                    continue
                _thread_id = _raw_thread_id.strip()
                _new_source = dataclasses.replace(event.source, thread_id=_thread_id)
                _new_text = _result.get("text")
                _has_text = isinstance(_new_text, str)
                if getattr(event, "_busy_observed", False):
                    event.source = _new_source
                    if _has_text:
                        _carry_replied_voice_answer(event, event, _new_text)
                        event.text = _new_text
                else:
                    from gateway.session_ingress_context import carry_callback
                    _updates: dict = {"source": _new_source}
                    if _has_text:
                        _updates["text"] = _new_text
                    routed = dataclasses.replace(event, **_updates)
                    carry_callback(event, routed)
                    routed._rewritten_from = event  # ty: ignore[missing-attribute] -- matches rewrite branch dynamic back-pointer
                    if _has_text:
                        _carry_replied_voice_answer(event, routed, _new_text)
                    event = routed
                break
            if _action == "allow":
                break
        return event

    def _hm_quick_commands(self) -> dict:
        """User-defined ``quick_commands`` mapping from config (empty dict when unset/malformed)."""
        cfg = self.config
        qc = (cfg.get("quick_commands") if isinstance(cfg, dict) else getattr(cfg, "quick_commands", None)) or {}
        return qc if isinstance(qc, dict) else {}

    def _hm_quick_command(self, command: Optional[str]) -> tuple[Optional[str], Optional[dict]]:
        """The quick command typed as *command* → ``(registered name, entry)``; ``(command, None)``
        when none. The exact spelling wins, so ``/report_now`` never runs a sibling ``report-now``."""
        from hermes_cli.commands import registered_command_key
        quick = self._hm_quick_commands()
        key = registered_command_key(quick, command) if command else None
        return (key, quick[key]) if key is not None else (command, None)

    def _hm_canonical_command(self, command: Optional[str]) -> tuple[Optional[CommandDef], Optional[str]]:
        """The command that runs for typed *command* → ``(built-in or None, registered name)``, so dispatch,
        hook names and access checks don't depend on an alias or a ``_``/``-`` spelling. Dispatch's
        precedence: built-in, quick command, plugin command; any other name is returned unchanged. A
        CLI-only built-in is returned as well: ``is_gateway_known_command`` tells whether the gateway runs it."""
        from hermes_cli.commands import resolve_command
        if not command:
            return None, command
        if (definition := resolve_command(command)) is not None:
            return definition, definition.name
        name, quick = self._hm_quick_command(command)
        return None, name if quick is not None else self._hm_registered_plugin_name(command)

    @staticmethod
    def _hm_expand_alias_quick_command(event: MessageEvent, qcmd: dict) -> Optional[str]:
        """Rewrite ``event.text`` to an alias quick command's target; returns the new command name."""
        target = (qcmd.get("target") or "").strip()
        if not target:
            return None
        target = target if target.startswith("/") else f"/{target}"
        event.text = f"{target} {event.get_command_args().strip()}".strip()
        target_command = target.lstrip("/")
        return target_command.split()[0] if target_command else target_command

    async def _hm_command_hooks(
        self, event: MessageEvent, source: SessionSource, _quick_key: str, command: str, canonical: str
    ) -> tuple[bool, Optional[str], Optional[str]]:
        """Fire ``pre_command`` (observer) and ``command:<canonical>`` (interceptor) hooks →
        ``(handled, result, new_command)`` (``new_command`` set when a handler rewrote the command).
        The running-agent path deliberately does NOT fire these — a slow or hostile plugin must not
        interfere with the operator's escape hatches for a live agent."""
        raw_args = event.get_command_args().strip()
        platform = source.platform.value if source.platform else ""
        try:
            from hermes_cli.plugins import fire_pre_command_hook
            fire_pre_command_hook(
                surface="gateway", command=str(canonical), alias_used=str(command),
                args_raw=raw_args, session_key=_quick_key, platform=platform,
            )
        except Exception as _pre_cmd_err:
            logger.debug("pre_command hook dispatch failed (non-fatal): %s", _pre_cmd_err, exc_info=True)

        # Handlers may return ``{"decision": "deny" | "handled" | "rewrite", ...}`` to intercept
        # dispatch; handlers returning nothing behave as plain observers.
        hook_ctx = {
            "platform": platform, "user_id": source.user_id, "command": canonical,
            "raw_command": command, "args": raw_args, "raw_args": raw_args,
        }
        try:
            hook_results = await self.hooks.emit_collect(f"command:{canonical}", hook_ctx)
        except Exception as _hook_err:
            logger.debug("command:%s hook dispatch failed (non-fatal): %s", canonical, _hook_err, exc_info=True)
            hook_results = []

        for hook_result in hook_results:
            if not isinstance(hook_result, dict):
                continue
            decision = str(hook_result.get("decision", "")).strip().lower()
            message = hook_result.get("message")
            message = message if isinstance(message, str) and message else None
            if decision == "deny":
                return True, message or t("gateway.hooks.command_blocked", command=command), None
            if decision == "handled":
                return True, message, None
            if decision == "rewrite":
                new_command = str(hook_result.get("command_name", "")).strip().lstrip("/")
                if new_command:
                    event.text = f"/{new_command} {str(hook_result.get('raw_args', '')).strip()}".strip()
                    return False, None, event.get_command()
        return False, None, None

    def _hm_quick_commands_home(self) -> Optional[str]:
        """The home whose ``config.yaml`` names :meth:`_hm_quick_commands`: the default profile's for a
        multiplexing gateway, whichever profile's process started it
        (``load_gateway_config_for_runner``); None for this process's own."""
        if not getattr(getattr(self, "config", None), "multiplex_profiles", False):
            return None
        from hermes_constants import get_default_hermes_root
        return str(get_default_hermes_root())

    async def _hm_run_exec_quick_command(
        self, command: str, exec_cmd: str, cwd: Optional[str] = None, *, home: Optional[str] = None,
    ) -> str:
        """Run a ``type: exec`` quick command as a host shell of the gateway process: sanitized env
        (the gateway process has every API key in os.environ), redacted output, its process tree
        killed after 30 s or when the awaiting task is cancelled (gateway shutdown).
        ``cwd`` is a local session's folder; None keeps the gateway's own (messaging).
        ``home`` is the home whose config names the command; None is the one bound for the caller."""
        from hermes_cli.profiles_run_elsewhere import run_elsewhere_refusal
        if refused := run_elsewhere_refusal(home):  # asked per command: this gateway may predate the marker
            return refused
        proc = None
        try:
            # Spawned synchronously, not through asyncio: its shell runs before asyncio's spawn
            # returns, and a cancel there (or a loop shutdown, which cancels the spawn's own task)
            # killed the shell alone. With no await between the fork and ``proc``, any cancel finds it.
            proc = _spawn_exec_shell(exec_cmd, cwd)
            stdout, stderr = await asyncio.wait_for(_communicate_off_loop(proc), timeout=_EXEC_QUICK_COMMAND_TIMEOUT)
            output = (stdout or stderr).decode().strip()
            if output:
                from agent.redact import redact_sensitive_text
                output = redact_sensitive_text(output)
            return output or t("gateway.quick_command.no_output")
        except (TimeoutError, asyncio.CancelledError) as stopped:
            # One cleanup for both, with no await: a cancelled await must not leave the command
            # running either, however often it is cancelled and whether or not the loop lives on.
            if proc is not None:
                _stop_exec_tree(proc)
            if isinstance(stopped, asyncio.CancelledError):
                raise
            return t("gateway.quick_command.timed_out")
        except Exception as e:  # health: allow BLE001 -- moved unchanged from run_inbound.py (main has the same handler): an operator quick command's failure is its reply
            return t("gateway.quick_command.error", error=e)

    async def _hm_dispatch_quick_and_plugin_commands(
        self, event: MessageEvent, source: SessionSource, command: Optional[str]
    ) -> tuple[bool, Optional[str], Optional[str]]:
        """Drain gate, user-defined quick commands (exec/alias) and plugin slash commands →
        ``(handled, result, command)``; an alias quick command rewrites ``command``."""
        if self._draining and getattr(event, "_admitted_before_drain", False) is not True:
            await give_back_claim(event)
            return True, t("gateway.busy.drain_rejected_new_work", action=self._status_action_gerund()), command

        # User-defined quick commands (bypass agent loop, no LLM call)
        command, qcmd = self._hm_quick_command(command)
        if qcmd is not None:
            # Quick commands are slash capabilities too — and type:exec ones run a shell command in
            # the gateway process. They are never in the registry, so the early gate never fires for
            # them; apply the same admin/user policy to the raw typed name here.
            # The early gate above only fires for registry-known commands, so quick commands (never in the
            # registry) would otherwise reach this dispatch sink unchecked. (#44727)
            _denied = self._check_slash_access(source, command.lower())  # the allowlist is stored lowercase
            if _denied is not None:
                return True, _denied, command
            qtype = qcmd.get("type")
            if qtype == "exec":
                exec_cmd = qcmd.get("command", "")
                if not exec_cmd:
                    return True, t("gateway.quick_command.no_command", command=command), command
                reply = await self._hm_run_exec_quick_command(command, exec_cmd, home=self._hm_quick_commands_home())
                return True, reply, command
            if qtype != "alias":
                return True, t("gateway.quick_command.unsupported_type", command=command), command
            new_command = self._hm_expand_alias_quick_command(event, qcmd)
            if new_command is None:
                return True, t("gateway.quick_command.no_target", command=command), command
            command = new_command  # Fall through to normal command dispatch below

        if not command:
            return False, None, command
        return await self._hm_dispatch_plugin_command(event, source, command)

    def _hm_skill_slash_denied(self, event: MessageEvent, source: SessionSource, *keys: str) -> Optional[str]:
        """The slash-access refusal for the resolved ``/slug`` keys of a bundle or of every skill a message
        stacks, else None. Skill and bundle commands are never in the registry either, so the early gate
        never fires for them: under ``allow_admin_from`` a non-admin needs each one in
        ``user_allowed_commands``, in any ``-``/``_`` spelling (Telegram shows ``_``). Without an admin list
        nobody does, bots included."""
        from gateway.slash_access import admin_only_reply, policy_for_runner_source
        if event._operator_loop:
            return None
        policy = policy_for_runner_source(self, source)
        if policy.bots_only or policy.is_admin(source.user_id):
            return None
        for name in (key.lstrip("/") for key in keys):
            if name.lower().replace("_", "-") not in policy.listed_names:
                logger.info(
                    "Skill command /%s denied for %s:%s (not admin, not in user_allowed_commands)",
                    name, source.platform.value if source.platform else "?", source.user_id,
                )
                return admin_only_reply(policy, name)
        return None

    def _hm_bundle_slash_rewrite(
        self, event: MessageEvent, source: SessionSource, _quick_key: str, command: str
    ) -> tuple[bool, Optional[str]]:
        """Rewrite ``/<bundle>`` to the bundle invocation message → ``(handled, refusal)``.
        Skill bundles take precedence over individual skill commands (mirrors CLI dispatch)."""
        try:
            from agent.skill_bundles import (
                build_bundle_invocation_message, resolve_bundle_command_key
            )
            bundle_key = resolve_bundle_command_key(command)
            if bundle_key is None:
                return False, None
            if (denied := self._hm_skill_slash_denied(event, source, bundle_key)) is not None:
                return True, denied
            # Pass the platform explicitly: bundle skill loading bypasses get_skill_commands()'
            # scan-time disabled filter, and one gateway process serves several platforms, so
            # env-var platform resolution can't be trusted here.
            # Mirrors the stacked-skill gate (#58888).
            bundle_result = build_bundle_invocation_message(
                bundle_key, event.get_command_args().strip(), task_id=_quick_key,
                platform=source.platform.value if source.platform else None,
            )
            if not bundle_result:
                return False, None
            event.text, _loaded, missing = bundle_result
            if missing:
                logger.info("Bundle %s skipped missing skills: %s", bundle_key, ", ".join(missing))
            return True, None  # Fall through to normal message processing with bundle content
        except Exception as exc:
            logger.warning("Bundle dispatch failed: %s", exc, exc_info=True)
            return False, None

    async def _hm_busy_plugin_command(
        self, event: MessageEvent, source: SessionSource, command: Optional[str]
    ) -> tuple[bool, Optional[str]]:
        """A plugin command registered with ``busy_policy="dispatch"`` while the chat's turn runs →
        ``(handled, result)``: run now, never queued behind the turn or read as an interrupt. The owner
        of the typed name is resolved once with idle dispatch's precedence: a quick command first (it
        shadows a plugin command of the same name and never dispatches mid-turn), then
        :func:`registered_plugin_command`, whose registered name decides the policy and, in
        :meth:`_hm_dispatch_plugin_command`, the access gate. Any other input → ``(False, None)``."""
        from hermes_cli.plugins import plugin_command_runs_mid_turn, registered_plugin_command
        if not command or self._hm_quick_command(command)[1] is not None:
            return False, None
        registered = registered_plugin_command(command)
        if not plugin_command_runs_mid_turn(registered):
            return False, None
        handled, result, _command = await self._hm_dispatch_plugin_command(event, source, registered)
        return handled, result

    @staticmethod
    def _hm_registered_plugin_name(command: str) -> str:
        """The registered name of the plugin command typed as *command*, else *command* unchanged."""
        try:
            from hermes_cli.plugins import registered_plugin_command
            return registered_plugin_command(command) or command
        except Exception as e:  # health: allow BLE001 -- failed plugin discovery leaves every other command working, as at dispatch below
            logger.debug("Plugin command lookup failed: %s", e, exc_info=True)
            return command

    async def _hm_dispatch_plugin_command(
        self, event: MessageEvent, source: SessionSource, command: str
    ) -> tuple[bool, Optional[str], Optional[str]]:
        """Plugin-registered slash command *command* → ``(handled, result, command)``. No quick
        commands: a local session resolves those in its own profile before calling this."""
        # The exact registered name first, then `_`/`-` folding (Telegram's underscored autocomplete
        # form reaches a hyphen-registered plugin command).
        if command:
            try:
                from hermes_cli.plugins import get_plugin_command_handler, registered_plugin_command
                registered = registered_plugin_command(command)
                plugin_handler = get_plugin_command_handler(registered) if registered else None
                if plugin_handler:
                    # The early gate only knows exact names: gate the registered one `/my-tool` resolved to.
                    if (denied := self._check_slash_access(source, registered)) is not None:
                        return True, denied, command
                    return True, await self._hm_run_plugin_handler(plugin_handler, event, source), command
            except Exception as e:
                logger.warning("Plugin command dispatch failed: %s", e, exc_info=True)
        return False, None, command

    async def _hm_run_plugin_handler(
        self, plugin_handler, event: MessageEvent, source: SessionSource, session_entry=None, args=None
    ) -> Optional[str]:
        """Run a resolved plugin command handler for *source* → its reply text or None; raises what
        the handler raises (``gateway/session_commands.py`` resolves the exact registered name).
        *args* is the argument as typed (a local session's command); otherwise the message's
        command arguments, with the messaging dash repair of ``get_command_args``."""
        # The agent-turn path binds HERMES_SESSION_* via _set_session_env; this dispatch
        # sits before it, so a handler reading get_session_env() would see an empty or a
        # foreign (cron agent's os.environ) session (#108698). A local session's command
        # passes its live *session_entry* (key and id, as its turns bind them); a messaging
        # message has none yet, so session_key is derived from source. Sync handlers run on the
        # gateway pool (contextvars carried), never the loop thread: blocking I/O there starves
        # the liveness watchdog and the process exits 75 mid-handler (#105279).
        if session_entry is None and getattr(self, "session_store", None) is not None:
            # The chat's current session, if it has one (lookup only: a command never creates one), so
            # HERMES_SESSION_ID / session_id name what a later /new reports as old_session_id (#123245).
            session_entry = await self.async_session_store.lookup_by_session_key(
                self._session_key_for_source(source))
        _plugin_context = build_session_context(source, self.config, session_entry)
        if session_entry is None:
            _plugin_context.session_key = self._session_key_for_source(source)
        user_args = event.get_command_args().strip() if args is None else args
        from hermes_cli.plugin_command_dispatch import invoke_plugin_command
        from gateway.plugin_messages import bind_live_source
        from gateway.plugin_command_choice import chat_choices
        from gateway.session_detached import running_key
        session_key = _plugin_context.session_key or ""
        call = functools.partial(
            invoke_plugin_command, plugin_handler, user_args, source=source,
            session_id=_plugin_context.session_id or "", session_key=session_key,
            platform=source.platform.value,
            # The chat's live agent, if any, backs a handler's side_question_token.
            session_agent=self._resident_agent_for(
                running_key(self, session_key, _plugin_context.session_id)) if session_key else None)
        # ctx.post_message from the handler reaches this chat even before its session is stored;
        # ctx.ask_choice asks it with the clarify prompt.
        with (self._session_env_scope(_plugin_context), bind_live_source(source),
              chat_choices(self, source, self._session_key_for_source(source))):
            if inspect.iscoroutinefunction(plugin_handler):
                result = await call()
            else:
                result = await self._run_in_executor_with_context(call)
                if inspect.isawaitable(result):
                    result = await result
        return str(result) if result else None
