"""Gateway half of the plugin session-control API (``PluginContext.list_running_sessions`` /
``interrupt_session``): the host this runner publishes on the plugin-manager slot, the
profile-scoped enumeration of running turns, and the Stop-equivalent interrupt of one session's
turn.

The interrupt reuses the canonical Stop path — ``interrupt_managed`` for a managed worker, else
``SessionAuthority.interrupt`` pinned to the current execution generation — so a plugin-paused turn
is paused exactly like a user's Stop: hard-cancelled, context kept, resumable by the next message
in that chat. Enumeration and interrupt both pass the same per-key admissibility checks the message
injector applies, so a plugin can only ever see and stop sessions of its own profile. Installed
next to the plugin message injector (``run_startup``) and cleared on teardown (``run_shutdown``)."""
from __future__ import annotations

import asyncio
import contextvars
import logging
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("gateway.run")


class GatewayPluginSessionControlMixin:
    def _install_plugin_session_control(self) -> None:
        """Publish this live gateway's plugin session-control host process-wide. Runs on the
        gateway loop at startup: its context is the one every plugin-triggered interrupt runs from."""
        from hermes_cli.plugins import publish_gateway_session_control_host

        self._plugin_session_control_context = contextvars.copy_context()
        publish_gateway_session_control_host(self, self._plugin_session_control)

    def _clear_plugin_session_control(self) -> None:
        """Remove this runner's session-control host without clobbering a newer owner."""
        from hermes_cli.plugins import clear_published_gateway_session_control_host

        clear_published_gateway_session_control_host(self)

    def _plugin_session_control(
        self, *, op: str, session_key: Optional[str], plugin_home: Optional[Path], plugin_id: str,
    ) -> Any:
        """Dispatch one plugin session-control operation (the manager-slot callable)."""
        if op == "list":
            return self._plugin_list_running_sessions(plugin_home=plugin_home, plugin_id=plugin_id)
        if op == "interrupt":
            return self._plugin_interrupt_session(session_key, plugin_home=plugin_home, plugin_id=plugin_id)
        logger.warning("Unknown plugin session-control operation %r (plugin=%s)", op, plugin_id)
        return False

    def _plugin_list_running_sessions(self, *, plugin_home: Optional[Path], plugin_id: str) -> list[dict]:
        """Sessions with a turn in flight that belong to the plugin's own profile, each as
        ``{"session_key", "session_id", "model", "platform", "pending"}``.

        Sessions of other profiles never appear: the same per-key admissibility check the message
        injector applies decides ownership. A running turn reports the agent's own model and
        platform (normalized with the gateway's own helper), so a plugin can act on exactly the
        turns it cares about — e.g. every session whose ``model`` is a local model — and tell an
        interactive chat from an automated run (cron/automation) to exclude the latter from bulk
        stops. ``pending: true`` marks a queued follow-up still adopting its agent (the pending
        sentinel): no model or platform to report yet (both ``None``), but still work in flight —
        a plugin waiting for a true idle boundary (e.g. before unloading a local model) sees it
        instead of a silently empty list. Interrupts still refuse pending keys: a queued message
        is not a running turn."""
        from gateway.run import _AGENT_PENDING_SENTINEL, _gateway_platform_value

        entries: list[dict] = []
        for key, agent in self._running_agent_items():  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            if agent is None:
                continue
            if not self._plugin_session_key_admissible(key, plugin_home=plugin_home, plugin_id=plugin_id):  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                continue
            if agent is _AGENT_PENDING_SENTINEL:
                entries.append({
                    "session_key": key,
                    "session_id": None,
                    "model": None,
                    "platform": None,
                    "pending": True,
                })
                continue
            entries.append({
                "session_key": key,
                "session_id": getattr(agent, "session_id", None),
                "model": getattr(agent, "model", None),
                "platform": _gateway_platform_value(getattr(agent, "platform", None)) or None,
                "pending": False,
            })
        return entries

    def _plugin_interrupt_session(
        self, session_key: Optional[str], *, plugin_home: Optional[Path], plugin_id: str,
    ) -> bool:
        """Accept (``True``) a plugin's request to hard-stop one session's running turn.

        Ownership is checked synchronously — the plugin gets ``False`` for another profile's
        session, exactly like a keyed injection — while the Stop itself runs on the gateway loop,
        generation-checked, so a turn that settles (or is replaced) before it runs is left alone
        and a newer turn is never touched."""
        loop = getattr(self, "_gateway_loop", None)
        if not getattr(self, "_running", False) or loop is None or loop.is_closed():
            return False
        if not session_key:
            return False
        if not self._plugin_session_key_admissible(session_key, plugin_home=plugin_home, plugin_id=plugin_id):  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            return False
        from gateway.run import _AGENT_PENDING_SENTINEL

        agent = next(
            (candidate for key, candidate in self._running_agent_items() if key == session_key), None  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        )
        if agent is None or agent is _AGENT_PENDING_SENTINEL:
            logger.info("Plugin session interrupt refused: plugin=%s session=%s has no running turn",
                        plugin_id, session_key)
            return False
        target = self._plugin_interrupt_target(session_key, plugin_home=plugin_home, plugin_id=plugin_id)
        if target is None:
            return False
        authority, ref, actor, generation = target
        coro = self._plugin_interrupt_dispatch(authority, actor, ref, generation, plugin_id, session_key)
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None
        # The interrupt runs from the gateway's own context, never the caller's: a plugin calling
        # this from a tool handler or a hook inside a turn must not hand that turn's scopes to the
        # Stop (the same reason plugin injections are admitted from the gateway's captured context).
        context = getattr(self, "_plugin_session_control_context", None)
        context = contextvars.Context() if context is None else context.copy()
        if current_loop is loop:
            try:
                future = loop.create_task(coro, context=context)
            except Exception:
                coro.close()
                logger.warning("Plugin session interrupt scheduling failed", exc_info=True)
                return False
            self._background_tasks.add(future)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            future.add_done_callback(self._background_tasks.discard)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        else:
            from gateway.run import safe_schedule_threadsafe

            future = context.run(
                safe_schedule_threadsafe, coro, loop, logger=logger,
                log_message="Plugin session interrupt scheduling failed", log_level=logging.WARNING,
            )
            if future is None:
                return False
        return True

    def _plugin_interrupt_target(self, session_key: str, *, plugin_home: Optional[Path], plugin_id: str):
        """The (authority, ref, actor, generation) a plugin's Stop for ``session_key`` runs
        through, or ``None`` (logged) when the session has no live authority or generation to pin.

        The ref is resolved the way every other control path resolves it: the store entry's session
        id through the authority's lineage mapping (``logical_owner``), which is also how the
        desktop's Stop button reaches the same turn."""
        from gateway.session_authorities import authority_for_home
        from gateway.session_contract import SessionActor, SessionRef
        from persistence.core.errors import AuthorityRefusal

        authority = authority_for_home(self, plugin_home) if plugin_home is not None else None
        entry = self.session_store.lookup_by_session_key(session_key)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        session_id = None
        if authority is not None and entry is not None:
            session_id = authority.logical_owner(entry.session_id)
        if authority is None or session_id is None or session_id not in authority.sessions:
            logger.warning("Plugin session interrupt refused: plugin=%s session=%s has no live session of "
                           "the plugin's profile", plugin_id, session_key)
            return None
        ref = SessionRef(authority.profile_id, session_id)
        actor = SessionActor(f"plugin:{plugin_id}", authority.profile_id,
                             frozenset({"session:control"}), "plugin-control")
        try:
            generation = authority._handle(ref).execution_generation
        except AuthorityRefusal as exc:
            logger.warning("Plugin session interrupt refused: plugin=%s session=%s reason=%s",
                           plugin_id, session_key, exc.reason)
            return None
        return authority, ref, actor, generation

    async def _plugin_interrupt_dispatch(
        self, authority: Any, actor: Any, ref: Any, generation: int, plugin_id: str, session_key: str,
    ) -> bool:
        """The gateway-loop half of a plugin's Stop: the managed worker first, else the
        authority's generation-checked interrupt — the same order the desktop's Stop uses."""
        from gateway.session_managed_worker import interrupt_managed
        from persistence.core.errors import AuthorityRefusal

        try:
            if interrupt_managed(authority, actor, ref, generation):
                logger.info("Plugin session interrupt applied (managed worker): plugin=%s session=%s",
                            plugin_id, session_key)
                return True
            await authority.interrupt(actor, ref, generation)
            logger.info("Plugin session interrupt applied: plugin=%s session=%s", plugin_id, session_key)
            return True
        except AuthorityRefusal as exc:
            if exc.reason == "stale_generation":
                # The turn settled (or was replaced) between the read and this step: nothing left
                # to stop, and the newer turn must not be touched.
                logger.info("Plugin session interrupt was a no-op (turn already settled): plugin=%s session=%s",
                            plugin_id, session_key)
            else:
                logger.warning("Plugin session interrupt refused: plugin=%s session=%s reason=%s",
                               plugin_id, session_key, exc.reason)
        except Exception:
            logger.warning("Plugin session interrupt failed: plugin=%s session=%s",
                           plugin_id, session_key, exc_info=True)
        return False