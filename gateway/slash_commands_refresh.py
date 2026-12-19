"""Gateway /refresh command: queue a prompt-refresh request so continuing sessions adopt
updated SOUL.md, skills and context files on their next turn.

The request is one state_meta epoch row in the serving profile's store — the same call the
CLI verb ``hermes sessions refresh-prompts`` makes — and the per-turn probe in
``agent/prompt_refresh.py`` performs the actual rebuild before the next model call. This
command adds a gateway-native trigger surface; it does not change the request semantics.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from agent.i18n import t
from gateway.platforms.event import MessageEvent

# Log-record parity with gateway/run.py and the sibling command modules.
logger = logging.getLogger("gateway.run")


class GatewayRefreshCommandsMixin:
    """Slash-command handler for prompt-refresh requests.

    Scope semantics: bare ``/refresh`` targets the session the command was typed in;
    ``/refresh <prefix>`` targets one named session (unique id or prefix); ``/refresh all``
    targets every session in the serving profile with a stored prompt and asks through the
    destructive-slash confirmation (one prompt-cache break per session is a real cost).

    History, session ids and the session's tools pin survive; ``on_session_start`` hooks do
    not fire (same contract as the CLI verb).

    A turn mid-flight refuses every form before any of this runs: the registry declares /refresh
    ``busy_policy="reject"`` / ``busy_handler="refresh"``, so the busy dispatcher answers
    the shared mid-turn template (``gateway.busy.slash_rejected``) for bare, ``<prefix>``, ``all`` and ``--all`` alike — the epoch lands
    only once the session is idle.

    Composed onto ``GatewayRunner`` through ``GatewaySlashCommandsMixin``; the runner
    surfaces used here are declared for static analysis below.
    """

    # Shared GatewayRunner surfaces (composed at runtime; typed ONLY for static analysis).
    async_session_store: Any
    _open_session_db_for_active_scope: Any
    _maybe_confirm_destructive_slash: Any

    async def _refresh_reply(self, db: Any, session_id: str | None, source_scope: str) -> str:
        """Record the request and build the reply shared by the targeted scopes.

        The store call is the CLI verb's own (``hermes_cli/sessions_cmd.py:_cmd_refresh_prompts``) on
        the serving profile's handle, whose repositories are ``sessions`` and ``lineage`` — a flat
        ``request_prompt_refresh`` lives only inside the store, not on the handle.
        """
        record = db.sessions.get(session_id) if session_id else None
        count = 1 if record is not None and record.system_prompt else 0
        epoch = db.sessions.request_prompt_refresh(session_id)
        logger.info("Slash /refresh queued epoch %s for scope=%s", epoch, source_scope)
        return "\n".join([
            t("gateway.refresh.queued", scope=source_scope, count=count),
            t("gateway.refresh.how"),
        ])

    async def _handle_refresh_command(self, event: MessageEvent, *, session_id: str | None = None) -> str:
        """``session_id``: the bare form's target when the caller already knows it (the desktop route
        passes ``ref.session_id`` through ``gateway/session_commands.py``) — otherwise it is read off
        the event's own source, as a messaging chat's handler always did."""
        raw = (event.get_command_args() or "").strip()
        db = await asyncio.to_thread(self._open_session_db_for_active_scope)
        lowered = raw.lower()

        if lowered in ("all", "--all"):
            count_all = db.sessions.count_with_stored_prompt()

            async def _execute() -> str:
                epoch = db.sessions.request_prompt_refresh(None)
                logger.info("Slash /refresh all queued epoch %s (profile-wide)", epoch)
                return "\n".join([
                    t("gateway.refresh.queued", scope=t("gateway.refresh.scope_profile"), count=count_all),
                    t("gateway.refresh.how"),
                ])

            return await self._maybe_confirm_destructive_slash(
                event=event, command="refresh", title="/refresh all",
                detail=t("gateway.refresh.all_detail", count=count_all),
                execute=_execute,
            )

        if raw:
            resolved = db.sessions.resolve_id(raw)
            if not resolved:
                return t("gateway.refresh.no_match", arg=raw)
            # A compressed conversation continues on its tip; a request keyed on the ended
            # root never fires (same redirect the CLI verb does).
            resolved = db.lineage.tip(resolved) or resolved
            return await self._refresh_reply(db, resolved, resolved)

        if session_id is None:
            session_id = (await self.async_session_store.get_or_create_session(event.source)).session_id
        return await self._refresh_reply(db, session_id, session_id)
