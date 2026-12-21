"""``reload.all`` on the shared owner: ``/reload`` (#159205) for the session the connection controls.

The owner runs the session's agent, MCP servers, plugins and skills, so the classic CLI (rewired),
Ink and Desktop send ``/reload`` here. It composes the owner's own verbs in the ``/reload`` order:
``reload.env`` → plugins (a forced rediscovery in the owner's profile scope,
``plugins_activation.rediscover_plugins``) → ``reload.mcp`` (reconcile this profile's servers,
refresh its cached agents' ``tools[]``, and commit the session's policy refresh) →
``skills.reload``. Consent goes through ``approval.slash_confirm`` (``approvals.mcp_reload_confirm``;
clients pass ``confirm``, ``always`` or the typed ``answer``). A running turn is answered ``busy``
before anything reloads. The model's note waits in the runner's one-shot per-session slot
``/reload skills`` uses, prepended to the next user message.
"""

from __future__ import annotations

import asyncio
from functools import partial
import logging
from pathlib import Path

from gateway.session_busy_controls import authorize
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)

_ALLOWED_PARAMS = frozenset({"session_id", "profile", "confirm", "always", "answer"})


def handlers(connection):
    return {"reload.all": partial(reload_all, connection)}


async def reload_all(connection, ref, params):
    if set(params) - _ALLOWED_PARAMS or not isinstance(ref.session_id, str) or not ref.session_id:
        raise AuthorityRefusal("invalid_params")
    authority = connection.authority
    if ref.session_id not in authority.sessions:
        raise AuthorityRefusal("not_found")
    authorize(connection, ref, params, "session:control")
    from approval.slash_confirm import mcp_reload_choice, reload_all_opt_out, reload_all_refusal
    from gateway.session_ancillary import _in_profile_scope

    home = Path(authority.profile_id)

    def decide():
        consent = mcp_reload_choice(params)
        return consent, reload_all_refusal(consent, answer=params.get("answer"))

    consent, refusal = await asyncio.to_thread(_in_profile_scope, home, decide)
    if refusal is not None:
        return refusal
    if _running(authority, ref):
        from agent.i18n import t

        return {"status": "busy", "message": await asyncio.to_thread(_in_profile_scope, home, t, "cli.reload_all.busy")}
    from hermes_cli import chat_reload

    report = chat_reload.ReloadReport()
    before = chat_reload.tool_names(authority.agent(ref))
    busy_note = await _run(connection, ref, report)
    await _refresh_session_policy_and_agent(authority, ref)
    if (agent := authority.agent(ref)) is not None:
        chat_reload.record_tools(report, agent, before)
    if note := chat_reload.model_note(report):
        runner = authority.runner
        notes = getattr(runner, "_pending_skills_reload_notes", None)
        if notes is None:
            notes = runner._pending_skills_reload_notes = {}
        notes[authority.sessions[ref.session_id].route] = note
    opted_out, opt_line = await asyncio.to_thread(_in_profile_scope, home, reload_all_opt_out, consent)
    output = await asyncio.to_thread(
        _in_profile_scope, home, lambda: "\n".join(chat_reload.summary_lines(report))
    )
    messages = [m for m in (busy_note, "" if opted_out else opt_line) if m]
    return {
        "status": "reloaded",
        "output": output,
        "report": report.to_dict(),
        **({"opted_out": True} if opted_out else {}),
        **({"message": "\n".join(messages)} if messages else {}),
    }


async def _run(connection, ref, report):
    """Run the four steps into *report*; a failed step is recorded and the rest still run. Returns
    ``reload.mcp``'s note when the session's MCP generation could not be committed (busy)."""
    from gateway.session_ancillary import reload_mcp, reload_skills
    from gateway.session_authorities import owner_scope
    from gateway.session_tui_ops import reload_env
    from hermes_cli.plugins_activation import rediscover_plugins
    from tools.mcp.manager import mcp_reload_outcome

    session = {"session_id": ref.session_id}
    mcp: dict = {}

    async def env():
        report.env_updated = int((await reload_env(connection, ref, session))["updated"])

    def rediscover():
        with owner_scope(connection.authority):
            return rediscover_plugins()

    async def plugins():
        report.plugins = await asyncio.to_thread(rediscover)

    def current_mcp():
        with owner_scope(connection.authority):
            return mcp_reload_outcome()

    async def servers():
        ready_before, _ = await asyncio.to_thread(current_mcp)
        before_set = set(ready_before)
        try:
            mcp.update(await reload_mcp(connection, ref, {**session, "confirm": True}))
        except AuthorityRefusal as exc:
            # All configured servers failing to connect is reported in ``report.mcp["failed"]``
            # below, not as an unexpected step exception.
            if exc.reason != "mcp_servers_unavailable":
                raise
        finally:
            ready_now, failed_now = await asyncio.to_thread(current_mcp)
            now_set = set(ready_now)
            failed = list(mcp.get("unavailable") or failed_now)
            report.mcp = {
                "added": sorted(now_set - before_set),
                "removed": sorted(before_set - now_set),
                "connected": sorted(now_set),
                "failed": failed,
            }

    async def skills():
        report.skills = (await reload_skills(connection, ref, session))["result"]

    for name, step in (("env", env), ("plugins", plugins), ("mcp", servers), ("skills", skills)):
        try:
            await step()
        except Exception as exc:  # health: allow BLE001 -- one failed step is reported; the rest still reload
            logger.warning("/reload: %s step failed", name, exc_info=True)
            report.errors[name] = getattr(exc, "detail", None) or str(exc) or type(exc).__name__
    return mcp.get("message") if mcp.get("session") == "busy" else None


async def _refresh_session_policy_and_agent(authority, ref) -> None:
    """Commit newly discovered plugin toolsets to an idle local session's policy and rebuild its
    resident agent's tool snapshot with ``content_aware=True, preserve_prefix=False``."""
    from gateway.config import Platform
    from gateway.session_authorities import owner_scope

    live = authority.sessions.get(ref.session_id)
    if live is not None and live.source is not None and live.source.platform == Platform.LOCAL:
        from gateway.session_policy_refresh import commit_refresh

        try:
            await commit_refresh(authority, ref, mcp_only=False)
        except Exception:  # health: allow BLE001 -- policy refresh is best-effort (e.g. busy race or test harness)
            logger.debug("Session %s policy refresh skipped during reload.all", ref.session_id, exc_info=True)
    if (agent := authority.agent(ref)) is not None:
        def rebuild():
            from agent.tool_snapshot import refresh_agent_mcp_tools

            with owner_scope(authority):
                refresh_agent_mcp_tools(agent, quiet_mode=True, content_aware=True, preserve_prefix=False)

        try:
            await asyncio.to_thread(rebuild)
        except Exception:  # health: allow BLE001 -- resident agent rebuild is best-effort
            logger.debug("Session %s resident agent tool rebuild skipped", ref.session_id, exc_info=True)


def _running(authority, ref) -> bool:
    from gateway.session_detached import running_key

    running = getattr(authority.runner, "_running_agents", None) or {}
    return running_key(authority.runner, authority.sessions[ref.session_id].route, ref.session_id) in running
