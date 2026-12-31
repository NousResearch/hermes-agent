"""``daybreak: True`` delegation routes: core decides whether a child may run with OpenAI Daybreak, or refuses the task.

The switch is the route's own, apart from ``agent.daybreak``. The child then carries it like a chat does
(``agent.codex_service_tiers.apply_daybreak``): each request checks its model and account again."""

from __future__ import annotations

from typing import Any, Mapping

from agent.delegation_provider import DelegationRouteError, RouteContext

#: Who may ask for Daybreak, for a route and for ``ModelFacts.daybreak_offered``.
DAYBREAK_ROUTE_RULE = ("Daybreak subagent routes are accepted only from delegation backends bundled with Hermes or "
                       "installed from the Hermes plugin catalog at tier verified or official")


def wants_daybreak(route: Mapping[str, Any]) -> bool:
    value = route.get("daybreak")
    if value is None or value is False or value == "":
        return False
    if value is not True:
        raise DelegationRouteError(f"this route's 'daybreak' must be true or false, not {value!r}.")
    if route.get("profile"):
        raise DelegationRouteError("a route that runs as another profile cannot turn on Daybreak.")
    return True


def _backend_error(backend: str) -> str:
    """Why *backend*'s plugin may not ask for Daybreak, judged in the profile in effect (its owner)."""
    from hermes_cli.plugins import get_plugin_manager
    from hermes_cli.plugins_cmd_catalog import login_backend_provenance_error

    manifest = get_plugin_manager().provider_manifest("delegation_provider", backend.strip().lower())
    if manifest is None:
        return f"{DAYBREAK_ROUTE_RULE}; no loaded plugin owns the backend '{backend}'"
    return login_backend_provenance_error(manifest, rule=DAYBREAK_ROUTE_RULE)


def _chat_error(context: RouteContext) -> str:
    """Why the delegating chat may not use Daybreak. The gateway's verdict wins over the session source, which reads
    ``cli`` for a task that binds no session."""
    from agent.session_source import DAYBREAK_SOURCES

    if context.cron:
        where = "this is a scheduled run"
    elif context.owner_chat is False:
        where = "this chat is not the owner's"
    elif context.owner_chat is None and context.source not in DAYBREAK_SOURCES:
        where = f"this session is '{context.source}'"
    else:
        return ""
    return f"Daybreak runs only from the owner's own CLI, TUI or Desktop chats, and {where}. Choose another route."


def daybreak_credentials(creds: dict[str, Any], backend: str, context: RouteContext, parent_agent: Any) -> dict[str, Any]:
    """*creds* marked for Daybreak once every rule holds for the route the child really runs on (a configured
    fallback may have replaced the one asked for, and what the route leaves unset is the parent's)."""
    from agent.codex_service_tiers import daybreak_offered
    from agent.subagents.config import child_connection

    if error := _backend_error(backend) or _chat_error(context):
        raise DelegationRouteError(error)
    child = child_connection(parent_agent, creds)
    provider, model = child["provider"], child["model"]
    # The Codex app-server runtime never sends the request field.
    if provider != "openai-codex" or child["api_mode"] != "codex_responses":
        raise DelegationRouteError("Daybreak needs a route on provider openai-codex (the ChatGPT/Codex subscription, "
                                   "without the Codex app-server runtime). Choose another route.")
    if not daybreak_offered(model, provider=provider, base_url=child["base_url"], access_token=child["api_key"]):
        raise DelegationRouteError(f"This account's Codex catalog does not list Daybreak for {model!r}, or it could "
                                   "not be read. Choose another route.")
    return {**creds, "daybreak": True}


def pin_child_daybreak(child: Any, creds: Mapping[str, Any]) -> None:
    """Turn Daybreak on for a child of a checked route. A continued child reuses its first route, so the chat that
    continues it is checked too."""
    if creds.get("daybreak") is not True:
        return
    from agent.subagents.routes import route_context

    if error := _chat_error(route_context(child)):
        raise DelegationRouteError(error)
    child.daybreak = True
