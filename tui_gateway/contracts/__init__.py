"""Wire contracts (see ``base.py``). Importing this package fills the registry tables; every topic
module is listed here so the generator and the runtime see the same catalog."""

from . import (
    billing_delegation_pets,
    browser_screen,
    common,
    config_free_tier_control,
    connectors,
    connectors_operation,
    display,
    events,
    groups_bot_relay,
    hermes_mail,
    i18n,
    liveness,
    machine,
    profiles_vault_complete_foreign_subagents,
    projects_pets,
    prompt_voice,
    provider_auth,
    server_requests,
    sessions,
    tools_commands,
    tools_mcp_plugins,
)
from . import canonical
from .base import JsonValue, Params, Payload, Result, WireEnum
from .registry import CANONICAL_METHODS, CANONICAL_NAMESPACES, EVENTS, METHODS, SERVER_REQUESTS

__all__ = ["CANONICAL_METHODS", "CANONICAL_NAMESPACES", "EVENTS", "METHODS", "SERVER_REQUESTS", "JsonValue", "Params", "Payload", "Result", "WireEnum"]
