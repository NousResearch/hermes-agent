"""Surfaces that still change between releases. Import them from here, never from their core modules.

A name here may change shape or move into a stable ``hermes_sdk`` module in any release. When it does,
the release notes say so and this module keeps the old name for two minor releases with a warning.
"""

from __future__ import annotations

from agent.memory_provider import spawn_context_thread as spawn_scoped_thread
from agent.plugin_llm import PluginLlm
from agent.redact import redact_sensitive_text as redact
from hermes_cli.plugin_events import broadcast_plugin_event as broadcast_event
from hermes_cli.plugin_provider_requests import ProviderNotSignedIn, credentialed_provider_request
from utils.url_safety import is_safe_url

__all__ = [
    "PluginLlm",
    "ProviderNotSignedIn",
    "broadcast_event",
    "credentialed_provider_request",
    "is_safe_url",
    "redact",
    "spawn_scoped_thread",
]
