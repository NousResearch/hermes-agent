"""Reports with no messaging handler that the shared gateway serves a local session itself.

Main's classic CLI and its TUI slash worker printed `/toolsets` and `/platforms` from the process
that held the agent. On the shared gateway that process is the owner, so ``slash.exec`` runs the
classic CLI's own line builders (hermes_cli/cli_info_lines.py) here, inside the owning profile, for
this session's toolsets: the same text on the classic CLI, Ink and every other local client.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar

# The route's existing entry, pinned by a nonlocal viewer's read (``slash.exec`` /status, /context,
# /usage on a messaging-owned session): inspecting must not reset a suspended session or bump its
# activity clock, which ``get_or_create_session`` does for the owning chat's own commands.
_PINNED_SESSION_ENTRY: ContextVar = ContextVar('pinned_session_entry', default=None)


@contextmanager
def pinned_session_entry(entry):
    """Serve *entry* (an existing ``SessionEntry``; None = no pin) to read handlers."""
    token = _PINNED_SESSION_ENTRY.set(entry)
    try:
        yield
    finally:
        _PINNED_SESSION_ENTRY.reset(token)


def current_pinned_session_entry():
    """Return the active pinned ``SessionEntry``, or None outside a viewer read."""
    return _PINNED_SESSION_ENTRY.get()


def read_session_key(runner, source):
    """The key of the agent a read reports on: the pinned entry's own, never one recomputed from a
    grouping setting changed since the session started."""
    pinned = _PINNED_SESSION_ENTRY.get()
    return pinned.session_key if pinned is not None else runner._session_key_for_source(source)


async def read_session_entry(async_store, source):
    """The session a read reports on: the viewer's pinned route entry, else the chat's own."""
    pinned = _PINNED_SESSION_ENTRY.get()
    return pinned if pinned is not None else await async_store.get_or_create_session(source)


def transcript_estimate(history) -> tuple[int, int]:
    """``(approx_tokens, message_count)`` over the user/assistant messages of a transcript."""
    from agent.model_metadata import estimate_messages_tokens_rough
    msgs = [m for m in history if m.get("role") in {"user", "assistant"} and m.get("content")]
    return estimate_messages_tokens_rough(msgs), len(msgs)


def _enabled_toolsets(authority, policy, source):
    """A local session's frozen toolsets; a messaging-owned one's are what its chat's next turn
    enables (``_resolve_enabled_toolsets_for_source``), read in the owning profile's config."""
    if policy is not None:
        return list(policy.current_toolsets(policy.config(authority, secrets=False)))
    if source is None:
        return []
    from gateway.run import _load_gateway_config, _platform_config_key
    return list(authority.runner._resolve_enabled_toolsets_for_source(
        _load_gateway_config(), source, _platform_config_key(source.platform)))


def _toolsets(authority, policy, source):
    from hermes_cli.cli_info_lines import toolsets_lines
    return toolsets_lines(_enabled_toolsets(authority, policy, source))


def _platforms(authority, policy, source):
    from hermes_cli.cli_info_lines import platforms_lines
    return platforms_lines()


READS = {'toolsets': _toolsets, 'platforms': _platforms}


async def owner_lines(authority, lines, offload=None) -> dict:
    """``slash.exec``'s reply for ``lines()``, built off the owner loop in the owning profile, on
    ``offload`` (an awaitable executor hop) or else the loop's default pool."""
    from gateway.session_authorities import owner_scope

    def build():
        with owner_scope(authority):
            return '\n'.join(lines()).strip('\n')
    return {'type': 'exec', 'output': await (offload or asyncio.to_thread)(build)}


async def run_info_read(authority, live, name) -> dict:
    """Render *name* off the owner loop, in the owning profile; None policy = no frozen route."""
    from gateway.session_policy import policy_for_source
    policy = policy_for_source(authority.runner, live.source)
    return await owner_lines(authority, lambda: READS[name](authority, policy, live.source))
