"""Reports with no messaging handler that the shared gateway serves a local session itself.

Main's classic CLI and its TUI slash worker printed `/toolsets` and `/platforms` from the process
that held the agent. On the shared gateway that process is the owner, so ``slash.exec`` runs the
classic CLI's own line builders (hermes_cli/cli_info_lines.py) here, inside the owning profile, for
this session's toolsets: the same text on the classic CLI, Ink and every other local client.
"""
from __future__ import annotations

import asyncio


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
