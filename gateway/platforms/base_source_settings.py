"""Per-source agent settings an adapter may decide for a turn instead of its platform's config.

Split out of ``gateway.platforms.base``. ``BasePlatformAdapter`` inherits the defaults here; an
adapter whose sources carry their own settings (the webhook adapter, per route) overrides them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from gateway.session import SessionSource


class _SourceSettingsMixin:
    def toolsets_for_source(self, source: SessionSource) -> Optional[list[str]]:
        """Per-source toolset override REPLACING ``platform_toolsets.<platform>``, or None
        (default); validated via ``_get_platform_tools`` (webhook adapter pins per-route)."""
        return None

    def profile_context_for_source(self, source: SessionSource) -> bool:
        """Whether a turn from ``source`` runs inside the profile's SOUL.md, memory and context files
        (agent/profile_context.py). Always for a conversation; the webhook adapter decides per route."""
        return True
