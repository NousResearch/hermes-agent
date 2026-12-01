"""What a messaging platform adapter builds on: the adapter base, the inbound event and the send result.

The step-by-step guide is ``gateway/platforms/ADDING_A_PLATFORM.md``; ``plugins/platforms/irc`` is the
reference adapter.
"""

from __future__ import annotations

from gateway.config import Platform, PlatformConfig
from gateway.platform_registry import PlatformEntry
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType

__all__ = [
    "BasePlatformAdapter",
    "MessageEvent",
    "MessageType",
    "Platform",
    "PlatformConfig",
    "PlatformEntry",
    "SendResult",
]
