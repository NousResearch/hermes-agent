"""12/24-hour clock style for wall-clock times Hermes renders itself.

Derived from ``display.timestamp_format`` (the same rule the desktop app uses): the first
unescaped hour directive decides, ``%H``/``%k`` → 24-hour, ``%I``/``%l`` → 12-hour. A format
without an hour directive keeps the 12-hour default. Covers the classic-CLI turn footer and the
``/insights`` busiest-hour labels.
"""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime

logger = logging.getLogger(__name__)

# ``%%`` is consumed first so an escaped percent never starts a directive; glibc flags
# (``%-I``, ``%_H``, ``%0k``) are allowed between ``%`` and the directive letter.
_DIRECTIVE = re.compile(r"%%|%[-_0^#]?([HkIl])")


def format_uses_24h(timestamp_format: str | None) -> bool:
    """Whether a strftime format renders hours on a 24-hour clock."""
    for match in _DIRECTIVE.finditer(timestamp_format or ""):
        if match.group(1):
            return match.group(1) in "Hk"
    return False


def use_24h_clock() -> bool:
    """Clock style from ``display.timestamp_format``; 12-hour when unreadable."""
    try:
        from hermes_cli.config import load_config_readonly

        display = load_config_readonly().get("display") or {}
        return format_uses_24h(str(display.get("timestamp_format", "%H:%M")))
    except Exception:
        logger.debug("clock style: config unreadable, using 12-hour", exc_info=True)
        return False


def format_clock(moment: datetime | None = None) -> str:
    """``14:05`` (24-hour) or ``2:05 PM`` (12-hour) for ``moment`` (default: now)."""
    moment = moment or datetime.now()
    if use_24h_clock():
        return moment.strftime("%H:%M")
    return moment.strftime("%-I:%M %p") if os.name != "nt" else moment.strftime("%I:%M %p")
