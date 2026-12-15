"""Strict normalizers for per-job overrides (``create_job`` / ``update_job``).

``None`` means "inherit the default"; anything but a real bool (or a listed mode) or None raises,
because ``bool("false")`` is True and a coerced string would silently flip the override.
"""
from typing import Any, Optional

# What a connected destination (email, Telegram, ...) receives for a finished run: the whole
# report (``full``, today's delivery), a link to it in the Inbox, a short preview plus that link,
# or nothing at all. ``None`` inherits ``full``. Failure alerts are never shaped by it.
NOTICE_MODES = ("full", "link", "preview", "silent")


def normalize_catch_up(value: Any) -> Optional[bool]:
    """``catch_up``: True runs one catch-up for missed slots, False skips them, None = default."""
    if value is None or isinstance(value, bool):
        return value
    raise ValueError("catch_up must be true, false, or null (use the default).")


def normalize_wrap_response(value: Any) -> Optional[bool]:
    """``wrap_response``: True wraps delivered output, False delivers it raw, None inherits the
    global ``cron.wrap_response``."""
    if value is None or isinstance(value, bool):
        return value
    raise ValueError("wrap_response must be true, false, or null (inherit cron.wrap_response).")


def normalize_notice(value: Any) -> Optional[str]:
    """``notice``: one of ``NOTICE_MODES``; None or ``"inherit"`` clears the override."""
    if value is None or value == "inherit":
        return None
    if value in NOTICE_MODES:
        return value
    raise ValueError(f"notice must be one of {', '.join(NOTICE_MODES)}, or inherit (got {value!r}).")
