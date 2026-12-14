"""Strict normalizers for per-job overrides (``create_job`` / ``update_job``).

``None`` means "inherit the default"; anything but a real bool or None raises, because
``bool("false")`` is True and a coerced string would silently flip the override. ``wake`` is
the one closed string set here, held to the same rule.
"""
from typing import Any, Literal, Optional

# ``off`` (the default, stored as an absent key) writes a local result as a note; ``turn`` runs it.
WAKE_MODES = ("off", "turn")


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


def normalize_wake(value: Any) -> Optional[Literal["turn"]]:
    """``wake``: ``"turn"`` makes a result delivered into a local chat start one agent turn there
    (``gateway/session_cron.py``); ``"off"`` or None keep today's note."""
    if value is None or value == "off":
        return None
    if value == "turn":
        return value
    raise ValueError(f"wake must be one of {', '.join(WAKE_MODES)}.")
