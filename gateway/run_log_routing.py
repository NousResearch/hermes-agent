"""Startup wiring for per-profile gateway log routing."""

import logging

from hermes_logging import _safe_stderr, enable_profile_log_routing

logger = logging.getLogger(__name__)


def enable_multiplex_log_routing(profile_homes: list) -> bool:
    """Enable profile routing without letting a logging failure vanish into debug output."""
    try:
        return enable_profile_log_routing(profile_homes)
    except Exception:
        logger.error("could not enable per-profile log routing", exc_info=True)
        print("hermes gateway: could not enable per-profile log routing; file logging may be degraded if rollback also fails",
              file=_safe_stderr(), flush=True)
        return False
