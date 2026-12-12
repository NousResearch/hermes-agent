"""Startup wiring for per-profile gateway log routing."""

import logging

from hermes_logging import _safe_stderr, enable_profile_log_routing

logger = logging.getLogger(__name__)


def enable_multiplex_log_routing(config: object, resolve_profile_homes) -> bool:
    """Resolve and enable profile routing without letting a logging failure vanish into debug output."""
    try:
        profile_homes = [home for _name, home in resolve_profile_homes(config)]
        return enable_profile_log_routing(profile_homes)
    except Exception as exc:
        logger.error("could not enable per-profile log routing", exc_info=True)
        print(f"hermes gateway: could not enable per-profile log routing: {type(exc).__name__}: {exc}; "
              "file logging may be degraded if rollback also fails",
              file=_safe_stderr(), flush=True)
        return False
