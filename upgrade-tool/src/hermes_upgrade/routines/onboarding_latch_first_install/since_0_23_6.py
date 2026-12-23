"""Root onboarding latch from 0.23.6; see latch for the tagged decision and writer."""

from .latch import pending, run

ROUTINE = "onboarding-latch-first-install"
SINCE = "0.23.6"

__all__ = ["ROUTINE", "SINCE", "pending", "run"]
