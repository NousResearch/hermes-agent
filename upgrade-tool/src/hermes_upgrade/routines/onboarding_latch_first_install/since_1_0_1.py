"""Root onboarding latch from 1.0.1; see latch for the tagged decision and writer."""

from .latch import pending, run

ROUTINE = "onboarding-latch-first-install"
SINCE = "1.0.1"

__all__ = ["ROUTINE", "SINCE", "pending", "run"]
