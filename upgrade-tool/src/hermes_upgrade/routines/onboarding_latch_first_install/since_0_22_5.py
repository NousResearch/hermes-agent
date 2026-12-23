"""Root onboarding latch from 0.22.5; see latch for the tagged decision and writer."""

from .latch import pending, run

ROUTINE = "onboarding-latch-first-install"
SINCE = "0.22.5"

__all__ = ["ROUTINE", "SINCE", "pending", "run"]
