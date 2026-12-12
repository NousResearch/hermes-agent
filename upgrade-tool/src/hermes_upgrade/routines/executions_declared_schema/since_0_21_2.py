"""The v2026.9.11 declarations split out delivery_outcome before occurrence."""

from . import since_0_21_1 as handoff

# v2026.9.11 cron/executions.py:40-82, cron/incidents.py:59-83: the phased
# changes: this variant only aliases the existing phases; delivery_outcome is a separate slot.
ROUTINE = handoff.ROUTINE
SINCE = "0.21.2"
PENDING = handoff.PENDING
PHASES = handoff.PHASES
