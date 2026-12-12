"""The declarations are unchanged; progress_at has a separate slot before the index."""

from . import since_0_21_4 as alerted

# v0.21.6 cron/executions.py:56-98, cron/incidents.py:75-103;
# changes: alias existing phases, with progress_at in a separate slot.
ROUTINE = alerted.ROUTINE
SINCE = "0.21.6"
PENDING = alerted.PENDING
PHASES = alerted.PHASES
