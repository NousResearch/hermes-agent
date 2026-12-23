"""Copy the legacy ``scan_checkpoint.json`` as text, read and written as utf-8 (a BOM is kept).

Span 0.20.4..0.21.5 (v2026.9.24 same file :161-170). Readers of the copy: the plugin's own loaders
(v2026.8.18 plugins/hermes-achievements/dashboard/plugin_api.py:164-185,233-247).
"""

from typing import Literal

from hermes_upgrade.passes.dashboard_state_memory import State, Work, relocate
from hermes_upgrade.passes.dashboard_state_memory import pending as _pending

ROUTINE = "achievements-relocate-checkpoint"
SINCE = "0.20.4"
NAME = "scan_checkpoint.json"
ENCODING: Literal["utf-8", "utf-8-sig"] = "utf-8"


# Source: v2026.8.18:plugins/hermes-achievements/dashboard/plugin_api.py:164-173.
# Original: the copy condition of the tagged _data_file, delegated to the pass memory.
def pending(work: Work, state: State) -> bool:
    return _pending(work, state, ENCODING)


# Source: v2026.8.18:plugins/hermes-achievements/dashboard/plugin_api.py:164-173.
# Original: delegates to dashboard_state_memory.relocate, the copied tagged statements.
def run(work: Work, state: State) -> None:
    relocate(work, state, ENCODING)
