"""Copy the legacy ``scan_checkpoint.json`` as text read with utf-8-sig (a byte-order mark is dropped).

Span 0.21.6..1.0.2 (v1.0.2 same file :161-173). Readers of the copy: the plugin's own loaders
(v2026.8.18 plugins/hermes-achievements/dashboard/plugin_api.py:164-185,233-247).
"""

from typing import Literal

from hermes_upgrade.passes.dashboard_state_memory import State, Work, relocate
from hermes_upgrade.passes.dashboard_state_memory import pending as _pending

ROUTINE = "achievements-relocate-checkpoint"
SINCE = "0.21.6"
NAME = "scan_checkpoint.json"
ENCODING: Literal["utf-8", "utf-8-sig"] = "utf-8-sig"


# Source: v0.21.6:plugins/hermes-achievements/dashboard/plugin_api.py:161-173.
# Original: the copy condition of the tagged _data_file, delegated to the pass memory.
def pending(work: Work, state: State) -> bool:
    return _pending(work, state, ENCODING)


# Source: v0.21.6:plugins/hermes-achievements/dashboard/plugin_api.py:161-173.
# Original: delegates to dashboard_state_memory.relocate, the copied tagged statements.
def run(work: Work, state: State) -> None:
    relocate(work, state, ENCODING)
