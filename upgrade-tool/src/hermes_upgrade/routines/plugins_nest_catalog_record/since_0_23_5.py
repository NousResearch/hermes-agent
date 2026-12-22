"""plugins-nest-catalog-record from 0.23.5 (targets 0.23.5..1.0.2).

The delta (v0.23.5 hermes_cli/plugins_cmd_catalog.py:91-105; v1.0.2 :98-111) widens `_install_record` to a
caller whose plugin directory names the plugins root through another spelling
(`normcase(realpath(parent)) == normcase(realpath(_plugins_dir()))`). The records a lookup can reach
offline are keyed by the directory NAME under the home's own plugins root, so the set of converted
records and their bytes are the same as in the first implementation; the variant exists because the
catalogue cell does. Trigger, class and readers: since_0_21_6.py.
"""

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.passes.plugin_receipts_memory import State

from . import _common

ROUTINE = "plugins-nest-catalog-record"
SINCE = "0.23.5"


# Original: the release reaches the conversion for any reachable flat record (or fails reading).
def pending(work: HomeView, state: State) -> bool:
    return _common.pending(work)


# Each tagged lookup rewrites the whole sidecar with its one record changed; one rewrite covers all.
# Copied from hermes-agent v0.23.5 hermes_cli/plugins_cmd_catalog.py:108-122; changes: all records at once.
def run(work: HomeView, state: State) -> None:
    _common.run(work, state)
