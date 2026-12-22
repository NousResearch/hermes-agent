"""plugins-nest-catalog-record, first implementation (targets 0.21.6..0.23.4).

Trigger class (c) LAZY -> EAGER: every catalog lookup of an installed plugin (`read_catalog_sidecar`,
v0.21.6 hermes_cli/plugins_cmd_catalog.py:142-175 via `catalog_install_record` :186-188; callers list,
update, install, TUI rows: :193,:206,:819,:846, plugins_cmd_update.py:76,:283, plugins_cmd_install.py:728,
tui_gateway/methods_tools.py:1763,:1906) nests a PM-era flat `catalog_name`/`catalog_tier` record. The
result depends only on the stored record (no clock, no catalog, no tree content), so the migration is the
use, for every record a lookup reaches (plugin_receipts_memory.reachable). Readers of the nested form at
the target and at 1.0.2: the same function, which returns early on a nested mapping (v1.0.2 :182-185).
The live-catalog branches (`_adopt_legacy_sidecar`, from 1.0.x `_adopt_handoff_install`) need the live
catalog and stay with Hermes (home-layout.md section 6 'leave - catalog and defaults').
"""

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.passes.plugin_receipts_memory import State

from . import _common

ROUTINE = "plugins-nest-catalog-record"
SINCE = "0.21.6"


# Original: the release reaches the conversion for any reachable flat record (or fails reading).
def pending(work: HomeView, state: State) -> bool:
    return _common.pending(work)


# Each tagged lookup rewrites the whole sidecar with its one record changed; one rewrite covers all.
# Copied from hermes-agent v0.21.6 hermes_cli/plugins_cmd_catalog.py:103-117; changes: all records at once.
def run(work: HomeView, state: State) -> None:
    _common.run(work, state)
