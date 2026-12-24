"""Unlink the root marker that the retired-opt-out rewrite left for the update summary."""

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.passes.multiplex_summary_memory import MARKER, State

ROUTINE = "multiplex-consume-notice"
SINCE = "0.21.5"


# Path.exists() follows the link and is False for a missing entry, a dangling link and a link loop
# (ELOOP; the overlay reports a loop as ValueError). For a target that may not be inspected it is
# False or raises by interpreter version, and update_cmd_maint.py suppresses the error: kept as well.
# Original: the native exists() result over the overlay.
def _exists(home: HomeView, rel: str) -> bool:
    try:
        return home.info(rel) is not None
    except (OSError, ValueError):
        return False


# A failing unlink (`except OSError: return []`) leaves the marker and prints nothing (v1.0.2:233-243
# is the same body). The staged removal cannot fail, so the native outcome is asked before staging:
# `unlinkable` is the engine's fact about deleting the entry itself (a link, never its target), not
# about writing its data. Only a proved deletion counts: a mount point, a Windows junction and any
# unknown keep the marker, and the release's own next summary consumes it.
# Copied from hermes-agent v2026.9.24 hermes_cli/gateway_multiplex_mode.py:208-218; changes: no I/O attempt.
def pending(home: HomeView, state: State) -> bool:
    if not _exists(home, MARKER):  # `if not marker.exists(): return []`
        return False
    return home.unlinkable(MARKER) is True


# `return retired_opt_out_notice_lines()` only after the unlink: the notice is owed with the staged
# removal (the text is the catalogue row), and the engine reports it only if the pair commits.
# Copied from hermes-agent v2026.9.24 hermes_cli/gateway_multiplex_mode.py:214-218; changes: staged removal.
def run(home: HomeView, state: State) -> None:
    if pending(home, state):
        home.remove(MARKER)
        state.extra.acknowledged = True
