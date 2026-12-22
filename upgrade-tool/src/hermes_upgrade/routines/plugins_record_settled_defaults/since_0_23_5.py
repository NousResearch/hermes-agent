"""No qualifying in-tree default; pre-update live cache invalidated (see pass)."""

from hermes_upgrade.passes.plugin_defaults_memory import State

ROUTINE = "plugins-record-settled-defaults"
SINCE = "0.23.5"


# Original: git grep '^default:' v0.23.5 -- plugin-catalog/*.yaml yields no true entry.
def pending(work: dict, state: State) -> bool:
    return False


# Original: empty offline inventory cannot reach _record or change any installer state.
def run(work: dict, state: State) -> None:
    return None
