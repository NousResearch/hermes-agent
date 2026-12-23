"""Original boot lookup, including archived holders and Yuanbao."""

from sqlite3 import Connection

from hermes_upgrade.passes.owner_boot_memory import State, served

from . import displace

ROUTINE = "gateway-displace-superseded-bot-title"
SINCE = "0.22.6"


# Original: probe with the tagged archive and continuation rules; see displace.
def pending(db: Connection, state: State) -> bool:
    return served(state) and displace.candidate(db, state, archive=False, worker=False) is not None


# Original: the previous slot may have changed the title holder; never reuse the probe.
def run(db: Connection, state: State) -> None:
    if served(state):
        displace.run(db, state, archive=False, worker=False)
