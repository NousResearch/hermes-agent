"""No requesting Slack workspace, so leave both routing and the peer unchanged."""

from sqlite3 import Connection

from hermes_upgrade.passes.slack_adoption_memory import State


# Original: the release computes the legacy and scoped keys from the incoming SessionSource.
def pending(db: Connection, state: State) -> bool:
    return False


# Original: no request means neither a key claim nor a peer rewrite.
def run(db: Connection, state: State) -> None:
    return None
