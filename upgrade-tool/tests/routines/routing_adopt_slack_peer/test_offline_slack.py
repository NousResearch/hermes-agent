import sqlite3
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.slack_adoption_memory import Memory
from hermes_upgrade.routines.routing_adopt_slack_peer import VARIANTS


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda variant: variant.since)
def test_no_claim_or_peer_rewrite_without_incoming_source(db: sqlite3.Connection, variant):
    db.execute("CREATE TABLE gateway_routing (session_key TEXT PRIMARY KEY, payload_json TEXT)")
    db.execute("INSERT INTO gateway_routing VALUES ('agent:main:slack:dm:U1', '{}')")
    state = PassState(
        variant.since, Mock(spec=HomeView), "state.db", Memory(), Mock(spec=StepContext), Machine.current(),
    )
    statements = []
    db.set_trace_callback(statements.append)
    assert callable(variant.pending) and variant.run is not None
    assert not variant.pending(db, state)
    variant.run(db, state)
    assert statements == []
