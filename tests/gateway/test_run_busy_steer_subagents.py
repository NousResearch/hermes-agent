"""A failed steer into a subagent is logged with the child's delegation id."""

from __future__ import annotations

import logging
from types import SimpleNamespace

from gateway.run_busy import GatewayBusySessionMixin


def test_failed_subagent_steer_logs_the_delegation_id(caplog):
    def _refuse(_text):
        raise RuntimeError("child closed")

    child = SimpleNamespace(_delegation_id="deleg-42", steer=_refuse)
    parent = SimpleNamespace(_active_children=[child], _active_children_lock=None)

    with caplog.at_level(logging.WARNING, logger="gateway.run"):
        assert GatewayBusySessionMixin._steer_active_subagents(parent, "look here") == 0

    (record,) = [r for r in caplog.records if r.getMessage().startswith("Steer into subagent")]
    assert record.args[0] == "deleg-42"
