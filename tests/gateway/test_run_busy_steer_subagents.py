"""A failed steer into a subagent is logged with that child's own subagent id: the delegation id is shared by
every child of one batch, so it cannot name which child refused."""

from __future__ import annotations

import logging
from types import SimpleNamespace

from gateway.run_busy import GatewayBusySessionMixin


def test_failed_subagent_steer_logs_the_childs_subagent_id(caplog):
    def _refuse(_text):
        raise RuntimeError("child closed")

    def _accept(_text):
        return True

    batch = "deleg-42"
    refusing = SimpleNamespace(_delegation_id=batch, _subagent_id="sa-1", steer=_refuse)
    accepting = SimpleNamespace(_delegation_id=batch, _subagent_id="sa-2", steer=_accept)
    parent = SimpleNamespace(_active_children=[refusing, accepting], _active_children_lock=None)

    with caplog.at_level(logging.WARNING, logger="gateway.run"):
        assert GatewayBusySessionMixin._steer_active_subagents(parent, "look here") == 1

    (record,) = [r for r in caplog.records if r.getMessage().startswith("Steer into subagent")]
    assert record.args[0] == "sa-1"
