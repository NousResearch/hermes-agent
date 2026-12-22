"""An unordered or equal freshness score cannot displace the root grant."""

from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.pool_open_memory import Memory, merge_status
from hermes_upgrade.routines.oauth_consolidate_forks.since_0_21_1 import adopt


@pytest.mark.parametrize("target", ["0.21.1", "0.21.2", "0.21.3"])
@pytest.mark.parametrize("root_time,profile_time", [(10, "NaN"), ("NaN", 20), (10, 10), (10, 20)])
@pytest.mark.parametrize("has_refresh", [False, True])
def test_only_strictly_fresher_material_replaces_the_root(target, root_time, profile_time, has_refresh):
    root = {"expires_at": root_time, "refresh_token": "root placeholder", "last_status": "dead"}
    profile = {"expires_at": profile_time}
    if has_refresh:
        profile["refresh_token"] = "profile placeholder"
    state = PassState(target, Mock(spec=HomeView), "auth.json#fixture", Memory(), Mock(spec=StepContext))
    actual = adopt(root, profile, state)
    if profile_time == 20 and root_time == 10:
        assert actual == {
            **profile,
            "last_status": None,
            "last_status_at": None,
            "last_error_code": None,
            "last_error_reason": None,
            "last_error_message": None,
            "last_error_reset_at": None,
        }
    else:
        assert actual == root


@pytest.mark.parametrize(
    "target,code,retained", [("0.20.1", 400, True), ("0.20.2", 400, False), ("0.21.3", 402, True)]
)
def test_tagged_billing_cooldown_does_not_restore_stale_status(target, code, retained):
    machine = replace(Machine.current(), now=lambda: datetime.fromtimestamp(220, UTC))
    state = PassState(
        target, Mock(spec=HomeView), "auth.json#fixture", Memory(), Mock(spec=StepContext), machine
    )
    disk = {
        "last_status": "exhausted",
        "last_status_at": 100,
        "last_error_code": code,
        "failure_reason": "billing_unverified",
    }
    result = merge_status({"last_status": None}, disk, state)
    assert (result["last_status"] == "exhausted") is retained
