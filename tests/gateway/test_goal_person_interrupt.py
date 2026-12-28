"""A human interruption stops goal automation, not human input or a replacement round."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from gateway.run_goals import goal_round_key
from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_automation import GOAL_WAKE, queued_goal_wakes
from gateway.session_contract import SessionRef
from gateway.session_control_actions import _pause_current_goal, has_running_goal
from hermes_cli.goals import GoalState
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session


def test_interruption_is_scoped_to_the_active_round_and_its_wakes(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, "s", "test")
        epoch = store.runtime.begin_epoch(instance_id="test")
        authority = SessionAuthority(None, profile_id="owned", instance_id="test", epoch=epoch, persistence=store)
        ref = SessionRef("owned", "s")
        authority.sessions["s"] = LiveSession(None, "route")
        state = GoalState("build", created_at=10.0, waiting_until=50.0)
        store.state_meta.set("goal:s", state.to_json())
        key = goal_round_key(state)
        for principal, token in [("automation:route", key), ("automation:route", "next"), ("human", key)]:
            store.admissions.admit(epoch=epoch, principal_id=principal, session_id="s",
                                   request_id=json.dumps([GOAL_WAKE, "route", f"{token}:{principal}"]),
                                   payload={"text": "keep working"})
        assert has_running_goal(authority, ref)
        assert _pause_current_goal(authority, ref, 20) == key
        assert not has_running_goal(authority, ref)
        paused = GoalState.from_json(store.state_meta.get("goal:s"))
        assert paused.status == "paused" and not paused.waiting_until
        rows = queued_goal_wakes(store.admissions.list(session_id="s"), "route", key)
        assert [row.principal_id for row in rows] == ["automation:route"]
        state.resumed_at = 21
        store.state_meta.set("goal:s", state.to_json())
        assert _pause_current_goal(authority, ref, 20) is None
        assert GoalState.from_json(store.state_meta.get("goal:s")).status == "active"


@pytest.mark.requires_wal
def test_a_stop_looks_for_a_goal_without_waiting_for_the_writer(tmp_path):
    """Stop's answer and a mid-turn correction both ask for the goal; another chat's long write must not hold them."""
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, "s", "test")
        epoch = store.runtime.begin_epoch(instance_id="test")
        authority = SessionAuthority(None, profile_id="owned", instance_id="test", epoch=epoch, persistence=store)
        ref = SessionRef("owned", "s")
        authority.sessions["s"] = LiveSession(None, "route")
        writing, release = threading.Event(), threading.Event()

        def long_write(_conn):
            writing.set()
            release.wait(30)

        with ThreadPoolExecutor(2) as pool:
            writer = pool.submit(store.state_meta._store.holder()._execute_write, long_write)
            try:
                assert writing.wait(10)
                asked = pool.submit(lambda: (has_running_goal(authority, ref), _pause_current_goal(authority, ref, 20)))
                assert asked.result(timeout=10) == (False, None)
            finally:
                release.set()
            writer.result(timeout=10)
