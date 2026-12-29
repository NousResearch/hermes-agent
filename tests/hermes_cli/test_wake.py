"""``schedule_wake`` only arms a wake that can fire, and a chat's wakes are bounded (#122444)."""
import json
import time

import pytest

from hermes_cli import wake
from hermes_cli.goals import manager as goals


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / ".hermes").mkdir()
    goals._DB_CACHE.clear()
    yield
    goals._DB_CACHE.clear()


def test_a_chat_stops_rearming_at_its_budget_which_follows_compression(home, monkeypatch):
    from persistence.sqlite.workers._compression import _migrate_rotation_automation
    from tools.schedule_wake_tool import schedule_wake_tool

    monkeypatch.setattr(wake, "max_fires", lambda: 1)
    call = {"prompt": "check the lanes", "delay_secs": 60}
    assert json.loads(schedule_wake_tool(call, session_id="parent"))["success"]
    state = wake.load_wake("parent")
    assert state.status == "active" and state.fires_at > time.time()
    wake.settle_wake("parent", state, fired=True)
    holder = goals._get_session_db()._store.holder()
    with holder._lock:
        _migrate_rotation_automation(holder, holder._conn, "parent", "child")
        holder._conn.commit()
    assert "wake.max_fires" in json.loads(schedule_wake_tool(call, session_id="child"))["error"]
    assert wake.store_active_wakes(goals._get_session_db()) == []


def test_a_one_shot_run_is_never_offered_a_wake(home):
    """``chat -q`` closes its chat with the reply; a finite turn on an interactive chat is refused in the call."""
    from gateway.session_finite import finite_turn_scope
    from model_tools import get_tool_definitions
    from tools.schedule_wake_tool import schedule_wake_tool
    from tools.toolsets import session_disabled_toolsets

    def offered(oneshot):
        tools = get_tool_definitions(enabled_toolsets=["hermes-cli"], quiet_mode=True,
                                     disabled_toolsets=session_disabled_toolsets(None, "cli", oneshot=oneshot))
        return "schedule_wake" in json.dumps(tools)
    assert offered(False) and not offered(True)
    with finite_turn_scope(True):
        reply = json.loads(schedule_wake_tool({"prompt": "later", "delay_secs": 60}, session_id="s"))
    assert "one-shot" in reply["error"] and wake.load_wake("s") is None


def test_a_side_agent_never_shares_its_chats_wake(home):
    """A ``/bg`` agent has its chat's toolsets but no later turn: neither may get the other's cached list."""
    import contextvars
    from gateway.session_context import declare_stateless_channel
    from model_tools import get_tool_definitions
    from tools.schedule_wake_tool import schedule_wake_tool

    def offered():
        return "schedule_wake" in json.dumps(get_tool_definitions(enabled_toolsets=["wake"], quiet_mode=True))

    def side():
        declare_stateless_channel()
        return offered(), json.loads(schedule_wake_tool({"prompt": "later", "delay_secs": 60}, session_id="bg_1"))
    assert offered()
    shown, reply = contextvars.copy_context().run(side)
    assert not shown and "error" in reply and wake.load_wake("bg_1") is None
    assert offered()


def test_a_time_without_an_offset_is_in_the_profiles_timezone(home, monkeypatch):
    from datetime import datetime
    from tools.schedule_wake_tool import schedule_wake_tool

    monkeypatch.setattr("hermes_time._env_timezone", lambda: "Pacific/Kiritimati")  # UTC+14: no test machine's zone
    for given, instant in (("2099-01-02T09:00:00", "2099-01-02T09:00:00+14:00"),
                           ("2099-01-02T09:00:00+00:00", "2099-01-02T23:00:00+14:00")):
        reply = json.loads(schedule_wake_tool({"prompt": "later", "at_iso": given}, session_id="tz"))
        assert reply["fires_at"] == instant
        assert wake.load_wake("tz").fires_at == datetime.fromisoformat(instant).timestamp()
