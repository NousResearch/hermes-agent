"""Which chats may message each other, which carry the tool, and the rule that ends a circular wait."""
import time
from types import SimpleNamespace

import pytest

from bots import chat_mailbox as box


def _row(**over):
    return SimpleNamespace(**{"source": "tui", "created_source": "tui", "title": "Release", "hidden": False,
                              "archived": False, "message_count": 0, "tool_pin": None, **over})


@pytest.mark.parametrize(("over", "private"), [
    ({}, True),
    ({"source": "local", "created_source": "gui"}, True),
    ({"source": "telegram"}, False),
    ({"created_source": "telegram"}, False),
    ({"source": "api_server"}, False),
    ({"source": "cron"}, False),
    ({"source": "subagent"}, False),
    ({"hidden": True}, False),
    ({"archived": True}, False),
    ({"title": "Group: team - main"}, False),
    ({"title": "Bot Chat"}, False),
])
def test_only_chats_the_user_opened_for_themselves_take_part(over, private):
    assert box.is_private_row(_row(**over)) is private


def _agent(monkeypatch, row, *, key=True):
    monkeypatch.setattr(box, "enabled", lambda: key)
    return SimpleNamespace(session_id="s1", platform="tui", _delegate_depth=0, tools=[], valid_tool_names=set(),
                           persistence=SimpleNamespace(sessions=SimpleNamespace(get=lambda _id: row)))


@pytest.mark.parametrize(("row", "key", "carries"), [
    (_row(), True, True),
    (_row(), False, False),
    (_row(message_count=4), True, False),  # running before the key was turned on: its tool list stays as it was
    (_row(message_count=4, tool_pin={"tools": [{"function": {"name": "message_agent"}}]}), True, True),
    (_row(source="telegram"), True, False),
])
def test_the_tool_is_decided_when_a_chat_starts(monkeypatch, row, key, carries):
    from bots.chat_send import has_tool
    assert has_tool(_agent(monkeypatch, row, key=key)) is carries


def test_a_subagent_of_a_private_chat_has_no_tool(monkeypatch):
    from bots.chat_send import has_tool
    agent = _agent(monkeypatch, _row())
    agent._delegate_depth = 1
    assert has_tool(agent) is False


def test_a_wait_through_a_third_chat_counts_as_circular_until_it_lapses(tmp_path):
    with box.locked(tmp_path) as base:
        box.set_wait(base, "b", {"on": "c", "id": "1", "until": time.time() + 60})
        box.set_wait(base, "c", {"on": "a", "id": "2", "until": time.time() + 60})
        assert box.would_deadlock(base, "a", "b")
        assert not box.would_deadlock(base, "d", "b")
        box.set_wait(base, "c", {"on": "a", "id": "2", "until": time.time() - 1})
        assert not box.would_deadlock(base, "a", "b")
