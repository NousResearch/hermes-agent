"""``extra.group_topic_auto_rename``: a Telegram group topic takes its Hermes session title.

Drives the real title callback through scheduling to the adapter's rename call. Off by default,
because the members of a group name and share its topics.
"""

import asyncio
import dataclasses
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.run_turn_runner import TurnRunner
from tests.gateway.test_telegram_topic_mode import _make_group_source, _make_runner

TOPIC = "42"
OPT_IN = {"group_topic_auto_rename": True}


async def _title_renames(*, extra, thread_id=TOPIC, chat_type="forum", current_session="sess-1", declared=()):
    """Deliver a generated title for *thread_id*'s session; return the adapter's rename calls."""
    runner = _make_runner()
    adapter = runner.adapters[Platform.TELEGRAM]
    adapter.config.extra.update(extra)
    adapter.configured_channels.return_value = [{"id": row} for row in declared]
    runner.session_store.peek_session_id.return_value = current_session
    source = dataclasses.replace(_make_group_source(thread_id=thread_id), chat_type=chat_type)
    agent = SimpleNamespace(session_id="sess-1")
    holder = SimpleNamespace(_runner=runner)
    TurnRunner._attach_session_title_callback(holder, agent, SimpleNamespace(source=source, session_key="key-1"))
    before = asyncio.all_tasks()
    if callback := getattr(agent, "_on_session_title", None):
        callback("Fix flaky auth", "derived")
        callback("Fix Flaky  Auth Test", "llm")
    await asyncio.sleep(0)
    await asyncio.gather(*(asyncio.all_tasks() - before))
    return [call.kwargs for call in adapter.rename_dm_topic.await_args_list]


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_type", ["forum", "group"])
async def test_opted_in_group_topic_takes_the_generated_title(chat_type):
    assert await _title_renames(extra=OPT_IN, chat_type=chat_type) == [
        {"chat_id": "-100123", "thread_id": TOPIC, "name": "Fix Flaky Auth Test"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", [
    pytest.param({"extra": {}}, id="off-by-default"),
    pytest.param({"extra": {**OPT_IN, "disable_topic_auto_rename": True}}, id="kill-switch-wins"),
    pytest.param({"extra": OPT_IN, "thread_id": "1"}, id="general-topic"),
    pytest.param({"extra": OPT_IN, "thread_id": None}, id="no-topic"),
    pytest.param({"extra": OPT_IN, "declared": ["-100123:42"]}, id="operator-declared-topic"),
    pytest.param({"extra": OPT_IN, "current_session": "sess-2"}, id="topic-moved-to-another-session"),
])
async def test_group_topic_keeps_its_name(case):
    assert await _title_renames(**case) == []


def test_top_level_telegram_yaml_key_reaches_extra():
    from plugins.platforms.telegram.adapter import _apply_yaml_config

    assert (_apply_yaml_config({}, dict(OPT_IN)) or {}).get("group_topic_auto_rename") is True
