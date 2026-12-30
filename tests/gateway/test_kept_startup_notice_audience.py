"""Kept startup notices address the owner: a shared chat's turn leaves them for the next private one.

Regression for #173348: the plugin auto-update line was posted into a WhatsApp group, and claiming it there
meant no DM ever got it.
"""

import asyncio
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.session import SessionSource

NOTICE = "✓ Plugins updated automatically: demo (aaaaaaa → bbbbbbb). Turn this off with `hermes plugins auto-update off`."


def _run_turn(agent, source):
    """Wire *agent* for one turn from *source* as the gateway does; return what the turn posted to the chat."""
    from agent.status_output import deliver_kept_startup_notices
    from gateway.run_turn_runner import TurnRunner
    from gateway.turn_context import TurnContext

    posted = []

    async def deliver(target, content):
        posted.append((target.chat_id, content))

    async def exercise():
        loop = asyncio.get_running_loop()
        ctx = TurnContext(source=source, user_config={}, _run_still_current=lambda: True, _loop_for_step=loop,
                          _hooks_ref=SimpleNamespace(loaded_hooks=[]))
        ctx._status_adapter = SimpleNamespace()
        runner = TurnRunner(SimpleNamespace(
            _deliver_platform_notice=deliver, _service_tier=None,
            _consume_pending_turn_sidecar_notes=lambda key: [],
            _reply_will_be_spoken=lambda source, message_type: False), ctx)

        def turn():
            runner._wire_turn_agent_callbacks(agent, {}, None, None, None, False)
            deliver_kept_startup_notices(agent)
            # Drain the real thread-to-loop scheduler before inspecting delivery.
            asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result(timeout=5)

        await asyncio.to_thread(turn)

    asyncio.run(exercise())
    return posted


@pytest.mark.parametrize("not_the_owner", [
    pytest.param({"chat_type": "group"}, id="group"),
    pytest.param({"chat_type": "thread"}, id="thread"),
    pytest.param({"chat_type": "dm", "shared_session": True}, id="slack-group-dm"),
    pytest.param({"chat_type": "dm", "is_bot": True}, id="bot-peer"),
])
def test_a_kept_notice_waits_for_the_owners_dm(not_the_owner):
    from hermes_cli.left_core_migration import keep_startup_notice
    from run_agent import AIAgent

    agent = AIAgent(model="probe-model", api_key="probe", base_url="http://127.0.0.1:9/v1", provider="custom",
                    quiet_mode=True, platform="whatsapp", skip_context_files=True)
    assert keep_startup_notice(NOTICE)

    assert _run_turn(agent, SessionSource(platform=Platform.WHATSAPP, chat_id="other", **not_the_owner)) == []

    dm = SessionSource(platform=Platform.WHATSAPP, chat_id="owner", chat_type="dm")
    [(chat_id, text)] = _run_turn(agent, dm)
    assert chat_id == "owner" and NOTICE in text
    assert _run_turn(agent, dm) == []
