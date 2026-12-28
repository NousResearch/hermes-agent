"""``/model`` typed into a messaging chat while its reply runs lands at the next turn.

The running agent is never switched in place (the reply in flight keeps its route); the pick is the
chat's override, which the next turn builds from. ``--once`` keeps its mid-run refusal.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform
from gateway.slash_commands_model import _ModelSwitchContext
from hermes_cli.commands import resolve_command


def _runner(running: bool):
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    swapped = []
    runner._is_session_running = lambda session_key: running
    runner._switch_cached_agent_model = lambda *a, **k: swapped.append(a) or None
    runner._record_switch_metrics = lambda *a, **k: None
    runner._record_model_switch = AsyncMock(return_value=None)
    runner._model_switch_confirmation = AsyncMock(return_value="switched")
    return runner, swapped


@pytest.mark.asyncio
@pytest.mark.parametrize("running", [True, False])
async def test_a_running_reply_keeps_its_agent_and_the_pick_lands_next_turn(running):
    from agent.i18n import t

    runner, swapped = _runner(running)
    ctx = _ModelSwitchContext(session_key="telegram:c1", source=None, config_path=None, persist_global=False)
    result = SimpleNamespace(new_model="next-model", target_provider="custom")

    reply = await runner._commit_model_switch(result, ctx, source=SimpleNamespace(platform=Platform.TELEGRAM))

    runner._record_model_switch.assert_awaited_once()  # the override the next turn builds from
    assert bool(swapped) is not running
    assert reply.endswith(t("gateway.model.local_next_turn")) is running


@pytest.mark.asyncio
async def test_busy_model_dispatches_and_once_refuses():
    from agent.i18n import t

    runner, _ = _runner(True)
    runner._handle_model_command = AsyncMock(return_value="queued")
    cmd = resolve_command("model")
    source = SimpleNamespace(platform=Platform.TELEGRAM)

    def event(args):
        return SimpleNamespace(get_command_args=lambda: args, source=source)

    runner._async_profile_scope_for_source = lambda _s: _NullScope()
    assert await runner._dispatch_busy_slash_command(event("next-model"), cmd, "k", source) == "queued"
    assert await runner._dispatch_busy_slash_command(event("next-model --once"), cmd, "k", source) == t(
        "gateway.busy.reject_model")
    runner._handle_model_command.assert_awaited_once()


class _NullScope:
    async def __aenter__(self):
        return None

    async def __aexit__(self, *_):
        return False
