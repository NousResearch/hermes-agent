"""A plugin slash command registered with ``busy_policy="dispatch"`` runs while the chat's turn
does (a side thread beside the main turn), on both messaging busy paths; one registered without
it keeps main's behaviour (queued or read as a follow-up). The plugin loads through real discovery
from a temp ``HERMES_HOME``."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import AsyncMock

import hermes_yaml as yaml
import pytest

import gateway.run as gateway_run
import hermes_cli.plugins as plugins_mod
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource

_BODY = (
    "def register(ctx):\n"
    "    ctx.register_command('side-look', lambda raw: 'side: ' + raw, description='d', busy_policy='dispatch')\n"
    "    ctx.register_command('later', lambda raw: 'later: ' + raw, description='d')\n"
)


@pytest.fixture
def sidecar(monkeypatch):
    plugin_dir = Path(os.environ["HERMES_HOME"]) / "plugins" / "sidecar"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(yaml.safe_dump({"name": "sidecar"}), encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(_BODY, encoding="utf-8")
    (Path(os.environ["HERMES_HOME"]) / "config.yaml").write_text(
        yaml.safe_dump({"plugins": {"enabled": ["sidecar"]}}), encoding="utf-8")
    monkeypatch.setattr(plugins_mod, "_plugin_manager", plugins_mod.PluginManager())
    plugins_mod.discover_plugins(force=True)


def _event(text: str) -> MessageEvent:
    return MessageEvent(text=text, source=SessionSource(
        platform=Platform.TELEGRAM, user_id="u1", chat_id="c1", user_name="tester", chat_type="dm"))


@pytest.mark.asyncio
async def test_an_opted_in_plugin_command_runs_on_the_busy_fast_path(sidecar):
    """Telegram's underscored spelling included; the default command falls through untouched."""
    from hermes_cli.commands import should_bypass_active_session

    runner = object.__new__(gateway_run.GatewayRunner)
    runner.config = None
    runner._hm_run_plugin_handler = AsyncMock(side_effect=lambda handler, event, source: handler("x"))
    opted, default = _event("/side_look x"), _event("/later x")
    assert await runner._hm_busy_slash_or_photo(opted, opted.source, "k") == (True, "side: x")
    assert await runner._hm_busy_slash_or_photo(default, default.source, "k") == (False, None)
    # The adapter's own busy guard (non-shared-runtime adapters) lets the same command through.
    assert should_bypass_active_session("side_look") and not should_bypass_active_session("later")
