"""``register_command(followup=...)``: the optional acknowledgement a platform that defers slash commands
(Discord) keeps visible instead of deleting the deferred reply. Real plugin discovery from a temp ``HERMES_HOME``."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import hermes_yaml as yaml
import pytest

import hermes_cli.plugins as plugins_mod
from hermes_cli.commands import _plugin_command_followups

_BODY = (
    "def register(ctx):\n"
    "    ctx.register_command('ack-text', lambda raw: raw, description='d', followup='  On it  ')\n"
    "    ctx.register_command('ack-echo', lambda raw: raw, description='d', args_hint='<task>', followup=True)\n"
    "    ctx.register_command('ack-blank', lambda raw: raw, description='d', followup='   ')\n"
    "    ctx.register_command('ack-bad', lambda raw: raw, description='d', followup=3)\n"
    "    ctx.register_command('ack-none', lambda raw: raw, description='d')\n"
)


@pytest.fixture
def acks(monkeypatch):
    plugin_dir = Path(os.environ["HERMES_HOME"]) / "plugins" / "acks"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(yaml.safe_dump({"name": "acks"}), encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(_BODY, encoding="utf-8")
    (Path(os.environ["HERMES_HOME"]) / "config.yaml").write_text(
        yaml.safe_dump({"plugins": {"enabled": ["acks"]}}), encoding="utf-8")
    monkeypatch.setattr(plugins_mod, "_plugin_manager", plugins_mod.PluginManager())


def test_followup_is_stored_trimmed_text_or_true_and_absent_otherwise(acks, caplog):
    with caplog.at_level(logging.WARNING):
        plugins_mod.discover_plugins(force=True)
    commands = plugins_mod.get_plugin_commands()
    assert commands["ack-text"]["followup"] == "On it"
    assert commands["ack-echo"]["followup"] is True
    assert commands["ack-blank"]["followup"] is None
    assert commands["ack-none"]["followup"] is None
    assert commands["ack-bad"]["followup"] is None  # still registered, without an acknowledgement
    assert "followup must be text or True (got int)" in caplog.text


def test_followups_lists_only_commands_that_set_one(acks):
    plugins_mod.discover_plugins(force=True)
    assert _plugin_command_followups() == {"ack-text": "On it", "ack-echo": True}
