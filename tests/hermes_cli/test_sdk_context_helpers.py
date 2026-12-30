"""Exercise the public context helpers directly and from an installed engine."""

import argparse
import os
import subprocess
import sys

import pytest

from agent import model_metadata
from agent.compaction import context_accounting
from hermes_cli.plugin_isolation import user_plugin_host
from hermes_cli.plugins_cmd import plugins_command
from hermes_cli.subcommands.plugins import build_plugins_parser
from hermes_sdk import context
from plugins.context_engine import load_context_engine
from session_rules import turns
from session_rules.turns import COMPRESSED_SUMMARY_METADATA_KEY, SUMMARY_PREFIX
from tests.hermes_cli.plugin_host_support import _home_with_plugins


_ENGINE = """
import os

from hermes_sdk import Plugin
from hermes_sdk.context import (
    ContextEngine,
    current_image_token_cost,
    estimate_messages_tokens_rough,
    split_user_originated_turn,
)


class HelperEngine(ContextEngine):
    name = "sdk-context-helpers"

    def update_from_response(self, usage):
        pass

    def should_compress(self, prompt_tokens=None):
        return False

    def compress(self, messages, current_tokens=None):
        return [live for message in messages if (live := split_user_originated_turn(message)[1])]

    def get_status(self):
        messages = [{"role": "user", "content": [{"type": "image_url"}]}]
        return {
            "pid": os.getpid(),
            "tokens": estimate_messages_tokens_rough(messages),
            "image_cost": current_image_token_cost(),
        }


plugin = Plugin()
plugin.provider(HelperEngine())
"""


def test_context_helper_imports_are_lazy():
    result = subprocess.run(
        [sys.executable, "-c", """
import sys
import hermes_sdk.context

assert not {
    "agent.context_engine", "agent.model_metadata", "agent.compaction.context_accounting",
    "agent.image_token_cost", "session_rules.turns",
} & sys.modules.keys()

from hermes_sdk.context import (
    current_image_token_cost, estimate_messages_tokens_rough, split_user_originated_turn,
)
"""],
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode == 0, result.stderr


def test_public_split_user_originated_turn():
    split = context.split_user_originated_turn
    assert split is turns.split_user_originated_turn
    row = {"role": "user", "content": "Please continue."}
    handoff, live = split(row)
    assert handoff is None and live == row and live is not row
    assert split({"role": "assistant", "content": "Done."}) == (None, None)

    summary = {"role": "user", "content": f"{SUMMARY_PREFIX}\nEarlier work.", COMPRESSED_SUMMARY_METADATA_KEY: True}
    handoff, live = split(summary)
    assert live is None and "Earlier work." in handoff["content"]


def test_public_estimate_messages_tokens_rough():
    estimate = context.estimate_messages_tokens_rough
    assert estimate is model_metadata.estimate_messages_tokens_rough
    assert estimate([]) == 0
    row = {"role": "user", "content": [{"type": "image_url"}]}
    with context_accounting.image_cost_context(500):
        low = estimate([row])
    with context_accounting.image_cost_context(700):
        assert estimate([row]) == low + 200


def test_public_current_image_token_cost():
    current = context.current_image_token_cost
    assert current is context_accounting.current_image_token_cost
    with context_accounting.image_cost_context(700):
        assert current() == 700
    assert current() == context_accounting.DEFAULT_IMAGE_TOKEN_COST


@pytest.fixture
def mode():
    return "in_process"


@pytest.fixture
def engine_dir(tmp_path, monkeypatch, mode):
    name = "sdk-context-helpers"
    home = _home_with_plugins(tmp_path, monkeypatch, {name: _ENGINE}, isolation=mode)
    folder = home / "plugins" / name
    (folder / "plugin.yaml").write_text(
        f"name: {name}\nversion: 1.0.0\ndescription: Context helper example\n",
        encoding="utf-8",
    )
    return folder


def test_plugin_validation_accepts_context_helpers(engine_dir, capsys):
    parser = argparse.ArgumentParser()
    build_plugins_parser(parser.add_subparsers(), cmd_plugins=plugins_command)
    args = parser.parse_args(["plugins", "validate", "--json", "--require-sdk", str(engine_dir)])
    with pytest.raises(SystemExit) as result:
        args.func(args)
    assert result.value.code == 0, capsys.readouterr().out


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_context_engine_calls_public_helpers(engine_dir, mode):
    try:
        engine = load_context_engine(engine_dir.name)
        assert engine is not None
        row = {"role": "user", "content": "Please continue."}
        assert engine.compress([row, {"role": "assistant", "content": "Done."}]) == [row]
        with context_accounting.image_cost_context(700):
            status = engine.get_status()
        assert (status["pid"] == os.getpid()) is (mode == "in_process")
        # The learned cost is bound in Hermes' process only.
        assert status["image_cost"] == (700 if mode == "in_process" else context_accounting.DEFAULT_IMAGE_TOKEN_COST)
        assert status["tokens"] > status["image_cost"]
    finally:
        host = user_plugin_host()
        if host is not None:
            host.shutdown()
