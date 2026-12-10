"""Exercise saving a universal card through the vault CLI."""

import argparse
import json

from agent.vault_backends.local import LocalLoginBackend
from agent.vault_store import get_vault_store
from hermes_cli.vault import register_cli, vault_command
from tools.browser_vault_tool import _handle_vault


def test_save_payment_without_an_origin(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("agent.vault_backends.enabled_backends", lambda: [LocalLoginBackend()])
    visible = iter(["Synthetic test card", ""])
    hidden = iter(["4111111111111111", "", "07", "2029", "987", ""])
    monkeypatch.setattr("builtins.input", lambda _: next(visible))
    monkeypatch.setattr("getpass.getpass", lambda _: next(hidden))

    parser = argparse.ArgumentParser()
    register_cli(parser)
    vault_command(parser.parse_args(["add", "--kind", "payment"]))
    card, = get_vault_store().list_items()
    assert card.origin is None and card.kind == "payment"

    listing = _handle_vault({"action": "list"})
    item, = json.loads(listing)["items"]
    assert item["handle"] == card.id and item["available"] is True
    assert "two_factor" not in item
    assert "4111111111111111" not in listing + capsys.readouterr().out
