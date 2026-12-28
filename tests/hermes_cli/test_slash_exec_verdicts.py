"""The owner's slash.exec verdicts reach the clients truthfully: the catalog's ``slash_exec`` and the
committed dump the client tests read (apps/shared/src/slash-exec-verdicts.json)."""

import importlib.util
import json
from pathlib import Path

from gateway.session_commands import command_verdict
from hermes_cli.commands import COMMAND_REGISTRY

ROOT = Path(__file__).resolve().parents[2]


def _dump():
    spec = importlib.util.spec_from_file_location("dump_slash_exec_verdicts", ROOT / "scripts" / "dump_slash_exec_verdicts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_catalog_slash_exec_is_the_owners_verdict_for_every_registry_name():
    """Ink offers a registry command only when it runs it itself or ``slash_exec`` is true, so the flag
    must be the owner's own verdict on every name and alias: true for a command slash.exec refuses
    would offer a refusal (/handoff, /worktree, /export), false would hide one that runs."""
    from tui_gateway.command_discovery import command_catalog
    commands = command_catalog(load_cfg=dict)["commands"]
    wrong = {f"/{key}": commands[f"/{key}"].get("slash_exec")
             for cmd in COMMAND_REGISTRY for key in (cmd.name, *cmd.aliases)
             if commands[f"/{key}"].get("slash_exec") is not (command_verdict(cmd.name) != "refused")}
    assert not wrong, wrong


def test_committed_verdict_dump_matches_the_owner():
    """The ui-tui and desktop tests check every offered command against this dump; editing the
    gateway's verdict tables without re-running scripts/dump_slash_exec_verdicts.py is drift."""
    dump = _dump()
    committed = json.loads(dump.OUT.read_text(encoding="utf-8-sig"))
    assert committed == dump.verdicts(), "run scripts/dump_slash_exec_verdicts.py"
