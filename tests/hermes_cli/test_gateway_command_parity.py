"""The gateway command parity table is generated from the code and must be regenerated with it."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _generator():
    spec = importlib.util.spec_from_file_location("gen_gateway_command_parity",
                                                  ROOT / "scripts" / "gen_gateway_command_parity.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_committed_parity_table_matches_every_client_verdict():
    """A command whose gateway verdict, classic route, Ink/Desktop/ACP handling or port note
    changes without re-running the generator is drift; every registry command has a row."""
    gen = _generator()
    rendered = gen.render()
    assert gen.OUT.read_text(encoding="utf-8-sig") == rendered, (
        "website/docs/developer-guide/gateway-command-parity.md is stale — run "
        "scripts/gen_gateway_command_parity.py")
    from hermes_cli.commands import COMMAND_REGISTRY
    rows = [line for line in rendered.splitlines() if line.startswith("| `/")]
    assert len(rows) == len(COMMAND_REGISTRY)
    # Per-session settings run their gateway handler for a local session (an admission-fenced control;
    # tests/gateway/test_session_setting_commands.py proves each lands on the session).
    for name in gen.TOGGLES:
        row = next(line for line in rows if line.startswith(f"| `/{name}`"))
        assert row.split(" | ")[1] == "control" and "per-session setting (gateway handler)" in row, row


def test_tui_catalog_marks_exactly_the_registry_commands_the_owner_refuses():
    """Ink offers a registry command only when it handles it itself or the catalog's ``slash_exec``
    says the shared gateway runs it (ui-tui/src/app/slashOffer.ts). For every command Ink has no
    handler for, that flag must match what the owner's slash.exec does with it: true would offer a
    refusal (/handoff, /worktree, /export were completed, then refused), false would hide a command
    that runs."""
    from hermes_cli.commands import COMMAND_REGISTRY
    from tui_gateway.command_discovery import command_catalog
    gen = _generator()
    ink, served = gen._ink_commands(), gen._served_methods()
    catalog = command_catalog(load_cfg=dict)
    wrong = {}
    for cmd in COMMAND_REGISTRY:
        if any(name in ink for name in (cmd.name, *cmd.aliases)):
            continue  # Ink's own handler runs it (ui-tui/src/__tests__/useCompletion.test.ts)
        runs = gen.ink_cell(cmd, gen.gateway_cell(cmd.name), ink, served) != "slash.exec: refused"
        if catalog["commands"][f"/{cmd.name}"].get("slash_exec", True) != runs:
            wrong[cmd.name] = runs
    assert not wrong, wrong


def test_desktop_offers_no_registry_command_it_then_refuses():
    """A command with no ``desktop=`` reason is offered in the desktop popover; the route it then
    takes must run (/prompt, /battery, /focus, /tools, /subscription and the messaging-only
    /pause, /mute, /topic, /start, /discard were offered and refused by slash.exec)."""
    from hermes_cli.commands import COMMAND_REGISTRY
    gen = _generator()
    specs, served = gen._desktop_specs(), gen._served_methods()
    refused = [cmd.name for cmd in COMMAND_REGISTRY
               if cmd.name != "platform"  # merged into /platforms in its own change
               and gen.desktop_cell(cmd, gen.gateway_cell(cmd.name), specs, served) == "slash.exec: refused"]
    assert not refused, refused
    for name in ("sethome", "restart"):  # messaging-only: say so, not "use the terminal"
        assert next(c for c in COMMAND_REGISTRY if c.name == name).desktop == "messaging"


def test_acp_column_is_the_table_acp_dispatch_reads(monkeypatch):
    """ACP's routes have one source (``acp_adapter.gateway_commands.ROUTES``): a route it changes
    changes the documented cell, and a command it drops falls back to the owner's ``slash.exec``."""
    from acp_adapter import gateway_commands
    gen = _generator()
    assert gen.acp_cell('undo', 'refused') == gateway_commands.ROUTES['undo'][0]
    monkeypatch.setitem(gateway_commands.ROUTES, 'undo', ('moved route', gateway_commands.ROUTES['undo'][1]))
    assert gen.acp_cell('undo', 'refused') == 'moved route'
    monkeypatch.delitem(gateway_commands.ROUTES, 'undo')
    assert gen.acp_cell('undo', 'refused') == 'slash.exec: refused'
