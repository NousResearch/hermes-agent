"""Regression tests proving CLI parser construction defers heavy subcommand imports."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFERRED_MODULES = (
    "hermes_cli.kanban",
    "hermes_cli.kanban_db",
    "hermes_cli.kanban_db_dispatch",
    "hermes_cli.kanban_db_notify",
    "tools.toolsets",
    "hermes_cli.bundles",
    "hermes_cli.moa_cmd",
    "hermes_cli.connectors_cmd",
    "hermes_cli.fallback_cmd",
    "hermes_cli.migrate",
    "agent.lsp.manager",
)


def _run_probe(code: str) -> None:
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"


def test_build_cli_parser_defers_heavy_subcommand_modules():
    """Building the top-level CLI parser must not eagerly import heavy handler modules,
    the Kanban DB stack, or run bundle directory scans on every CLI invocation."""
    probe = "\n".join([
        "import sys",
        "from hermes_cli.main import _build_cli_parser",
        "parser, _ = _build_cli_parser()",
        f"loaded = [m for m in {DEFERRED_MODULES!r} if m in sys.modules]",
        "assert not loaded, f'eagerly imported: {loaded}'",
        "for argv in (['bundles', 'list'], ['moa', 'list'], ['fallback', 'list'], "
        "['connectors', 'list'], ['migrate', 'xai'], ['kanban', 'list'], ['lsp', 'status']):",
        "    ns = parser.parse_args(argv)",
        "    assert callable(getattr(ns, 'func', None)), argv",
    ])
    _run_probe(probe)


def test_single_subcommand_parser_only_imports_target_subcommand():
    """Importing ``hermes_cli.main`` and building a single-subcommand parser must
    only load that subcommand's module — never unrelated subcommand builders."""
    probe = "\n".join([
        "import sys",
        "from hermes_cli.main import _build_cli_parser, cmd_status",
        "eager = [m for m in sys.modules if m.startswith('hermes_cli.subcommands.') and m != 'hermes_cli.subcommands._registry']",
        "assert not eager, f'importing main eagerly loaded subcommands: {eager}'",
        "parser, subparsers = _build_cli_parser(only_command='status')",
        "loaded_sub = sorted(m for m in sys.modules if m.startswith('hermes_cli.subcommands.') and m != 'hermes_cli.subcommands._registry')",
        "assert loaded_sub == ['hermes_cli.subcommands.status'], loaded_sub",
        "assert 'hermes_cli.kanban_parser' not in sys.modules",
        "assert 'agent.lsp.cli' not in sys.modules",
        "ns = parser.parse_args(['status'])",
        "assert ns.command == 'status' and ns.func is cmd_status",
    ])
    _run_probe(probe)


def test_single_subcommand_target_routing_rules(monkeypatch):
    """Verify unambiguous built-in routing and safe fallbacks to full parser."""
    from hermes_cli.main import _BUILTIN_SUBCOMMANDS, _build_cli_parser, _single_subcommand_target

    monkeypatch.setattr(sys, "argv", ["hermes", "--help"])

    assert _single_subcommand_target(["status"]) == "status"
    assert _single_subcommand_target(["status", "--help"]) == "status"
    assert _single_subcommand_target(["-m", "gpt-4", "gateway", "status"]) == "gateway"
    assert _single_subcommand_target(["-p", "coder", "kanban", "list"]) == "kanban"
    assert _single_subcommand_target(["gui"]) == "gui"
    assert _single_subcommand_target(["desktop"]) == "desktop"
    assert _single_subcommand_target(["learning"]) == "learning"
    assert _single_subcommand_target(["chat", "-q", "hi"]) == "chat"

    # Must fall back to full parser (None)
    for argv in (
        [],
        ["-h"],
        ["--help"],
        ["--he", "status"],
        ["-wh", "status"],
        ["-m", "gpt-4", "--help"],
        ["-V"],
        ["--version"],
        ["-c", "model"],
        ["--continue", "status"],
        ["--continue=foo", "status"],
        ["-r", "name", "kanban", "status"],
        ["--res", "model", "sessions", "list"],
        ["--toolset", "status", "gateway", "status"],
        ["-wm", "status", "gateway", "status"],
        ["completion", "bash"],
        ["help"],
        ["--", "status"],
        ["-z", "status"],
        ["unknown-plugin-cmd"],
    ):
        assert _single_subcommand_target(argv) is None, argv

    # Single source of truth: every registered subparser key is in _BUILTIN_SUBCOMMANDS.
    _, subparsers = _build_cli_parser()
    registered = set(subparsers.choices.keys())
    assert registered == (_BUILTIN_SUBCOMMANDS - {"help"})


def test_lazy_dispatch_preserves_ambiguous_option_values(monkeypatch):
    """Abbreviated options, short flag clusters, and multi-word --resume names
    must fall back to the full parser and select the real subcommand."""
    from hermes_cli.main import _build_cli_parser, _parse_cli_args, _single_subcommand_target

    monkeypatch.setattr(sys, "argv", ["hermes", "--help"])
    for argv, expected in (
        (["--toolset", "status", "gateway", "status"], "gateway"),
        (["-wm", "status", "gateway", "status"], "gateway"),
        (["-r", "name", "kanban", "status"], "status"),
        (["--res", "model", "sessions", "list"], "sessions"),
    ):
        parser, subs = _build_cli_parser(only_command=_single_subcommand_target(argv))
        assert _parse_cli_args(parser, subs, argv).command == expected


def test_kanban_constants_match_db_reexports():
    """``kanban_db*`` re-exports must be the exact same objects as ``kanban_constants``."""
    from hermes_cli import kanban_constants as kc
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as kbd
    from hermes_cli import kanban_db_notify as kbn

    assert kb.VALID_STATUSES is kc.VALID_STATUSES
    assert kb.VALID_INITIAL_STATUSES is kc.VALID_INITIAL_STATUSES
    assert kb.VALID_BLOCK_KINDS is kc.VALID_BLOCK_KINDS
    assert kb.VALID_SORT_ORDERS is kc.VALID_SORT_ORDERS
    assert kb.DEFAULT_CLAIM_TTL_SECONDS == kc.DEFAULT_CLAIM_TTL_SECONDS
    assert kbd.DEFAULT_FAILURE_LIMIT == kc.DEFAULT_FAILURE_LIMIT
    assert kbn._NOTIFY_DELIVERY_MODES is kc.NOTIFY_DELIVERY_MODES


def test_agent_lsp_lazy_lsp_service_export():
    """``from agent.lsp import LSPService`` keeps working via module __getattr__."""
    from agent.lsp import LSPService
    from agent.lsp.manager import LSPService as DirectLSPService

    assert LSPService is DirectLSPService


def test_speculative_parse_skips_unknown_command_hint_lookup(monkeypatch):
    """Speculative parse_cli_args attempts whose errors are discarded must not scan plugin-catalog."""
    from hermes_cli import _parser as parser_mod
    from hermes_cli import main

    hint_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        parser_mod, "_plugin_command_install_hint", lambda prog, val: hint_calls.append((prog, val)) or None
    )
    parser, subparsers = main._build_cli_parser(only_command="model")
    args = main._parse_cli_args(parser, subparsers, ["-c", "model"])
    assert args.continue_last == "model"
    assert hint_calls == []


@pytest.mark.parametrize("token", ["--help", "nonexistent-cmd"])
def test_top_level_diagnostics_need_only_command_registrations(token, monkeypatch, capsys):
    """Help and spelling hints must survive a broken nested command builder."""
    from hermes_cli import main
    from hermes_cli._parser import HermesArgumentParser

    monkeypatch.setattr(main, "_register_plugin_cli_commands", lambda sp: None)
    parser, subparsers = main._build_cli_parser()
    with pytest.raises(SystemExit) as expected:
        main._parse_cli_args(parser, subparsers, [token])
    output = capsys.readouterr()

    original = HermesArgumentParser.add_subparsers

    def guarded(self, **kwargs):
        if self.prog == "hermes config":
            pytest.fail("top-level diagnostics built config's nested arguments")
        return original(self, **kwargs)

    monkeypatch.setattr(HermesArgumentParser, "add_subparsers", guarded)
    index_parser, index_sub = main._build_cli_parser(index_only=True)
    with pytest.raises(SystemExit) as actual:
        main._parse_cli_args(index_parser, index_sub, [token])
    assert actual.value.code == expected.value.code
    assert capsys.readouterr() == output


def test_command_index_registers_exact_same_choices_and_help_rows_as_full_tree(monkeypatch):
    """Index-only construction must register every top-level choice and help row the full tree does."""
    from hermes_cli import main

    monkeypatch.setattr(main, "_register_plugin_cli_commands", lambda sp: None)
    _, full_sub = main._build_cli_parser()
    _, index_sub = main._build_cli_parser(index_only=True)
    assert set(index_sub.choices) == set(full_sub.choices)
    full_rows = [(a.dest, a.help) for a in full_sub._choices_actions]
    index_rows = [(a.dest, a.help) for a in index_sub._choices_actions]
    assert index_rows == full_rows
