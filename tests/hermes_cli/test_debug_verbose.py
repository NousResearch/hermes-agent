"""Parser-to-router tests for ``hermes debug verbose`` with seeded profile data."""

from __future__ import annotations

import pytest

from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session


@pytest.fixture()
def profile_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def _run_debug_cli(argv):
    """Parse argv through the real debug subparser and invoke its router."""
    from hermes_cli._parser import build_top_level_parser
    from hermes_cli.debug import run_debug
    from hermes_cli.subcommands.debug import build_debug_parser

    parser, subparsers, _chat_parser = build_top_level_parser()
    build_debug_parser(subparsers, cmd_debug=run_debug)
    args = parser.parse_args(argv)
    assert args.func is run_debug
    args.func(args)
    return args


def test_parser_to_router_renders_seeded_config_session_memory_and_tools(profile_home, capsys):
    home = profile_home
    (home / "config.yaml").write_text(
        "model:\n"
        "  provider: openrouter\n"
        "  default: test/verbose-model\n"
        "display:\n"
        "  skin: mono\n"
        "terminal:\n"
        "  backend: docker\n"
        "plugins:\n"
        "  enabled: false\n",
        encoding="utf-8",
    )
    memories = home / "memories"
    memories.mkdir()
    (memories / "MEMORY.md").write_text("Agent notes\n", encoding="utf-8")
    (memories / "USER.md").write_text("User profile\n", encoding="utf-8")
    (memories / "MEMORY.md.lock").write_text("", encoding="utf-8")

    with open_persistence(profile_scope(home=home)) as store:
        seed_session(store, "verbose-session-1", "cli", title="First")
        seed_session(store, "verbose-session-2", "cli", title="Second")

    args = _run_debug_cli(["debug", "verbose", "--sections", "config,session,memory,tools"])
    out = capsys.readouterr().out

    assert args.debug_command == "verbose"
    assert args.sections == "config,session,memory,tools"
    assert "HERMES AGENT VERBOSE REPORT" in out
    assert "model.provider: openrouter" in out
    assert "model.default: test/verbose-model" in out
    assert "display.skin: mono" in out
    assert "terminal.backend: docker" in out
    assert "plugins.enabled: False" in out
    assert "Total sessions: 2" in out
    assert "Memory files: 2" in out
    assert "Documents: MEMORY.md, USER.md" in out
    assert "MEMORY.md.lock" not in out
    assert "Total registered:" in out
    assert "Providers" not in out


def test_parser_to_router_reports_absent_config_key_explicitly(profile_home, capsys):
    home = profile_home
    (home / "config.yaml").write_text(
        "model:\n"
        "  provider: openrouter\n",
        encoding="utf-8",
    )

    _run_debug_cli(["debug", "verbose", "--sections", "config"])
    out = capsys.readouterr().out

    assert "model.provider: openrouter" in out
    assert "model.default: (not set)" in out
    assert "display.skin: default" in out
    assert "terminal.backend: local" in out
    assert "plugins.enabled: (not set)" in out


def test_parser_to_router_unknown_section_exits_with_error(profile_home, capsys):
    _run_debug_cli(["debug", "verbose", "--sections", "bogus"])
    out = capsys.readouterr().out

    assert "Unknown sections: bogus" in out
    assert "HERMES AGENT VERBOSE REPORT" not in out
