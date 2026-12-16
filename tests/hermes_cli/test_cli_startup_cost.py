"""Startup-cost guards for the ``hermes`` CLI parser build."""
import argparse
import gettext
import subprocess
import sys
import textwrap

import pytest

from hermes_cli.argparse_speed import memoize_argparse_gettext


@pytest.fixture
def plain_hooks(monkeypatch):
    """Start each test from argparse's own (unwrapped) translation hooks; restored afterwards."""
    for name in ("_", "ngettext"):
        hook = vars(argparse)[name]
        monkeypatch.setitem(vars(argparse), name, getattr(hook, "__wrapped__", hook))


def test_memoize_wraps_once_and_is_idempotent(plain_hooks):
    assert memoize_argparse_gettext() is True
    wrapped = vars(argparse)["_"]
    assert hasattr(wrapped, "cache_info") and hasattr(vars(argparse)["ngettext"], "cache_info")
    assert memoize_argparse_gettext() is False
    assert vars(argparse)["_"] is wrapped  # never double-wrapped


def test_memoized_hooks_translate_identically(plain_hooks):
    memoize_argparse_gettext()
    assert vars(argparse)["_"]("usage: ") == gettext.gettext("usage: ")
    assert vars(argparse)["ngettext"]("a %s", "b %s", 2) == gettext.ngettext("a %s", "b %s", 2)


def test_memoized_hooks_collapse_repeat_lookups(monkeypatch):
    calls = []
    monkeypatch.setitem(vars(argparse), "_", lambda s: calls.append(s) or s)
    monkeypatch.setitem(vars(argparse), "ngettext", vars(argparse)["ngettext"])
    memoize_argparse_gettext()
    for _ in range(50):
        argparse.ArgumentParser(prog="x")
    assert calls and len(calls) == len(set(calls))  # each distinct string translated once


def test_parser_build_installs_memoization_and_help_is_unchanged():
    """The memoized build's help is byte-identical to a build with argparse's own hooks."""
    code = textwrap.dedent("""
        import argparse, sys
        if sys.argv[1] == "plain":
            import hermes_cli.argparse_speed as speed
            speed.memoize_argparse_gettext = lambda: False
            import hermes_cli._parser as p
            p.memoize_argparse_gettext = speed.memoize_argparse_gettext
        from hermes_cli.main import _build_cli_parser
        parser, _ = _build_cli_parser()
        print(hasattr(vars(argparse)["_"], "cache_info"))
        print(parser.format_help())
    """)
    runs = {mode: subprocess.run([sys.executable, "-c", code, mode], capture_output=True, text=True,
                                 timeout=120, check=False) for mode in ("plain", "fast")}
    for out in runs.values():
        assert out.returncode == 0, out.stderr
    plain_flag, plain_help = runs["plain"].stdout.split("\n", 1)
    fast_flag, fast_help = runs["fast"].stdout.split("\n", 1)
    assert (plain_flag, fast_flag) == ("False", "True")
    assert fast_help == plain_help


def test_parser_build_skips_heavy_modules():
    """Registering subcommands must not import the modules only their handlers need."""
    code = textwrap.dedent("""
        import sys
        from hermes_cli.main import _build_cli_parser
        _build_cli_parser()
        heavy = ["tools.user_device", "hermes_cli.kanban_db", "rich.console", "agent.transports.codex"]
        print(",".join(m for m in heavy if m in sys.modules))
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                         check=False)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == ""
