"""The top-level parser's help text must not trip the wrong-profile fallback warning.

``main._apply_profile_override`` builds the parser (``top_level_value_flag_sets``) before it
re-homes the process to the sticky ``active_profile``; a help string that resolved the home through
``get_hermes_home()`` printed ``[HERMES_HOME fallback] ... wrong profile`` on every ``hermes``
command for users of ``hermes profile use`` (#112319, also reported in #112839).
"""

import subprocess
import sys
from pathlib import Path

import pytest

from tests.fixtures.child_env import hermes_child_env


@pytest.fixture
def sticky_profile_home(monkeypatch, tmp_path):
    import hermes_constants

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("HERMES_HOME", raising=False)
    root = tmp_path / ".hermes"
    monkeypatch.setattr(hermes_constants, "_get_platform_default_hermes_home", lambda: root)
    (root / "profiles" / "coder").mkdir(parents=True)
    (root / "active_profile").write_text("coder\n", encoding="utf-8")
    monkeypatch.setattr(hermes_constants, "_profile_fallback_warned", False)
    return root


def test_building_the_parser_before_the_profile_override_stays_silent(sticky_profile_home, capsys):
    from hermes_cli._parser import build_top_level_parser

    build_top_level_parser()

    assert "HERMES_HOME fallback" not in capsys.readouterr().err


def test_help_text_names_the_profile_config_once_the_process_is_re_homed(sticky_profile_home, monkeypatch):
    from hermes_cli._parser import _cfg_path

    monkeypatch.setenv("HERMES_HOME", str(sticky_profile_home / "profiles" / "coder"))

    assert _cfg_path() == "~/.hermes/profiles/coder/config.yaml"


def test_a_percent_in_the_home_still_builds_and_renders_the_parser(tmp_path, monkeypatch):
    """argparse %-formats help text; the home path is user data and must reach the help verbatim."""
    from hermes_cli._parser import build_top_level_parser
    from hermes_constants import display_hermes_home

    home = tmp_path / "100%d #x %(prog)s"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("COLUMNS", "1000")  # keep the path on one help line

    parser, _subparsers, chat_parser = build_top_level_parser()

    for rendered in (parser.format_help(), chat_parser.format_help()):
        assert f"Ignore {display_hermes_home(home)}/config.yaml and fall back" in rendered


@pytest.mark.parametrize("subdir", [None, "profiles/coder", "100% complete", "100%d #x %(prog)s"])
def test_hooks_help_follows_the_process_home(
    sticky_profile_home, monkeypatch, capsys, subdir
):
    from hermes_cli.main import _build_cli_parser

    if subdir:
        monkeypatch.setenv("HERMES_HOME", str(sticky_profile_home / subdir))
    monkeypatch.setenv("COLUMNS", "240")

    _, subparsers = _build_cli_parser(only_command="hooks")
    help_text = subparsers.choices["hooks"].format_help()

    assert "HERMES_HOME fallback" not in capsys.readouterr().err
    home = f"~/.hermes/{subdir}" if subdir else "~/.hermes"
    assert f"{home}/config.yaml" in help_text
    assert f"{home}/shell-hooks-allowlist.json" in help_text


def test_hooks_help_resolves_the_saved_profile_without_hermes_home(tmp_path):
    root = tmp_path / ("hermes" if sys.platform == "win32" else ".hermes")
    profile = root / "profiles" / "coder"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text("{}\n", encoding="utf-8")
    (root / "active_profile").write_text("coder\n", encoding="utf-8")
    env = hermes_child_env(
        lambda key: not key.startswith("HERMES_"),
        HOME=str(tmp_path), USERPROFILE=str(tmp_path), LOCALAPPDATA=str(tmp_path), COLUMNS="240",
    )

    result = subprocess.run(
        [sys.executable, "-m", "hermes_cli.main", "hooks", "--help"],
        cwd=Path(__file__).resolve().parents[2],
        env=env, capture_output=True, text=True, timeout=60, check=True,
    )

    assert "HERMES_HOME fallback" not in result.stderr
    assert f"~/{root.name}/profiles/coder/config.yaml" in result.stdout
    assert f"~/{root.name}/profiles/coder/shell-hooks-allowlist.json" in result.stdout
