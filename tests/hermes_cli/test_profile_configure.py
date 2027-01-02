"""``hermes profile configure`` resolves its target by name, not the active home.

The first cut resolved the target through the active ``HERMES_HOME``, so running
``configure default`` from inside a named profile rewrote that named profile's own
SOUL.md instead of the base home's. The handler now resolves by name like ``show``:
``default`` always means the base home; refusals match ``create``/``delete`` and the
gateway editor (user config ignored → refuse).
"""

from __future__ import annotations

import argparse
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_constants
from hermes_cli import profile_cmd
from hermes_cli.profiles import get_profile_dir
from hermes_cli.subcommands.profile import build_profile_parser

BOT_SOUL = "Bot persona: be terse.\n"
NEW_SOUL = "Replacement persona from the source file.\n"


@pytest.fixture
def two_homes(tmp_path, monkeypatch):
    """Base root ``<tmp>/.hermes`` plus a live named profile ``bot``, with the process
    running INSIDE bot (``HERMES_HOME`` points at the profile dir).

    ``config.yaml`` marks the base root as a real Hermes home (``_HERMES_HOME_MARKERS``),
    and the ``get_default_hermes_root`` memo is dropped because it caches the previous
    env answer. The resolution probes double as regression guards: with bot active,
    ``default`` must still resolve to the base root and ``bot`` to the profile dir.
    """
    root = tmp_path / ".hermes"
    root.mkdir()
    (root / "config.yaml").write_text("model:\n  default: probe-model\n", encoding="utf-8")
    bot = root / "profiles" / "bot"
    bot.mkdir(parents=True)
    (bot / "profile.yaml").write_text("name: bot\n", encoding="utf-8")
    (bot / "SOUL.md").write_text(BOT_SOUL, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(bot))
    monkeypatch.setattr(hermes_constants, "_default_hermes_root_memo", None)
    assert hermes_constants.get_default_hermes_root() == root
    assert get_profile_dir("default") == root
    assert get_profile_dir("bot") == bot
    return root, bot


def _args(profile_name: str, soul_file: str) -> SimpleNamespace:
    return SimpleNamespace(profile_name=profile_name, soul_file=soul_file)


def test_configure_default_targets_the_base_home_while_a_profile_is_active(
    two_homes, tmp_path
):
    """The flagged regression: ``default`` must never rewrite the active profile's soul."""
    root, bot = two_homes
    source = tmp_path / "new-soul.md"
    source.write_text(NEW_SOUL, encoding="utf-8")

    profile_cmd._profile_configure(_args("default", str(source)))

    assert (root / "SOUL.md").read_bytes() == NEW_SOUL.encode("utf-8")
    assert (bot / "SOUL.md").read_bytes() == BOT_SOUL.encode("utf-8")


def test_configure_bot_replaces_its_soul_strips_bom_and_preserves_mode(
    two_homes, tmp_path
):
    _, bot = two_homes
    (bot / "SOUL.md").chmod(0o600)
    source = tmp_path / "bom-soul.md"
    source.write_bytes(b"\xef\xbb\xbf" + NEW_SOUL.encode("utf-8"))

    profile_cmd._profile_configure(_args("bot", str(source)))

    assert (bot / "SOUL.md").read_bytes() == NEW_SOUL.encode("utf-8")
    assert stat.S_IMODE((bot / "SOUL.md").stat().st_mode) == 0o600


def test_unknown_profile_refused_naming_the_profile_not_the_source(
    two_homes, tmp_path, capsys
):
    root, bot = two_homes
    missing_source = tmp_path / "no-such-file.md"

    with pytest.raises(SystemExit) as excinfo:
        profile_cmd._profile_configure(_args("ghost", str(missing_source)))

    assert excinfo.value.code == 1
    out = capsys.readouterr().out
    assert "ghost" in out
    assert str(missing_source) not in out
    assert not (root / "profiles" / "ghost").exists()
    assert (bot / "SOUL.md").read_bytes() == BOT_SOUL.encode("utf-8")


def test_traversal_profile_id_refused_without_writes(two_homes, tmp_path):
    root, bot = two_homes
    source = tmp_path / "soul.md"
    source.write_text(NEW_SOUL, encoding="utf-8")

    with pytest.raises(SystemExit) as excinfo:
        profile_cmd._profile_configure(_args("../x", str(source)))

    assert excinfo.value.code == 1
    assert not (root / "x").exists()
    assert not (root / "profiles" / "x").exists()
    assert (bot / "SOUL.md").read_bytes() == BOT_SOUL.encode("utf-8")


def test_refuses_when_user_config_is_ignored(two_homes, tmp_path, monkeypatch, capsys):
    _, bot = two_homes
    monkeypatch.setenv("HERMES_IGNORE_USER_CONFIG", "1")
    source = tmp_path / "soul.md"
    source.write_text(NEW_SOUL, encoding="utf-8")

    with pytest.raises(SystemExit) as excinfo:
        profile_cmd._profile_configure(_args("bot", str(source)))

    assert excinfo.value.code == 1
    assert "ignored" in capsys.readouterr().out
    assert (bot / "SOUL.md").read_bytes() == BOT_SOUL.encode("utf-8")


def test_missing_source_leaves_existing_soul_untouched(two_homes, tmp_path):
    _, bot = two_homes
    missing = tmp_path / "vanished.md"

    with pytest.raises(SystemExit) as excinfo:
        profile_cmd._profile_configure(_args("bot", str(missing)))

    assert excinfo.value.code == 1
    assert (bot / "SOUL.md").read_bytes() == BOT_SOUL.encode("utf-8")


def test_parser_registers_configure_with_required_soul_file():
    parser = argparse.ArgumentParser("hermes")
    build_profile_parser(parser.add_subparsers(), cmd_profile=lambda a: None)

    args = parser.parse_args(["profile", "configure", "bot", "--soul-file", "x"])
    assert args.profile_action == "configure"
    assert args.profile_name == "bot"
    assert args.soul_file == "x"

    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["profile", "configure", "bot"])
    assert excinfo.value.code == 2

    assert profile_cmd.PROFILE_ACTIONS["configure"] is profile_cmd._profile_configure
