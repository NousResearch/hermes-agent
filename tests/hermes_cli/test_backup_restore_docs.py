"""Regression test verifying update rollback docs match the backup CLI parser."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from hermes_cli.subcommands.backup import build_backup_parser

_ROOT = Path(__file__).resolve().parents[2]
_CLI_DOCS = (
    _ROOT / "apps" / "docs" / "content" / "en" / "reference" / "cli-commands.md",
    _ROOT / "apps" / "docs" / "content" / "zh-Hans" / "reference" / "cli-commands.md",
)


def test_backup_parser_rejects_removed_restore_state_subcommand():
    """``build_backup_parser`` only parses backup creation options."""
    parser = argparse.ArgumentParser(prog="hermes")
    build_backup_parser(
        parser.add_subparsers(dest="command"),
        cmd_backup=lambda _args: None,
    )

    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["backup", "restore", "--state", "pre-update"])
    assert exc.value.code == 2

    parsed = parser.parse_args(["backup", "--quick", "--label", "pre-update"])
    assert parsed.quick is True
    assert parsed.label == "pre-update"


@pytest.mark.parametrize("doc_path", _CLI_DOCS, ids=["en", "zh-Hans"])
def test_cli_reference_documents_supported_snapshot_rollback(doc_path: Path):
    """CLI reference points pairing snapshot rollback to the live slash command."""
    text = doc_path.read_text(encoding="utf-8")
    assert "hermes backup restore" not in text
    assert "/backup snapshot list" in text
    assert "/backup snapshot restore" in text
