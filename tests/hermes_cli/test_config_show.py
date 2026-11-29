"""Regression coverage for ``hermes config show`` compression output (#161421)."""
import argparse

import pytest

from hermes_cli.config import config_command
from hermes_constants import get_hermes_home


def _compression_lines(capsys, compression_yaml: str) -> list[str]:
    (get_hermes_home() / "config.yaml").write_text(
        "compression:\n  target_ratio: 0.35\n" + compression_yaml, encoding="utf-8")
    config_command(argparse.Namespace(config_command="show"))
    section = capsys.readouterr().out.split("◆ Context Compression", 1)[1].split("◆", 1)[0]
    return [" ".join(line.split()) for line in section.splitlines() if line.strip()]


@pytest.mark.parametrize("compression_yaml", ["", "  tail_mode: unknown\n"], ids=["omitted", "unknown"])
def test_lean_tail_mode_hides_target_ratio(capsys, compression_yaml):
    lines = _compression_lines(capsys, compression_yaml)
    assert not any(line.startswith("Target ratio:") for line in lines)
    assert "Tail mode: lean" in lines


def test_legacy_tail_mode_shows_target_ratio(capsys):
    lines = _compression_lines(capsys, "  tail_mode: ' Legacy '\n")
    assert "Tail mode: legacy" in lines
    assert "Target ratio: 35% of threshold preserved" in lines
