"""`hermes profile list` prints full model ids without truncation (#159994)."""

import argparse
from pathlib import Path

from hermes_cli import profile_cmd

LONG_MODEL = "some-provider/a-model-id-longer-than-the-old-column"


def test_long_model_id_is_not_truncated(tmp_path, monkeypatch, capsys):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(f"model:\n  default: {LONG_MODEL}\n", encoding="utf-8")

    profile_cmd._profile_list(argparse.Namespace())

    lines = capsys.readouterr().out.splitlines()
    header = next(line for line in lines if "Gateway" in line)
    row = next(line for line in lines if "default" in line)
    assert LONG_MODEL in row.split()
    assert row.index(LONG_MODEL) == header.index("Model")
    assert row.index(" stopped") + 1 == header.index("Gateway")
