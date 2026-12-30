"""`hermes profile list` and `doctor` print full model ids without truncation (#159994)."""

import argparse
from pathlib import Path

import hermes_constants
from hermes_cli import doctor_state, gateway_migrate, profile_cmd

LONG_MODEL = "some-provider/a-model-id-longer-than-the-old-column"
SHORT_MODEL = "short/m1"
LONG_DIST_NAME = "very-long-distribution-package-name"
LONG_DIST_VERSION = "2026.12.29"
LONG_DIST = f"{LONG_DIST_NAME}@{LONG_DIST_VERSION}"


def test_long_model_id_is_not_truncated(tmp_path, monkeypatch, capsys):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(hermes_constants, "_default_hermes_root_memo", None)
    (home / "config.yaml").write_text(f"model:\n  default: {LONG_MODEL}\n", encoding="utf-8")

    worker = home / "profiles" / "worker"
    worker.mkdir(parents=True)
    (worker / "config.yaml").write_text(f"model:\n  default: {SHORT_MODEL}\n", encoding="utf-8")
    (worker / "distribution.yaml").write_text(
        f"name: {LONG_DIST_NAME}\nversion: '{LONG_DIST_VERSION}'\n",
        encoding="utf-8",
    )

    profile_cmd._profile_list(argparse.Namespace())

    lines = capsys.readouterr().out.splitlines()
    header = next(line for line in lines if "Gateway" in line)
    default_row = next(line for line in lines if "default" in line)
    worker_row = next(line for line in lines if "worker" in line)

    assert LONG_MODEL in default_row.split()
    assert default_row.index(LONG_MODEL) == header.index("Model")
    assert worker_row.index(SHORT_MODEL) == header.index("Model")
    assert default_row.index(" stopped") + 1 == header.index("Gateway")
    assert worker_row.index(" stopped") + 1 == header.index("Gateway")
    assert LONG_DIST in worker_row.split()


def test_doctor_profile_summary_preserves_long_model_id(tmp_path, monkeypatch, capsys):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(hermes_constants, "_default_hermes_root_memo", None)
    monkeypatch.setattr(gateway_migrate, "duplicate_credential_findings", list)

    named = home / "profiles" / "longmodel"
    named.mkdir(parents=True)
    (named / "config.yaml").write_text(f"model:\n  default: {LONG_MODEL}\n", encoding="utf-8")

    doctor_state._check_profiles(False)

    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if "longmodel:" in ln)
    assert LONG_MODEL in line
