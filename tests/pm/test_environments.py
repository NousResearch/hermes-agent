import json
from pathlib import Path

import pytest


def test_recorded_venv_accepts_case_variant_of_install_root(tmp_path, monkeypatch):
    from pm import environments

    monkeypatch.delenv("HERMES_INSTALL_STATE_DIR", raising=False)
    state = tmp_path / "install"
    recorded = state / "environments" / "generation" / "venv"
    recorded.mkdir(parents=True)
    (recorded / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")

    (state / "facts.json").write_text(
        json.dumps({"packages": {"venv": {"environment": str(recorded)}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(environments, "install_state_dir", lambda project_root: state)

    # On a case-insensitive filesystem the recorded spelling can differ from the derived one:
    # the lexical check disagrees while both paths name the same directory.
    real_relative_check = Path.is_relative_to
    monkeypatch.setattr(
        Path,
        "is_relative_to",
        lambda self, other: False if self == recorded else real_relative_check(self, other),
    )

    assert environments._recorded_venv(tmp_path / "project") == recorded


def test_recorded_venv_still_refuses_an_environment_outside_the_install(tmp_path, monkeypatch):
    from pm import environments

    monkeypatch.delenv("HERMES_INSTALL_STATE_DIR", raising=False)
    state = tmp_path / "install"
    outside = tmp_path / "elsewhere" / "venv"
    outside.mkdir(parents=True)
    (outside / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    state.mkdir()
    (state / "facts.json").write_text(
        json.dumps({"packages": {"venv": {"environment": str(outside)}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(environments, "install_state_dir", lambda project_root: state)

    with pytest.raises(RuntimeError, match="outside this install"):
        environments._recorded_venv(tmp_path / "project")
