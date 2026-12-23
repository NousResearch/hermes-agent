"""A full backup taken while a profile create or import is still staging (``profiles/.<name>.staging-*``,
published by one rename) neither archives that tree nor, from an older archive that has it, restores it."""

from __future__ import annotations

import zipfile
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import pytest

STAGES = (".newbot.staging-4242", ".imported.staging-k3j9x_q1")  # create's (pid) and import's (tempfile) names


@pytest.fixture()
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    (home / "profiles" / "live").mkdir(parents=True)
    (home / "config.yaml").write_text("model: {}\n")
    (home / "profiles" / "live" / "config.yaml").write_text("model: {}\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def test_a_backup_skips_a_profile_still_staging(root, tmp_path):
    from hermes_cli.backup import _iter_backup_files
    for stage in STAGES:
        (root / "profiles" / stage / "memories").mkdir(parents=True)
        (root / "profiles" / stage / "config.yaml").write_text("model: {}\n")
        (root / "profiles" / stage / "memories" / "MEMORY.md").write_text("m\n")
    rels = {rel.as_posix() for _, rel in _iter_backup_files(root, tmp_path / "out.zip")}
    assert rels == {"config.yaml", "profiles/live/config.yaml"}


@pytest.mark.parametrize("keep_host", [False, True])
def test_a_restore_leaves_out_an_archived_staging_tree(root, tmp_path, monkeypatch, capsys, keep_host):
    from hermes_cli import backup
    archive = tmp_path / "old.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("config.yaml", "model: {}\n")
        zf.writestr("profiles/live/SOUL.md", "s\n")
        zf.writestr("gateway_state.json", "{}")
        for stage in STAGES:
            zf.writestr(f"profiles/{stage}/config.yaml", "model: {}\n")
            zf.writestr(f"profiles/{stage}/gateway_state.json", "{}")
            zf.writestr(f"profiles/{stage}/{stage[1:].split('.')[0]}/state.db", "")  # an import's nested db
    import hermes_cli.gateway as gw
    import hermes_cli.gateway_setup_service as svc
    with patch.object(svc, "ensure_gateway_service", lambda **_k: False), \
         patch.object(gw, "_is_service_running", lambda: False):
        backup.run_import(Namespace(zipfile=str(archive), force=True, keep_host=keep_host))
    assert (root / "profiles" / "live" / "SOUL.md").is_file()
    assert not any((root / "profiles" / stage).exists() for stage in STAGES)
    # The summary's "Preserved" list names this host's runtime state, never a staging member it left out.
    out = capsys.readouterr().out
    assert "Preserved 1 runtime state file(s)" in out and "    gateway_state.json\n" in out
    assert ".staging-" not in out
