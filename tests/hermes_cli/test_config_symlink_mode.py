"""Symlinked config.yaml: the deployment that made the link owns the target's mode.

chmod follows a symlink, so hardening $HERMES_HOME/config.yaml re-tightens the
*target* — the real file a deployment keeps elsewhere (e.g. version-controlled)
and links in, relying on its own mode (e.g. 0640 group-readable). save_config
therefore preserves an existing target's mode, but still hardens a target the
write itself creates (dangling link), whose mode nobody chose. Callers that do
not opt in (browser snapshots holding Cookies/Login Data, cron, backups) keep
the unconditional 0600 tightening.
"""

import os
from unittest.mock import patch

import pytest
import hermes_yaml as yaml

from hermes_cli.config import _secure_file, load_config, save_config


@pytest.fixture(autouse=True)
def _not_managed_or_container():
    with patch("hermes_cli.config.is_managed", return_value=False), patch(
        "hermes_cli.config._container_or_chmod_skipped", return_value=False
    ):
        yield


def _mode(path):
    return path.stat().st_mode & 0o777


def _save_one(tmp_path):
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
        config = load_config()
        config["model"] = "test/symlink-model"
        save_config(config)


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes")
def test_save_config_keeps_existing_symlink_target_mode(tmp_path):
    target = tmp_path / "repo-config.yaml"
    target.write_text("model: old\n", encoding="utf-8")
    os.chmod(target, 0o640)
    (tmp_path / "config.yaml").symlink_to(target)

    _save_one(tmp_path)

    assert _mode(target) == 0o640
    with open(target, encoding="utf-8") as f:
        assert yaml.safe_load(f)["model"] == "test/symlink-model"


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes")
def test_save_config_hardens_target_created_through_dangling_link(tmp_path):
    target = tmp_path / "repo-config.yaml"
    (tmp_path / "config.yaml").symlink_to(target)

    _save_one(tmp_path)

    assert _mode(target) == 0o600


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes")
def test_secure_file_without_opt_in_tightens_symlink_target(tmp_path):
    target = tmp_path / "snapshot-file"
    target.write_text("secret\n", encoding="utf-8")
    os.chmod(target, 0o644)
    link = tmp_path / "linked-file"
    link.symlink_to(target)

    _secure_file(link)

    assert _mode(target) == 0o600
