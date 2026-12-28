"""Migration 63→64: a saved ``compression.hygiene_hard_message_limit: 400`` (the pre-June-2026 default) is
dropped so long chats compact on context size again; any other limit is the user's and survives."""

import os
from unittest.mock import patch

import hermes_yaml as yaml
import pytest


@pytest.mark.parametrize(("saved", "kept"), [(400, None), (250, 250), (5000, 5000)])
def test_only_the_old_default_message_limit_is_dropped(tmp_path, saved, kept):
    from tests.migration_helpers import run_migrations

    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(
        {"_config_version": 63, "compression": {"hygiene_hard_message_limit": saved, "threshold": 0.5}}), encoding="utf-8")
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}, clear=False):
        run_migrations(63, {"env_added": [], "config_added": [], "warnings": []}, quiet=True)
    section = yaml.safe_load(config.read_text(encoding="utf-8"))["compression"]
    assert section.get("hygiene_hard_message_limit") == kept
    assert section["threshold"] == 0.5
