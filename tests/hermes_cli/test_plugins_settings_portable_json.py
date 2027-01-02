from __future__ import annotations

import json
from pathlib import Path

from hermes_cli.plugins_settings.fields import _portable_config_schema


def test_portable_config_schema_skips_corrupt_plugin_json(tmp_path: Path) -> None:
    (tmp_path / "plugin.json").write_text("{bad", encoding="utf-8")
    assert _portable_config_schema(tmp_path) is None


def test_portable_config_schema_handles_valid_and_missing_manifest(tmp_path: Path) -> None:
    assert _portable_config_schema(tmp_path) is None

    (tmp_path / "plugin.json").write_text(json.dumps({"name": "x"}), encoding="utf-8")
    assert _portable_config_schema(tmp_path) is None
