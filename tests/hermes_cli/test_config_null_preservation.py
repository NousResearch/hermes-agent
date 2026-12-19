"""An explicitly-written ``null`` is DATA, not a strip sentinel.

``_strip_default_values`` used ``None`` to mean "remove this key", so a key the
user authored as ``max_in_progress: null`` was thrown away by the next
full-document save (the gateway re-serialization path), and a declared-key gate
then re-reported it as undeclared forever. The sentinel must be a distinct
object, and a preserved null must survive a save/load round trip.
"""

import os
from unittest.mock import patch

import hermes_yaml as yaml
from hermes_cli.config import DEFAULT_CONFIG, load_config, save_config


def test_save_config_preserves_explicit_null(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "_config_version": DEFAULT_CONFIG["_config_version"],
                "kanban": {
                    "max_in_progress": None,
                    "max_in_progress_per_profile": None,
                },
            }
        ),
        encoding="utf-8",
    )

    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
        save_config(load_config())
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))

    assert raw["kanban"]["max_in_progress"] is None
    assert raw["kanban"]["max_in_progress_per_profile"] is None
