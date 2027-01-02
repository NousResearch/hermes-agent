"""`voice.long_reply_words` reaches the Desktop renderer through the config the web server serves.

The Desktop voice reply cap (apps/desktop/src/lib/voice-reply-length.ts) reads the key from
`/api/config`, which merges DEFAULT_CONFIG — so an untouched install reports the backend default
(60) and a configured value overrides it. Invariant test through the loader the consuming
surface uses.
"""

import os
from unittest.mock import patch

import hermes_yaml as yaml

from hermes_cli.config import load_config


def _load_with(home, config_text):
    (home / "config.yaml").write_text(config_text, encoding="utf-8")
    with patch.dict(os.environ, {"HERMES_HOME": str(home)}):
        return load_config()


def test_default_is_sixty_words(tmp_path):
    config = _load_with(tmp_path, "")

    assert config["voice"]["long_reply_words"] == 60


def test_configured_value_overrides_the_default(tmp_path):
    config = _load_with(tmp_path, yaml.safe_dump({"voice": {"long_reply_words": 0}}))

    assert config["voice"]["long_reply_words"] == 0


def test_zero_means_read_the_whole_answer(tmp_path):
    # 0 is the "no cut" sentinel: the loader must hand it through, not drop it as falsy.
    config = _load_with(tmp_path, "voice:\n  long_reply_words: 0\n")

    assert config["voice"]["long_reply_words"] == 0