"""Migration 60→61: GPT-Live on Nous credits runs gpt-live-1.2; an OpenAI key keeps gpt-live-1.1.

Contract: ``voice.gpt_live.model`` unset picks the model per credential; a saved
``gpt-live-1.1`` (the old default, written by full-config saves) is dropped so a Nous call moves to
gpt-live-1.2 while a key call keeps gpt-live-1.1; any other saved model is the user's and applies on
both. Driven through ``run_migrations`` and the real session builder against a temp home.
"""

import os
from unittest.mock import patch

import hermes_yaml as yaml
import pytest


@pytest.mark.parametrize("saved, nous, key", [
    ("gpt-live-1.1", "gpt-live-1.2", "gpt-live-1.1"),
    ("gpt-live-1", "gpt-live-1.2", "gpt-live-1.1"),
    ("gpt-live-1.2", "gpt-live-1.2", "gpt-live-1.2"),
    ("my-azure-live-deployment", "my-azure-live-deployment", "my-azure-live-deployment"),
])
def test_a_saved_default_follows_the_credential_and_a_pick_applies_everywhere(tmp_path, saved, nous, key):
    from speech.voice import live, live_auth
    from tests.migration_helpers import run_migrations

    (tmp_path / "config.yaml").write_text(yaml.safe_dump({
        "_config_version": 58,
        "voice": {"voice_chat_mode": "gpt-live", "gpt_live": {"auth": "auto", "model": saved, "voice": "cedar"}},
    }), encoding="utf-8")
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}, clear=False):
        run_migrations(58, {"env_added": [], "config_added": [], "warnings": []}, quiet=True)
        assert live.build_session_config(kind=live_auth.KIND_NOUS)["model"] == nous
        assert live.build_session_config(kind=live_auth.KIND_API_KEY)["model"] == key
        assert live.build_session_config(kind=live_auth.KIND_SUBSCRIPTION)["model"] == live.CHATGPT_LIVE_MODEL
