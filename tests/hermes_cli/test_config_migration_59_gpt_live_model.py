"""Migration 58→59: GPT-Live moves to gpt-live-1.1 (OpenAI lists gpt-live-1 as deprecated).

Contract: a fresh home calls the vendor's current id on both credential paths; a saved
``voice.gpt_live.model: gpt-live-1`` (the old default, written by full-config saves) is dropped so
the call follows the current default; any other model the user picked survives. Driven through
``run_migrations`` and the real session builder against a temp home.
"""

import os
from unittest.mock import patch

import hermes_yaml as yaml
import pytest


def _session_model(home):
    from speech.voice import live

    with patch.dict(os.environ, {"HERMES_HOME": str(home)}):
        return live.build_session_config()["model"]


def _migrate(home, model):
    from tests.migration_helpers import run_migrations

    home.mkdir()
    (home / "config.yaml").write_text(yaml.safe_dump({
        "_config_version": 58,
        "voice": {"voice_chat_mode": "gpt-live", "gpt_live": {"auth": "auto", "model": model, "voice": "cedar"}},
    }), encoding="utf-8")
    with patch.dict(os.environ, {"HERMES_HOME": str(home)}, clear=False):
        run_migrations(58, {"env_added": [], "config_added": [], "warnings": []}, quiet=True)
    return yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))["voice"]["gpt_live"]


def test_a_fresh_home_calls_the_current_gpt_live_model_on_both_paths(tmp_path):
    """https://developers.openai.com/api/docs/models/gpt-live-1.1 (API key) and openai/codex
    ``DEFAULT_FRAMELESS_REALTIME_MODEL`` (ChatGPT sign-in)."""
    from speech.voice import live

    (tmp_path / "config.yaml").write_text("voice:\n  voice_chat_mode: gpt-live\n", encoding="utf-8")
    assert _session_model(tmp_path) == "gpt-live-1.1"
    assert live.CHATGPT_LIVE_MODEL == "gpt-live-1.1-codex"


def test_the_saved_old_default_follows_the_current_model(tmp_path):
    from hermes_cli.config import DEFAULT_CONFIG

    home = tmp_path / "seeded"
    section = _migrate(home, "gpt-live-1")
    assert "model" not in section and section["voice"] == "cedar"
    assert _session_model(home) == DEFAULT_CONFIG["voice"]["gpt_live"]["model"]


@pytest.mark.parametrize("model", ["gpt-live-1.1", "my-azure-live-deployment"])
def test_a_model_the_user_picked_survives(tmp_path, model):
    home = tmp_path / "pinned"
    assert _migrate(home, model)["model"] == model
    assert _session_model(home) == model
