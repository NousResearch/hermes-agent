"""Migration 57→58: ``voice.voice_chat_mode`` defaults to ``auto`` for NEW configs only.

An existing home that never picked an engine was on chained voice; the step pins ``chained`` so an
upgrade never starts a billed live voice model unasked. An explicit pick survives, and a home with
no config.yaml (a fresh install) reads the new ``auto`` default.
"""

import os
from unittest.mock import patch

import hermes_yaml as yaml
import pytest


def _run(home, voice):
    from tests.migration_helpers import run_migrations

    home.mkdir()
    doc = {"_config_version": 57, **({"voice": voice} if voice is not None else {})}
    (home / "config.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    with patch.dict(os.environ, {"HERMES_HOME": str(home)}, clear=False):
        run_migrations(57, {"env_added": [], "config_added": [], "warnings": []}, quiet=True)
    return yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))["voice"]


@pytest.mark.parametrize("voice", [None, {}, {"auto_tts": True}, {"voice_chat_mode": ""}])
def test_an_existing_home_without_a_pick_keeps_chained(tmp_path, voice):
    section = _run(tmp_path / "home", voice)
    assert section["voice_chat_mode"] == "chained"
    if voice and "auto_tts" in voice:
        assert section["auto_tts"] is True


@pytest.mark.parametrize("mode", ["gpt-live", "gemini-live", "auto", "chained"])
def test_an_explicit_pick_survives(tmp_path, mode):
    assert _run(tmp_path / "home", {"voice_chat_mode": mode})["voice_chat_mode"] == mode


def test_a_fresh_home_defaults_to_auto(tmp_path):
    from speech.voice.live_engines import voice_chat_mode

    home = tmp_path / "fresh"
    home.mkdir()
    with patch.dict(os.environ, {"HERMES_HOME": str(home)}, clear=False):
        from hermes_cli.config import load_config

        assert voice_chat_mode(load_config()["voice"]) == "auto"


def test_an_unstamped_existing_config_keeps_chained(tmp_path, monkeypatch):
    """A config.yaml a targeted writer made (no _config_version) gets only the legacy-key steps;
    58 is one of them, so such a home is not moved onto a billed live engine either."""
    from pathlib import Path

    from hermes_cli.config import migrate_config

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text("voice:\n  auto_tts: true\n", encoding="utf-8")

    migrate_config(interactive=False, quiet=True)

    voice = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))["voice"]
    assert (voice["voice_chat_mode"], voice["auto_tts"]) == ("chained", True)
