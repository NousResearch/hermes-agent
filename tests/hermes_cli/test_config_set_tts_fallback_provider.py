"""``tts.fallback_provider`` must be a recognized config key (no warning).

Regression test: ``hermes config set tts.fallback_provider edge`` used to print
"not a recognized config key — Did you mean tts.provider" because the key was
read by tts_tool.py but not registered in config_defaults.py.
"""

import hermes_yaml as yaml
import pytest

from hermes_cli.config import set_config_value


@pytest.fixture
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def test_tts_fallback_provider_no_warning(_home, capsys):
    """``config set tts.fallback_provider edge`` must not emit an unknown-key notice."""
    set_config_value("tts.fallback_provider", "edge")
    captured = capsys.readouterr()
    assert "not a recognized config key" not in captured.out
    assert "not a recognized config key" not in captured.err


def test_tts_fallback_provider_value_persisted(_home, capsys):
    """The value is saved to config.yaml."""
    set_config_value("tts.fallback_provider", "edge")
    data = yaml.safe_load((_home / "config.yaml").read_text()) or {}
    assert data.get("tts", {}).get("fallback_provider") == "edge"


def test_tts_fallback_provider_empty_default_is_recognized(_home, capsys):
    """Empty string (the default) round-trips without a warning too."""
    set_config_value("tts.fallback_provider", "")
    captured = capsys.readouterr()
    assert "not a recognized config key" not in captured.out
    assert "not a recognized config key" not in captured.err
