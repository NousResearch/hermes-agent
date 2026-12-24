"""The shared display default agrees with the classic CLI loader."""

from hermes_cli.cli_config_load import load_cli_config
from hermes_cli.config import load_config
from hermes_cli.config_defaults import DEFAULT_CONFIG


def test_display_streaming_default_matches_cli(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    cli_default = load_cli_config()["display"]["streaming"]

    assert DEFAULT_CONFIG["display"]["streaming"] == cli_default
    assert load_config()["display"]["streaming"] == cli_default
    assert cli_default is True
