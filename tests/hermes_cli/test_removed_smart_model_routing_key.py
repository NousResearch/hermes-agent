"""The dead ``smart_model_routing`` wizard stub is gone, but old configs still load.

The key was written by the Blank Slate setup flow (``enabled: false``) and read by
nothing in the agent loop. It is no longer written, but users who ran that flow on an
older build still have it on disk — an unknown top-level key must never make
``load_config()`` fail or surface a structure warning.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

import hermes_cli.config as config_module
from hermes_cli.config import load_config, validate_config_structure
from hermes_cli.setup_quick import _blank_slate_minimize_config


@pytest.fixture()
def isolated_home(tmp_path, monkeypatch):
    home = str(tmp_path)
    monkeypatch.setenv("HERMES_HOME", home)
    config_module._LOAD_CONFIG_CACHE.clear()
    config_module._RAW_CONFIG_CACHE.clear()
    yield Path(home)
    config_module._LOAD_CONFIG_CACHE.clear()
    config_module._RAW_CONFIG_CACHE.clear()


def test_legacy_config_with_smart_model_routing_still_loads(isolated_home):
    """A config.yaml from an older Blank Slate run keeps loading and keeps its value."""
    (isolated_home / "config.yaml").write_text(
        textwrap.dedent(
            """\
            model:
              provider: openrouter
              default: deepseek/deepseek-v4.1-flash-1017
            smart_model_routing:
              enabled: false
            """
        ),
        encoding="utf-8",
    )

    config = load_config()

    assert config["model"]["default"] == "deepseek/deepseek-v4.1-flash-1017"
    # Unknown keys are preserved verbatim by the merge — removing the writer must not
    # silently drop data out of an existing file.
    assert config["smart_model_routing"] == {"enabled": False}
    issues = validate_config_structure(config)
    assert not [issue for issue in issues if "smart_model_routing" in issue.message]


def test_blank_slate_setup_no_longer_writes_smart_model_routing():
    """The only writer of the key was the Blank Slate minimizer; it must stay clean."""
    config: dict = {}
    _blank_slate_minimize_config(config)
    assert "smart_model_routing" not in config
