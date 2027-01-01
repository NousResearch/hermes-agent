"""An upper level's legacy ``use_gateway: true`` loses to an engine picked in one profile, in that profile
only (#171208): removing the key there would show the inherited true again."""
from __future__ import annotations

import pytest

from plugins.config_backends import remote as remote_pkg

from . import test_remote_pinned_sets

plane = test_remote_pinned_sets.plane  # the stub-plane fixture

UPPER = {"tts": {"use_gateway": True, "provider": "openai"}}


def _config_set(engine):
    from hermes_cli.config import set_config_value

    set_config_value("tts.provider", engine)


def _settings(engine):
    from starlette.testclient import TestClient
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    client = TestClient(app, raise_server_exceptions=False, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})
    response = client.put("/api/config", json={"config": {"tts": {"provider": engine}}})
    assert response.status_code == 200, response.text


def _tools(engine):
    from hermes_cli.config import load_config, save_config
    from hermes_cli.tools_config_providers import _write_provider_config

    config = load_config()
    _write_provider_config({"name": engine, "tts_provider": engine}, config, managed_feature=None)
    save_config(config)


@pytest.mark.parametrize("pick", [_config_set, _settings, _tools])
def test_a_pick_beats_an_inherited_flag_in_its_own_profile(plane, pick):
    from tools.tool_backend_helpers import read_selection
    from tools.tts_tool import _get_provider, _load_tts_config

    plane.upper = {"tts": dict(UPPER["tts"])}
    remote_pkg._reset_for_tests()
    assert read_selection("tts") == "nous"

    for engine in ("edge", "piper"):  # a second pick must not remove the override again
        pick(engine)
        remote_pkg._reset_for_tests()
        assert (read_selection("tts"), _get_provider(_load_tts_config())) == (engine, engine)

    assert plane.upper == UPPER
    assert plane.effective("sibling")["config"]["tts"] == UPPER["tts"]
