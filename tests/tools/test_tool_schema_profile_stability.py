"""Tool definitions are byte-identical across profiles served by one process.

Regression for #161967: ``cronjob_manage`` (and ``text_to_speech``) rebuilt a path hint from the
active profile's home on every definition lookup, so two profiles with the same tools sent
different ``tools[]`` and could not share a cached prompt prefix.
"""
import json

import pytest

from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tools import cronjob_tools, tts_tool  # registers the tools
from tools.registry import registry


@pytest.mark.parametrize("tool", ["cronjob_manage", "text_to_speech"])
def test_definition_does_not_vary_by_profile_home(tmp_path, monkeypatch, tool):
    monkeypatch.setattr(tts_tool, "_load_tts_config", lambda: {"provider": "edge"})
    definitions = []
    for name in ("alpha", "beta"):
        home = tmp_path / "profiles" / name
        home.mkdir(parents=True)
        token = set_hermes_home_override(home)
        try:
            definitions.append(json.dumps(registry.definition_for(tool), sort_keys=True))
        finally:
            reset_hermes_home_override(token)
    assert "profiles/alpha" not in definitions[0]
    assert definitions[0] == definitions[1]
