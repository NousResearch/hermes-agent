"""PUT /api/config `unset`: the deep merge can only add or change keys, so a removal names its path."""

import pytest
import hermes_yaml as yaml

import hermes_cli.config as config_mod

_CONFIG = """display:
  personality: poet
personalities:
  poet:
    description: Verse
    system_prompt: Answer in rhyming couplets.
  pirate-ish: Talk like a pirate.
agent:
  personalities:
    poet: Overridden in agent.
"""


@pytest.fixture
def client(tmp_path, monkeypatch):
    from starlette.testclient import TestClient
    from tui_gateway import server
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(server, "_hermes_home", tmp_path)
    server._cfg_cache = server._cfg_sig = server._cfg_path = None
    config_mod._LOAD_CONFIG_CACHE.clear()
    config_mod._RAW_CONFIG_CACHE.clear()
    (tmp_path / "config.yaml").write_text(_CONFIG, encoding="utf-8")
    c = TestClient(app, raise_server_exceptions=False)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    yield c, tmp_path / "config.yaml"
    server._cfg_cache = server._cfg_sig = server._cfg_path = None


def test_unset_removes_the_named_entries_and_keeps_their_siblings(client):
    c, path = client
    r = c.put("/api/config", json={
        "config": {"display": {"personality": ""}},
        "unset": [["personalities", "poet"], ["agent", "personalities", "poet"], ["personalities", "missing"]],
    })
    assert r.status_code == 200, r.text

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert raw["personalities"] == {"pirate-ish": "Talk like a pirate."}
    assert "poet" not in (raw.get("agent") or {}).get("personalities", {})
    assert raw["display"]["personality"] == ""


def test_a_put_without_unset_still_never_drops_a_key(client):
    c, path = client
    r = c.put("/api/config", json={"config": {"personalities": {"bard": {"system_prompt": "Sing."}}}})
    assert r.status_code == 200, r.text

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert set(raw["personalities"]) == {"poet", "pirate-ish", "bard"}
