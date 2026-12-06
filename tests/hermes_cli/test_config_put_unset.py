"""PUT /api/config `unset`: the deep merge can only add or change keys, so a removal names its path."""

import pytest
import hermes_yaml as yaml

import hermes_cli.config as config_mod

_CONFIG = """# hand-written: keep me
display:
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


def test_unset_saves_through_the_round_trip_writer(client):
    """A removal is a full-state replace (``atomic_config_replace``), not a raw dump: comments stay."""
    c, path = client
    r = c.put("/api/config", json={"config": {}, "unset": [["personalities", "poet"]]})
    assert r.status_code == 200, r.text
    assert path.read_text(encoding="utf-8").startswith("# hand-written: keep me\n")


@pytest.mark.parametrize("path", [
    ["display"],                      # a whole section
    ["model", "default"],             # a setting
    ["personalities"],                # the block itself, not one entry
    ["agent", "personalities", "poet", "system_prompt"],  # inside an entry
    ["personalities", " "],
    [],
])
def test_unset_refuses_paths_outside_the_personality_entries(client, path):
    c, file = client
    before = file.read_bytes()
    r = c.put("/api/config", json={"config": {"display": {"personality": "x"}}, "unset": [path]})
    assert r.status_code == 422, r.text
    assert file.read_bytes() == before


def test_status_advertises_which_blocks_can_be_unset(client):
    c, _ = client
    body = c.get("/api/status").json()
    assert body["config_unset"] == ["personalities", "agent.personalities"]
