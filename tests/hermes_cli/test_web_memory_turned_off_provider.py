"""The memory settings and sign-in routes of a provider in ``plugins.disabled``: they answer how to turn it
back on, and its ``config_schema.py`` and modules stay unloaded. Each file leaves a marker when it runs."""

import json
from pathlib import Path

import pytest

_PROVIDER = """
from agent.memory_provider import MemoryProvider

class Provider(MemoryProvider):
    name = "notes"
    def is_available(self): return True
    def initialize(self, *a, **kw): pass
    def get_tool_schemas(self): return []
    def read_config_fields(self, home): return {"values": {"space": "mine"}}
    def write_config_fields(self, values, home): pass

def register(ctx):
    ctx.register_memory_provider(Provider())
"""

_SCHEMA = """
from plugins.memory.config_schema import ProviderConfigSchema, ProviderField
CONFIG_SCHEMA = ProviderConfigSchema(
    name="notes", label="Notes", storage=%r, fields=(ProviderField(key="space", label="Space"),))
"""

_OAUTH = """
def get_flow_status(): return {"state": "idle"}
def start_loopback_flow_background(): return {"state": "pending"}
"""

_CONFIG = "/api/memory/providers/notes/config?surface=declared"
_STORAGES = ["flat_json", "provider"]


@pytest.fixture
def client(_isolate_hermes_home):
    from starlette.testclient import TestClient

    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    return TestClient(app, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})


class _Notes:
    def __init__(self, folder: Path, ran: Path):
        self.folder, self._ran = folder, ran

    def write(self, name: str, source: str):
        mark = f"import pathlib\npathlib.Path({str(self._ran)!r}, {name!r}).touch()\n"
        (self.folder / name).write_text(mark + source, encoding="utf-8")

    def ran(self) -> set[str]:
        return {path.name for path in self._ran.iterdir()}


@pytest.fixture
def install(tmp_path, monkeypatch):
    """``install(kind, storage)`` puts ``notes`` in the plugins folder, in a pip package, in a pip install that is
    a single module (no folder, so no settings panel or sign-in) or among the bundled."""
    def _install(kind: str, storage: str = "flat_json") -> _Notes:
        import plugins.memory as memory_pkg
        from hermes_constants import get_hermes_home

        site, bundled = tmp_path / "site", tmp_path / "bundled"
        folder = {"user": get_hermes_home() / "plugins" / "notes", "pip": site / "notes_pkg", "module": site,
                  "bundled": bundled / "notes"}[kind]
        folder.mkdir(parents=True)
        (tmp_path / "ran").mkdir()
        if kind in ("pip", "module"):
            dist = site / "notes-1.0.dist-info"
            dist.mkdir()
            (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: notes\nVersion: 1.0\n", encoding="utf-8")
            (dist / "entry_points.txt").write_text(
                f"[hermes_agent.memory_providers]\nnotes = {'notes_pkg' if kind == 'pip' else 'notes_mod'}\n",
                encoding="utf-8")
            monkeypatch.syspath_prepend(str(site))
        elif kind == "bundled":
            monkeypatch.setattr(memory_pkg, "_MEMORY_PLUGINS_DIR", bundled)
        notes = _Notes(folder, tmp_path / "ran")
        if kind == "module":
            notes.write("notes_mod.py", _PROVIDER)
            return notes
        notes.write("__init__.py", _PROVIDER)
        notes.write("config_schema.py", _SCHEMA % storage)
        notes.write("oauth_flow.py", _OAUTH)
        return notes

    return _install


def _config(*, selected="", disabled=()) -> Path:
    from hermes_constants import get_hermes_home

    path = get_hermes_home() / "config.yaml"
    path.write_text(json.dumps({"plugins": {"disabled": list(disabled)}, "memory": {"provider": selected}}),
                    encoding="utf-8")
    return path


@pytest.mark.parametrize("storage", _STORAGES)
@pytest.mark.parametrize("kind", ["user", "pip"])
@pytest.mark.parametrize(("method", "body"), [("GET", None), ("PUT", {"values": {"space": "x"}})])
def test_the_settings_of_a_turned_off_provider_say_how_to_turn_it_on(client, install, method, body, kind, storage):
    notes = install(kind, storage)
    config = _config(disabled=["notes"])
    before = config.read_bytes()

    resp = client.request(method, _CONFIG, json=body)

    assert resp.status_code == 503, resp.text
    detail = resp.json()["detail"]
    assert "plugins.disabled lists it" in detail
    assert (f"by removing 'notes' from plugins.disabled in {config}." if kind == "pip"
            else "plugins enable notes`") in detail
    assert notes.ran() == set()
    assert config.read_bytes() == before and not (config.parent / "notes" / "config.json").exists()


@pytest.mark.parametrize("kind", ["user", "pip"])
@pytest.mark.parametrize(("method", "path"), [("GET", "status"), ("POST", "start")])
def test_the_sign_in_of_a_turned_off_provider_says_how_to_turn_it_on(client, install, method, path, kind):
    notes = install(kind)
    _config(disabled=["notes"])

    resp = client.request(method, f"/api/memory/providers/notes/oauth/{path}")

    assert resp.status_code == 503, resp.text
    assert "plugins.disabled lists it" in resp.json()["detail"]
    assert notes.ran() == set()


@pytest.mark.parametrize("kind", ["user", "pip", "module"])
@pytest.mark.parametrize(("path", "body", "status"), [
    ("/api/memory/providers/notes/config", {"values": {"space": "x"}}, 503),
    ("/api/memory/provider", {"provider": "notes"}, 400),
    ("/api/dashboard/plugin-providers", {"memory_provider": "notes"}, 400),
], ids=["save", "select", "select-in-dashboard"])
def test_saving_or_selecting_a_turned_off_provider_says_how_to_turn_it_on(client, install, path, body, status, kind):
    notes = install(kind)
    config = _config(disabled=["notes"])
    before = config.read_bytes()

    resp = client.put(path, json=body)

    assert resp.status_code == status, resp.text
    detail = resp.json()["detail"]
    assert "plugins.disabled lists it" in detail
    assert ("plugins enable notes`" if kind == "user"
            else f"by removing 'notes' from plugins.disabled in {config}.") in detail
    assert notes.ran() == set()
    assert config.read_bytes() == before


def test_saving_or_selecting_a_provider_that_is_not_installed_answers_as_before(client):
    """Control: an entry in ``plugins.disabled`` alone does not make a provider an installed one."""
    _config(disabled=["notes"])

    saved = client.put("/api/memory/providers/notes/config", json={"values": {}})
    selected = client.put("/api/memory/provider", json={"provider": "notes"})

    assert (saved.status_code, selected.status_code) == (404, 400)
    assert "Unknown memory provider" in saved.json()["detail"] and "Unknown memory provider" in selected.json()["detail"]


def test_a_turned_off_provider_without_a_settings_panel_answers_as_before(client, install):
    """Control: no panel is still an empty one to a reader and unknown to a save."""
    notes = install("user")
    (notes.folder / "config_schema.py").unlink()
    _config(disabled=["notes"])

    got, put = client.get(_CONFIG), client.put(_CONFIG, json={"values": {}})

    assert (got.status_code, got.json()["fields"], put.status_code) == (200, [], 404)
    assert notes.ran() == set()


@pytest.mark.parametrize("storage", _STORAGES)
@pytest.mark.parametrize(("kind", "disabled"), [("user", []), ("pip", []), ("bundled", ["notes"])])
def test_the_settings_of_a_provider_that_is_on_are_served_and_saved(client, install, kind, disabled, storage):
    """Control: ``plugins.disabled`` does not turn a bundled provider off."""
    from hermes_cli.config import load_config

    notes = install(kind, storage)
    _config(disabled=disabled)

    got = client.get(_CONFIG)
    put = client.put(_CONFIG, json={"values": {"space": "x"}})

    assert got.status_code == put.status_code == 200, (got.text, put.text)
    assert [field["key"] for field in got.json()["fields"]] == ["space"]
    assert "config_schema.py" in notes.ran()
    assert load_config()["memory"]["provider"] == "notes"


def test_the_sign_in_of_a_provider_that_is_on_answers(client, install):
    install("user")
    _config(selected="notes")

    assert client.get("/api/memory/providers/notes/oauth/status").json() == {"state": "idle"}
