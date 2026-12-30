"""Which memory providers the listing, status, settings and setup surfaces load, and whose declared
``external_dependencies`` checks they run.

Each provider writes one marker when its module is imported and another when its manifest's ``check``
command runs, so both are observed directly. Pip providers are real distributions on ``sys.path``."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_PROVIDER = """
import pathlib
pathlib.Path({marker!r}).write_text("loaded")
from agent.memory_provider import MemoryProvider

class Provider(MemoryProvider):
    @property
    def name(self):
        return {name!r}
    def is_available(self):
        return True
    def initialize(self, *a, **kw):
        pass
    def get_tool_schemas(self):
        return []
    def get_config_schema(self):
        return {schema!r}

def register(ctx):
    ctx.register_memory_provider(Provider())
    ctx.register_tool({name!r} + "_lookup", "memory", {{"name": {name!r} + "_lookup", "parameters": {{}}}}, lambda *a, **kw: "")
"""


class _Install:
    """One installed provider and the markers it leaves."""

    def __init__(self, root: Path, name: str):
        self.name = name
        self._loaded, self._checked = root / f"{name}.loaded", root / f"{name}.checked"
        self._script = root / f"{name}_check.py"
        self._script.write_text(f"import pathlib\npathlib.Path({str(self._checked)!r}).write_text('checked')\n")

    def write(self, folder: Path, *, schema=()) -> Path:
        folder.mkdir(parents=True)
        (folder / "__init__.py").write_text(
            _PROVIDER.format(marker=str(self._loaded), name=self.name, schema=list(schema)), encoding="utf-8")
        check = f"{shlex.quote(sys.executable)} {shlex.quote(str(self._script))}"
        (folder / "plugin.yaml").write_text(json.dumps({
            "name": self.name, "description": f"{self.name} memory",
            "external_dependencies": [{"name": "sidecar", "check": check}]}), encoding="utf-8")
        return folder

    def activity(self) -> set[str]:
        """What ran since the last call."""
        ran = {path.suffix[1:] for path in (self._loaded, self._checked) if path.exists()}
        for path in (self._loaded, self._checked):
            path.unlink(missing_ok=True)
        return ran


@pytest.fixture
def client(monkeypatch, _isolate_hermes_home):
    from starlette.testclient import TestClient

    import hermes_state
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    from hermes_cli.web_server_dashboard import _invalidate_plugins_hub_cache
    from hermes_constants import get_hermes_home

    monkeypatch.setattr(hermes_state, "DEFAULT_DB_PATH", get_hermes_home() / "state.db")
    _invalidate_plugins_hub_cache()
    return TestClient(app, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})


@pytest.fixture
def install(tmp_path, monkeypatch, _isolate_hermes_home):
    """``install(kind, name)``: *kind* is ``user``, ``project``, ``package`` or ``module`` (the last two pip)."""
    from hermes_constants import get_hermes_home

    before = set(sys.modules)

    def _install(kind: str, name: str = "notes", *, schema=()) -> _Install:
        made = _Install(tmp_path, name)
        if kind == "user":
            made.write(get_hermes_home() / "plugins" / name, schema=schema)
        elif kind == "project":
            made.write(tmp_path / "work" / ".hermes" / "plugins" / name, schema=schema)
            monkeypatch.chdir(tmp_path / "work")
            monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
        else:
            site = tmp_path / f"site_{name}"
            folder = made.write(site / f"{name}_pkg", schema=schema)
            if kind == "module":
                (folder / "__init__.py").replace(site / f"{name}_mod.py")
            dist = site / f"{name}-1.0.dist-info"
            dist.mkdir()
            (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
            target = f"{name}_mod" if kind == "module" else f"{name}_pkg"
            (dist / "entry_points.txt").write_text(f"[hermes_agent.memory_providers]\n{name} = {target}\n")
            monkeypatch.syspath_prepend(str(site))
        return made

    yield _install
    for module in set(sys.modules) - before:
        if module.startswith(("_hermes_user_memory", "notes_", "alpha_", "plugins.memory.sample")):
            sys.modules.pop(module, None)


def _config(*, selected="", enabled=(), disabled=()):
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text(json.dumps({
        "plugins": {"enabled": list(enabled), "disabled": list(disabled)}, "memory": {"provider": selected}}))


def _selected() -> str:
    from hermes_cli.config import load_config

    return load_config()["memory"].get("provider") or ""


def _listed(name="notes"):
    from plugins.memory import discover_memory_providers

    return next((row for row in discover_memory_providers() if row[0] == name), None)


def _status_row(client, name="notes"):
    resp = client.get("/api/memory")
    assert resp.status_code == 200, resp.text
    return next((row for row in resp.json()["providers"] if row["name"] == name), None)


ALL_KINDS = ["user", "project", "package", "module"]


# ── plugins.disabled: listed, never loaded or checked ─────────────────────────


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_statuses_of_a_turned_off_provider_run_neither_its_module_nor_its_checks(client, install, kind):
    notes = install(kind)
    _config(disabled=["notes"])

    row = _status_row(client)
    hub = client.get("/api/dashboard/plugins/hub").json()["providers"]["memory_options"]

    assert notes.activity() == set()
    assert (row["available"], row["status"]) == (False, "unavailable")
    assert next(r for r in hub if r["name"] == "notes")["status"] == "unavailable"


# ── Not turned on yet: listed and choosable, loaded once the user names it ─────


@pytest.fixture
def alpha(install):
    """A second installed provider nobody names: nothing below may load or check it."""
    other = install("user", "alpha")
    yield other
    assert other.activity() == set()


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_a_provider_that_is_not_turned_on_is_listed_without_loading_or_checking_it(client, install, kind):
    notes = install(kind)
    _config(selected="alpha", enabled=["sample"])

    assert _listed() == ("notes", "" if kind in ("package", "module") else "notes memory", False)
    row = _status_row(client)
    hub = client.get("/api/dashboard/plugins/hub").json()["providers"]["memory_options"]

    assert notes.activity() == set()
    assert (row["available"], row["status"], row["not_loaded"]) == (False, "needs_config", True)
    assert next(r for r in hub if r["name"] == "notes") == row


@pytest.mark.parametrize(("on", "registered"), [({}, False), ({"enabled": ["notes"]}, True), ({"selected": "notes"}, True)])
def test_a_list_adds_the_tools_of_turned_on_providers_only(client, install, on, registered):
    from tools.registry import registry

    install("user")
    _config(**on)
    _status_row(client)

    assert ("notes_lookup" in registry.get_all_tool_names()) is registered


@pytest.mark.parametrize(("method", "path", "body"), [
    ("PUT", "/api/memory/provider", {"provider": "notes"}),
    ("PUT", "/api/dashboard/plugin-providers", {"memory_provider": "notes"}),
    ("PUT", "/api/memory/providers/notes/config", {"values": {}}),
])
@pytest.mark.parametrize("kind", ALL_KINDS)
def test_selecting_a_listed_provider_loads_and_checks_only_that_one(client, install, alpha, kind, method, path, body):
    notes = install(kind)
    _config()
    assert _status_row(client)["not_loaded"] is True

    resp = client.request(method, path, json=body)

    assert resp.status_code == 200, resp.text
    assert "loaded" in notes.activity()
    assert _selected() == "notes"
    row = _status_row(client)
    assert row["status"] == "ready" and "not_loaded" not in row


def _hub_shows(client, query="") -> tuple[str, dict[str, bool]]:
    """The provider the Plugins page shows as active, and which of the listed ones it shows as loaded."""
    providers = client.get(f"/api/dashboard/plugins/hub{query}").json()["providers"]
    return providers["memory_provider"], {
        row["name"]: "not_loaded" not in row for row in providers["memory_options"] if row["name"] in ("notes", "alpha")}


@pytest.fixture
def lasting_hub(monkeypatch):
    """The Plugins page data stays cached for the whole test, however slow the machine is."""
    from hermes_cli import web_server_dashboard

    monkeypatch.setattr(web_server_dashboard, "_PLUGINS_HUB_CACHE_TTL_SECONDS", 3600.0)


@pytest.mark.parametrize(("path", "body"), [
    ("/api/memory/provider", {"provider": "notes"}),
    ("/api/config", {"config": {"memory": {"provider": "notes"}}}),
    ("/api/config/raw", {"yaml_text": "memory:\n  provider: notes\n"}),
])
def test_the_plugins_page_shows_a_provider_change_at_once(client, install, lasting_hub, path, body):
    install("user", "notes")
    install("user", "alpha")
    _config(selected="alpha")
    assert _hub_shows(client) == ("alpha", {"alpha": True, "notes": False})

    resp = client.put(path, json=body)

    assert resp.status_code == 200, resp.text
    assert _hub_shows(client) == ("notes", {"alpha": False, "notes": True})


def test_the_plugins_page_shows_a_provider_enabled_by_another_process_at_once(client, install, lasting_hub):
    from hermes_constants import get_hermes_home

    install("user")
    _config()
    assert _hub_shows(client) == ("", {"notes": False})

    _config(enabled=["notes"])  # what `hermes plugins enable` saves before it calls the route
    resp = client.post("/api/dashboard/agent-plugins/activate", json={"name": "notes", "home": str(get_hermes_home())})

    assert resp.status_code == 200 and resp.json()["ok"] is True, resp.text
    assert _hub_shows(client) == ("", {"notes": True})


def test_the_plugins_page_of_a_named_profile_shows_a_provider_change_at_once(
        client, install, lasting_hub, monkeypatch, tmp_path):
    from hermes_cli import profiles
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    beta = home / "profiles" / "beta"
    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: home)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: home / "profiles")
    install("user", "notes")
    _config(selected="notes")
    _Install(tmp_path, "alpha").write(beta / "plugins" / "alpha")
    (beta / "config.yaml").write_text(json.dumps({"memory": {"provider": ""}}))
    assert _hub_shows(client, "?profile=beta") == ("", {"alpha": False})

    resp = client.put("/api/memory/provider?profile=beta", json={"provider": "alpha"})

    assert resp.status_code == 200, resp.text
    assert _hub_shows(client, "?profile=beta") == ("alpha", {"alpha": True})
    assert _hub_shows(client) == ("notes", {"notes": True})


def test_opening_or_setting_up_one_provider_answers_for_that_one(client, install, alpha):
    notes = install("user", schema=[{"key": "token", "required": True}])
    _config()

    opened = client.get("/api/memory/providers/notes/config").json()
    assert notes.activity() == {"loaded", "checked"}
    assert opened["setup"]["dependencies_installed"] is True
    assert [(f["key"], f["required"], f["is_set"]) for f in opened["fields"]] == [("token", True, False)]

    result = client.post("/api/memory/providers/notes/setup", json={"values": {}}).json()
    assert result["ok"] is True
    assert (result["status"]["status"], result["status"]["setup"]["dependencies_installed"]) == ("needs_config", True)
    assert "not_loaded" not in result["status"]


def test_a_provider_missing_a_required_setting_is_still_not_selectable(client, install):
    install("user", schema=[{"key": "token", "required": True}])
    _config()

    resp = client.put("/api/memory/provider", json={"provider": "notes"})

    assert resp.status_code == 400 and "needs config" in resp.json()["detail"]
    assert _selected() == ""


@pytest.mark.parametrize("picker", [True, False])
@pytest.mark.parametrize("kind", ALL_KINDS)
def test_the_wizard_offers_every_provider_and_loads_the_chosen_one(install, alpha, monkeypatch, kind, picker):
    from hermes_cli import memory_setup

    notes = install(kind)
    _config()
    seen = {}

    def choose(title, items, default=0, **kw):
        seen.update(items)
        assert notes.activity() == set()
        return [name for name, _hint in items].index("notes")

    monkeypatch.setattr(memory_setup, "_curses_select", choose)
    memory_setup.memory_command(SimpleNamespace(memory_command="setup", provider=None if picker else "notes"))

    assert "loaded" in notes.activity()
    assert _selected() == "notes"
    if picker:
        assert seen["alpha"] == "— alpha memory"
        assert seen["notes"] == ("— notes memory" if kind in ("user", "project") else "— installed plugin")


@pytest.mark.parametrize("on", [{}, {"enabled": ["notes"]}])
def test_setup_says_when_the_named_provider_does_not_load(install, capsys, on):
    from hermes_cli import memory_setup
    from hermes_constants import get_hermes_home

    install("user")
    (get_hermes_home() / "plugins" / "notes" / "__init__.py").write_text(
        "from agent.memory_provider import MemoryProvider\nraise RuntimeError('missing library')\n")
    _config(**on)

    memory_setup.memory_command(SimpleNamespace(memory_command="setup", provider="notes"))

    out = capsys.readouterr().out
    assert "'notes' is installed but could not be loaded" in out and "No changes saved" in out
    assert _selected() == ""


def test_memory_status_lists_installed_providers_from_their_manifests(install, alpha, capsys):
    from hermes_cli import memory_setup

    install("user")
    _config(selected="notes")
    memory_setup.memory_command(SimpleNamespace(memory_command=None))

    out = capsys.readouterr().out
    assert "• alpha  (alpha memory)" in out
    assert "← active" in out and "available ✓" in out


@pytest.mark.parametrize(("description", "shown"), [
    ("keeps notes\n\n  and\ttasks\r\n", "keeps notes and tasks"),
    ("keeps \x1b[1mnotes\x1b[0m\x07 and tasks", "keeps notes and tasks"),
    ("\n", "installed plugin"),
])
def test_a_description_stays_on_one_line(client, install, monkeypatch, capsys, description, shown):
    from hermes_cli import memory_setup
    from hermes_constants import get_hermes_home

    install("user")
    manifest = get_hermes_home() / "plugins" / "notes" / "plugin.yaml"
    manifest.write_text(json.dumps({"name": "notes", "description": description}), encoding="utf-8")
    _config()
    offered = {}
    monkeypatch.setattr(memory_setup, "_curses_select",
                        lambda title, items, **kw: offered.update(items) or memory_setup._CANCELLED)

    memory_setup.memory_command(SimpleNamespace(memory_command="setup", provider=None))
    capsys.readouterr()
    memory_setup.memory_command(SimpleNamespace(memory_command=None))

    assert offered["notes"] == f"— {shown}"
    assert f"    • notes  ({shown})" in capsys.readouterr().out.split("\n")
    assert _status_row(client)["description"] == description  # clients get the manifest text


def test_a_provider_folder_named_like_the_built_in_store_is_not_selected_by_that_word(install):
    made = install("user", "none")
    _config(selected="none")

    assert _listed("none") == ("none", "none memory", False)
    assert made.activity() == set()


@pytest.mark.parametrize("kind", ["package", "module"])
def test_a_pip_provider_listed_under_host_isolation_is_never_imported_here(install, kind):
    """A package loads in the plugin host, as when it is selected; a single module cannot, so it is unavailable."""
    from hermes_constants import get_hermes_home

    notes = install(kind)
    (get_hermes_home() / "config.yaml").write_text(json.dumps({
        "plugins": {"enabled": ["notes"], "isolation": "host"}}))

    assert _listed() == ("notes", "", kind == "package")
    assert not {"notes_pkg", "notes_mod"} & set(sys.modules)
    assert notes.activity() == ({"loaded"} if kind == "package" else set())


# ── Controls: a provider that is turned on ────────────────────────────────────


@pytest.mark.parametrize("on", [{"selected": "notes"}, {"enabled": ["notes"]}])
@pytest.mark.parametrize("kind", ALL_KINDS)
def test_a_turned_on_provider_is_loaded_and_reports_its_real_status(client, install, kind, on):
    notes = install(kind)
    _config(**on)

    assert _listed()[2] is True
    row = _status_row(client)

    # A pip provider that is a single module has no folder to declare checks in.
    assert notes.activity() == ({"loaded"} if kind == "module" else {"loaded", "checked"})
    assert set(row) == {"name", "description", "available", "configured", "status", "setup"}
    assert (row["available"], row["configured"], row["status"]) == (True, True, "ready")
    assert row["setup"]["dependencies_installed"] is True


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_selecting_an_installed_provider_through_the_endpoint_takes_one_step(client, install, kind):
    install(kind)
    _config()

    resp = client.put("/api/memory/provider", json={"provider": "notes"})

    assert resp.status_code == 200, resp.text
    assert _selected() == "notes"


def test_a_bundled_provider_is_loaded_whatever_the_plugin_lists_say(client, tmp_path, monkeypatch, install):
    import plugins.memory as memory_plugins

    bundled = tmp_path / "bundled"
    sample = _Install(tmp_path, "sample")
    sample.write(bundled / "sample")
    monkeypatch.setattr(memory_plugins, "_MEMORY_PLUGINS_DIR", bundled)
    rows = []
    for lists in ({}, {"disabled": ["sample"]}):
        _config(**lists)
        assert _listed("sample") == ("sample", "sample memory", True)
        rows.append(_status_row(client, "sample"))
        assert "checked" in sample.activity()

    assert rows[0] == rows[1]
    assert (rows[0]["available"], rows[0]["configured"], rows[0]["status"]) == (True, True, "ready")
    assert "not_loaded" not in rows[0]
