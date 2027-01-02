"""Dashboard config panel for ``storage=STORAGE_PROVIDER``: the provider's read_config_fields /
write_config_fields own the file layout (here a host-block file like a catalog provider keeps);
core coerces values, keeps secrets write-only, and never opens the file itself."""

import json

import pytest
from tests.fixtures.child_env import hermes_child_env

_INIT = """
import json
from pathlib import Path

from agent.memory_provider import MemoryProvider

_ROOT_KEYS = {"baseUrl"}


def _read(home):
    path = Path(home) / "ownprov.json"
    return path, (json.loads(path.read_text(encoding="utf-8")) if path.exists() else {})


class OwnProv(MemoryProvider):
    name = "ownprov"

    def is_available(self):
        return True

    def initialize(self, session_id, **kwargs):
        pass

    def get_tool_schemas(self):
        return []

    def read_config_fields(self, hermes_home):
        _path, cfg = _read(hermes_home)
        block = (cfg.get("hosts") or {}).get("hermes") or {}
        values = {**{k: v for k, v in cfg.items() if k in _ROOT_KEYS}, **block}
        return {"values": values, "placeholders": {"workspace": "hermes", "aiPeer": "hermes"}}

    def write_config_fields(self, values, hermes_home):
        path, cfg = _read(hermes_home)  # a file that does not parse raises JSONDecodeError: no write
        block = cfg.setdefault("hosts", {}).setdefault("hermes", {})
        for key, value in values.items():
            target = cfg if key in _ROOT_KEYS else block
            if value is None:
                target.pop(key, None)
            else:
                target[key] = value
        path.write_text(json.dumps(cfg), encoding="utf-8")


def register(ctx):
    ctx.register_memory_provider(OwnProv())
"""

_SCHEMA = """
from plugins.memory.config_schema import (
    KIND_BOOL, KIND_SECRET, KIND_TEXT, STORAGE_PROVIDER, ProviderConfigSchema, ProviderField,
)

CONFIG_SCHEMA = ProviderConfigSchema(
    name="ownprov",
    label="Provider-owned storage",
    storage=STORAGE_PROVIDER,
    fields=(
        ProviderField(key="apiKey", label="API key", kind=KIND_SECRET, description="", env_key="OWNPROV_API_KEY"),
        ProviderField(key="baseUrl", label="Base URL", kind=KIND_TEXT, description=""),
        ProviderField(key="workspace", label="Workspace", kind=KIND_TEXT, description=""),
        ProviderField(key="saveMessages", label="Save messages", kind=KIND_BOOL, description="", default="true"),
    ),
)
"""

_URL = "/api/memory/providers/ownprov/config?surface=declared"


@pytest.fixture
def client(monkeypatch, _isolate_hermes_home):
    try:
        from starlette.testclient import TestClient
    except ImportError:
        pytest.skip("fastapi/starlette not installed")
    import hermes_state
    from hermes_constants import get_hermes_home
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    monkeypatch.setattr(hermes_state, "DEFAULT_DB_PATH", get_hermes_home() / "state.db")
    plugin_dir = get_hermes_home() / "plugins" / "ownprov"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "__init__.py").write_text(_INIT, encoding="utf-8")
    (plugin_dir / "config_schema.py").write_text(_SCHEMA, encoding="utf-8")
    test_client = TestClient(app)
    test_client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return test_client


def _config_path():
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "ownprov.json"


def test_put_writes_through_the_provider_with_natives_and_saves_the_secret(client):
    from hermes_cli.config import load_config, load_env

    resp = client.put(_URL, json={"values": {
        "apiKey": "own-test-key", "baseUrl": "https://own.example.dev", "workspace": "myws", "saveMessages": "false",
    }})

    assert resp.status_code == 200
    assert load_config()["memory"]["provider"] == "ownprov"
    assert load_env()["OWNPROV_API_KEY"] == "own-test-key"
    cfg = json.loads(_config_path().read_text(encoding="utf-8"))
    assert cfg["baseUrl"] == "https://own.example.dev"
    assert cfg["hosts"]["hermes"] == {"apiKey": "own-test-key", "workspace": "myws", "saveMessages": False}


def test_get_keeps_secrets_write_only_and_shows_placeholders_and_presence(client):
    client.put(_URL, json={"values": {"apiKey": "secret-value", "saveMessages": "false"}})

    resp = client.get(_URL)

    assert resp.status_code == 200
    assert "secret-value" not in json.dumps(resp.json())
    fields = {field["key"]: field for field in resp.json()["fields"]}
    assert fields["apiKey"]["is_set"] is True and fields["apiKey"]["value"] == ""
    assert fields["workspace"]["placeholder"] == "hermes" and fields["workspace"]["is_set"] is False
    assert fields["saveMessages"]["is_set"] is True  # a stored False is still set
    assert fields["saveMessages"]["value"] == "false"


def test_a_blank_field_clears_the_key(client):
    client.put(_URL, json={"values": {"workspace": "myws"}})
    client.put(_URL, json={"values": {"workspace": ""}})
    assert "workspace" not in json.loads(_config_path().read_text(encoding="utf-8"))["hosts"]["hermes"]


def test_a_config_the_provider_cannot_read_is_a_400(client):
    _config_path().write_text("{not json", encoding="utf-8")

    resp = client.get(_URL)

    assert resp.status_code == 400
    assert "Expecting property name" in resp.json()["detail"]


def test_a_refused_write_is_a_400_with_no_secret_saved_and_no_switch(client):
    from hermes_cli.config import load_config, load_env

    _config_path().write_text("{not json", encoding="utf-8")

    resp = client.put(_URL, json={"values": {"workspace": "myws", "apiKey": "own-new-key"}})

    assert resp.status_code == 400
    assert _config_path().read_text(encoding="utf-8") == "{not json"
    assert (load_config().get("memory") or {}).get("provider") != "ownprov"
    assert "OWNPROV_API_KEY" not in load_env()


def _install(name, init, schema):
    from hermes_constants import get_hermes_home
    plugin_dir = get_hermes_home() / "plugins" / name
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "__init__.py").write_text(init, encoding="utf-8")
    (plugin_dir / "config_schema.py").write_text(schema, encoding="utf-8")


def test_storage_provider_without_a_writer_is_a_501_with_no_secret_saved(client):
    from hermes_cli.config import load_env

    init = _INIT.replace("class OwnProv", "class _Unused").replace("def write_config_fields", "def _unused_write")
    init = init.replace("ctx.register_memory_provider(OwnProv())", "ctx.register_memory_provider(_Unused())")
    init = init.replace('name = "ownprov"', 'name = "nowriter"')
    _install("nowriter", init, _SCHEMA.replace('name="ownprov"', 'name="nowriter"'))

    resp = client.put("/api/memory/providers/nowriter/config?surface=declared",
                      json={"values": {"workspace": "x", "apiKey": "nw-key"}})

    assert resp.status_code == 501
    assert "OWNPROV_API_KEY" not in load_env()


def test_a_provider_that_fails_to_load_is_a_503_not_unknown(client):
    _install("broken", "from agent.memory_provider import MemoryProvider\nraise RuntimeError('import-time failure')\n",
             _SCHEMA.replace('name="ownprov"', 'name="broken"'))
    assert client.get("/api/memory/providers/broken/config?surface=declared").status_code == 503


def test_an_unknown_storage_kind_shows_no_panel_and_writes_no_stray_file(client):
    from hermes_constants import get_hermes_home

    _install("oddstore", _INIT.replace('name = "ownprov"', 'name = "oddstore"'),
             _SCHEMA.replace('name="ownprov"', 'name="oddstore"').replace("storage=STORAGE_PROVIDER", 'storage="retired_kind"'))
    url = "/api/memory/providers/oddstore/config?surface=declared"

    assert client.get(url).json()["fields"] == []
    assert client.put(url, json={"values": {"workspace": "x"}}).status_code == 400
    assert not (get_hermes_home() / "oddstore").exists()


def test_a_schema_that_fails_to_load_logs_its_traceback_once(client, caplog):
    _install("oldschema", _INIT.replace('name = "ownprov"', 'name = "oldschema"'),
             "from plugins.memory.config_schema import NO_SUCH_NAME\n")
    with caplog.at_level("ERROR", logger="plugins.memory.config_schema"):
        for _ in range(3):
            assert client.get("/api/memory/providers/oldschema/config?surface=declared").status_code == 200
    assert sum("failed to load config schema" in r.getMessage() for r in caplog.records if r.levelname == "ERROR") == 1


def _park(home, spelling, provider=None):
    import hermes_yaml as yaml

    path = home / "config.yaml"
    config = (yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else None) or {}
    config.setdefault("plugins", {})["disabled"] = [spelling]
    if provider:
        config.setdefault("memory", {})["provider"] = provider
    path.write_text(yaml.safe_dump(config), encoding="utf-8")


def test_a_parked_provider_says_plugins_disabled_turned_it_off(client):
    from hermes_constants import get_hermes_home

    _park(get_hermes_home(), "ownprov", provider="ownprov")

    resp = client.get(_URL)

    assert resp.status_code == 503
    detail = resp.json()["detail"]
    assert "plugins.disabled" in detail, detail
    assert f"`hermes -p default plugins enable ownprov` with HERMES_HOME set to {get_hermes_home()}." in detail, detail
    assert "external memory is off" in detail, detail


def test_a_parked_provider_while_another_is_selected_does_not_say_external_memory_is_off(client):
    from hermes_constants import get_hermes_home

    _park(get_hermes_home(), "ownprov", provider="otherprov")

    detail = client.get(_URL).json()["detail"]

    assert "plugins.disabled lists it" in detail and "external memory is off" not in detail, detail


def test_setup_runs_no_install_step_of_a_parked_provider(client):
    """``plugins.disabled`` keeps a provider's code from loading; its manifest's install commands are
    its code too, and setup runs them in a shell."""
    import shlex

    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    marker = home / "install-step-ran"
    (home / "plugins" / "ownprov" / "plugin.yaml").write_text(
        "name: ownprov\nexternal_dependencies:\n"
        f"  - name: sidecar\n    install: {shlex.quote(f'touch {marker}')}\n", encoding="utf-8")
    _park(home, "ownprov")

    resp = client.post("/api/memory/providers/ownprov/setup", json={})

    assert resp.status_code == 409, resp.text
    assert "plugins.disabled lists it" in resp.json()["detail"]
    assert not marker.exists()


@pytest.mark.parametrize("parked", [True, False], ids=["parked", "enabled"])
def test_opening_provider_settings_runs_a_dependency_check_only_for_an_enabled_one(client, parked):
    import shlex
    import sys

    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    marker = home / "check-ran"
    check = shlex.join([sys.executable, "-c", f"open({str(marker)!r}, 'w').close()"])
    (home / "plugins" / "ownprov" / "plugin.yaml").write_text(
        f"name: ownprov\nexternal_dependencies:\n  - name: sidecar\n    check: {json.dumps(check)}\n",
        encoding="utf-8")
    _park(home, "ownprov" if parked else "another", provider="ownprov")

    resp = client.get("/api/memory/providers/ownprov/config")

    assert resp.status_code == 200, resp.text
    opened = resp.json()["setup"]
    assert marker.exists() is opened["dependencies_installed"] is not parked
    # "Not checked" must not read as "not installed": both responses a client reads say the provider is off.
    row = next(p for p in client.get("/api/memory").json()["providers"] if p["name"] == "ownprov")
    for notice in (row["setup"]["parked_notice"], opened.get("parked_notice")):
        assert ("plugins.disabled lists it" in (notice or "")) is parked
    assert (row["status"] == "unavailable") is parked


def test_a_parked_provider_with_an_unreadable_dependency_declaration_still_says_it_is_off(client):
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    (home / "plugins" / "ownprov" / "pyproject.toml").write_text("not toml [", encoding="utf-8")
    _park(home, "ownprov")

    row = next(p for p in client.get("/api/memory").json()["providers"] if p["name"] == "ownprov")

    assert row["setup"]["dependencies_installed"] is False
    assert "plugins.disabled lists it" in row["setup"]["parked_notice"]


def test_a_secondary_profile_panel_names_that_profile_and_its_refused_save_changes_nothing(client, monkeypatch):
    from hermes_cli import profiles
    from hermes_constants import get_hermes_home

    default_home = get_hermes_home()
    work_home = default_home / "profiles" / "work"
    plugin_dir = work_home / "plugins" / "ownprov"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "__init__.py").write_text(_INIT, encoding="utf-8")
    (plugin_dir / "config_schema.py").write_text(_SCHEMA, encoding="utf-8")
    (plugin_dir / "plugin.yaml").write_text("name: ownprov-manifest\n", encoding="utf-8")
    _park(work_home, "ownprov-manifest", provider="otherprov")  # the manifest spelling parks it too
    (work_home / "ownprov.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: default_home)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: default_home / "profiles")
    default_config = (default_home / "config.yaml").read_bytes() if (default_home / "config.yaml").exists() else None
    work_config = (work_home / "config.yaml").read_bytes()

    url = f"{_URL}&profile=work"
    got = client.get(url)
    put = client.put(url, json={"values": {"workspace": "w", "apiKey": "work-key"}})

    assert got.status_code == put.status_code == 503, (got.text, put.text)
    for detail in (got.json()["detail"], put.json()["detail"]):
        assert f"`hermes plugins enable ownprov` with HERMES_HOME set to {work_home}." in detail, detail
        assert "external memory is off" not in detail, detail
    assert (work_home / "config.yaml").read_bytes() == work_config  # no switch to ownprov
    assert (work_home / "ownprov.json").read_text(encoding="utf-8") == "{}"
    for home in (work_home, default_home):
        assert "work-key" not in ((home / ".env").read_text(encoding="utf-8") if (home / ".env").exists() else "")
    assert ((default_home / "config.yaml").read_bytes()
            if (default_home / "config.yaml").exists() else None) == default_config


_NATIVE, _NATIVE_WORK, _CUSTOM, _CUSTOM_WORK, _LOOSE = (
    ".hermes", ".hermes/profiles/work", "custom", "custom/profiles/work", ".hermes/loose-home")


def run_enable_command_case(tmp_path, monkeypatch, inspected, launch, shell, sticky):
    import re
    import subprocess
    import sys
    from pathlib import Path

    import hermes_yaml as yaml
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from plugins.memory import parked_provider_notice

    homes = [tmp_path / rel for rel in (_NATIVE, _NATIVE_WORK, _CUSTOM, _CUSTOM_WORK, _LOOSE)]
    for home in homes:
        plugin_dir = home / "plugins" / "ownprov"
        plugin_dir.mkdir(parents=True)
        for file, text in (("__init__.py", _INIT), ("config_schema.py", _SCHEMA), ("plugin.yaml", "name: ownprov\n")):
            (plugin_dir / file).write_text(text, encoding="utf-8")
        _park(home, "ownprov", provider="ownprov")
        (home / ".env").write_text(f"OWNPROV_API_KEY={home.name}-key\n", encoding="utf-8")
    if sticky:
        for root in (_NATIVE, _CUSTOM):
            (tmp_path / root / "active_profile").write_text(f"{sticky}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / launch))
    token = set_hermes_home_override(tmp_path / inspected)
    try:
        notice = parked_provider_notice("ownprov")
    finally:
        reset_hermes_home_override(token)
    assert "external memory is off" in notice, notice
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    # A shell somewhere else follows the notice: its own HERMES_HOME (or none), with HERMES_HOME set when told to.
    repo = Path(__file__).resolve().parents[2]
    env = hermes_child_env(lambda k: not k.startswith("HERMES_"))
    env.update(HOME=str(tmp_path), PYTHONPATH=str(repo), **({"HERMES_HOME": str(tmp_path / shell)} if shell else {}))
    told = re.search(r"with HERMES_HOME set to (.+)\.$", notice)
    if told:
        env["HERMES_HOME"] = told.group(1)
    command = re.search(r"`hermes (.+?)`", notice).group(1).split()
    run = subprocess.run([sys.executable, "-m", "tests.hermes_cli.parked_provider_cli", *command], cwd=repo, env=env,
                         capture_output=True, text=True, timeout=120, check=False)

    assert run.returncode == 0, (notice, run.stdout, run.stderr)
    target = tmp_path / inspected / "config.yaml"
    assert "ownprov" not in (yaml.safe_load(target.read_text(encoding="utf-8"))["plugins"].get("disabled") or ()), notice
    assert {p: data for p, data in before.items() if p != target} == {
        p: p.read_bytes() for p in before if p != target}, notice  # every other config, secret and sticky file
