"""Install-time capability review, with real local Git trees and profile config writes."""

import subprocess

import pytest

from hermes_cli import plugins_cmd, plugins_cmd_catalog, plugins_cmd_inspect
from hermes_cli.config import load_config
from hermes_cli.plugin_capabilities import capability_set_hash, granted_capabilities
from tests.hermes_cli.plugin_worker_support import (
    isolated_python as isolated_python,  # noqa: PLC0414 -- pytest fixture import
    plugin_world as plugin_world,  # noqa: PLC0414 -- pytest fixture import
)

CAPS = ["conversation.cards", "llm.session_fork", "llm.side_question", "future.unsupported"]


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def source(tmp_path, monkeypatch, plugin_world):
    repo = tmp_path / "source"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "test@example.invalid")
    (repo / "plugin.yaml").write_text("name: consent-demo\nversion: 1.0.0\ncapabilities:\n" +
                                      "".join(f"  - {c}\n" for c in CAPS))
    (repo / "__init__.py").write_text("def register(ctx):\n    pass\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "initial")
    monkeypatch.setattr(plugins_cmd_catalog, "raise_if_removed", lambda *a: None)
    plugins_cmd_inspect._inspections.clear()
    # Activation is the observable boundary: real persisted grants must already be readable here.
    observations = []
    monkeypatch.setattr("hermes_cli.plugins_activation.activate_plugin_now", lambda name, **_: (
        observations.append(granted_capabilities(name)) or
        {"gateway_reloaded": False, "activation": None, "restart_required": False}))
    monkeypatch.setattr(plugins_cmd, "_set_plugin_enabled", lambda *a, **k: True)
    return repo, observations


def review(repo, approved):
    inspected = plugins_cmd_inspect.inspect_plugin_source(repo.as_uri())
    return inspected, {"sha": inspected["sha"], "hash": inspected["capabilities"]["hash"],
                       "approved": approved}


def test_inspection_discloses_supported_and_unsupported_without_import(source):
    repo, _ = source
    result = plugins_cmd_inspect.inspect_plugin_source(repo.as_uri())
    assert result["capabilities"]["declared"] == sorted(CAPS)
    assert result["capabilities"]["supported"] == sorted(CAPS[:-1])
    assert result["capabilities"]["unsupported"] == [CAPS[-1]]
    assert result["capabilities"]["hash"] == capability_set_hash(CAPS)
    assert "memory" in result["capabilities"]["descriptions"]["llm.session_fork"]


@pytest.mark.parametrize("approved", [[], ["conversation.cards"], CAPS[:-1]])
def test_reviewed_subset_persisted_before_activation(source, approved):
    repo, observations = source
    inspected, consent = review(repo, approved)
    result = plugins_cmd.dashboard_install_plugin(repo.as_uri(), force=False, enable=True,
                                                inspected_sha=inspected["sha"], capability_consent=consent)
    assert result["ok"], result
    assert observations == [frozenset(approved)]
    assert granted_capabilities("consent-demo") == set(approved)
    assert result["capabilities"]["granted"] == sorted(approved)
    assert result["capabilities"]["pending"] == sorted(set(CAPS[:-1]) - set(approved))
    entry = load_config()["plugins"]["entries"]["consent-demo"]
    assert entry["capabilities_consent"]["hash"] == capability_set_hash(CAPS[:-1])
    assert entry["capabilities_consent"]["granted_at"]


@pytest.mark.parametrize("change", ["hash", "sha", "unsupported", "undeclared"])
def test_stale_or_invalid_review_never_grants_or_activates(source, change):
    repo, observations = source
    inspected, consent = review(repo, ["conversation.cards"])
    if change in {"hash", "sha"}:
        consent[change] = "0" * (64 if change == "hash" else 40)
    else:
        consent["approved"] = ["future.unsupported" if change == "unsupported" else "tools.override"]
    result = plugins_cmd.dashboard_install_plugin(repo.as_uri(), force=False, enable=True,
                                                inspected_sha=inspected["sha"], capability_consent=consent)
    assert result["ok"] is False
    assert result["source_moved"] is True
    assert not observations
    assert not granted_capabilities("consent-demo")
    from hermes_constants import get_hermes_home
    assert not (get_hermes_home() / "plugins/consent-demo").exists()


def test_plain_enable_and_dependency_consent_are_not_capability_consent(source):
    repo, observations = source
    result = plugins_cmd.dashboard_install_plugin(repo.as_uri(), force=False, enable=True, assume_deps_consent=True)
    assert result["ok"], result
    assert observations == [frozenset()]
    assert not granted_capabilities("consent-demo")
    assert result["capabilities"]["pending"] == sorted(CAPS[:-1])


@pytest.mark.parametrize("approved", [None, [], ["conversation.cards"]])
def test_cli_install_explicit_subset_and_noninteractive_pending(source, monkeypatch, approved):
    import io
    from rich.console import Console
    repo, _ = source
    output = io.StringIO()
    console = Console(file=output, width=160)
    monkeypatch.setattr(plugins_cmd, "_console", lambda: console)
    monkeypatch.setattr(plugins_cmd, "_is_tty", lambda: False)
    monkeypatch.setattr("hermes_cli.plugins_activation.report_activation", lambda *a: None)
    plugins_cmd.cmd_install(repo.as_uri(), enable=True, yes_deps=True, grant_capabilities=approved)
    assert granted_capabilities("consent-demo") == set(approved or [])
    for cap in CAPS:
        assert cap in output.getvalue()
    assert "not available on this Hermes" in output.getvalue()


def test_cli_interactive_enter_keeps_default_no(source, monkeypatch):
    import io
    from rich.console import Console
    repo, _ = source
    output = io.StringIO()
    console = Console(file=output, width=160)
    prompts = []

    def enter(prompt="", **kwargs):
        prompts.append(prompt)
        return ""

    monkeypatch.setattr(console, "input", enter)
    monkeypatch.setattr(plugins_cmd, "_console", lambda: console)
    monkeypatch.setattr(plugins_cmd, "_is_tty", lambda: True)
    monkeypatch.setattr("hermes_cli.plugins_activation.report_activation", lambda *a: None)
    plugins_cmd.cmd_install(repo.as_uri(), enable=True, yes_deps=True)
    assert any("Grant these capabilities? [y/N]" in prompt for prompt in prompts)
    assert not granted_capabilities("consent-demo")
    assert "Declined" in output.getvalue()


def test_added_capability_after_review_refuses_before_publication(source):
    repo, observations = source
    inspected, consent = review(repo, ["conversation.cards"])
    with (repo / "plugin.yaml").open("a") as out:
        out.write("  - tools.override\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "widen")
    result = plugins_cmd.dashboard_install_plugin(repo.as_uri(), force=False, enable=True,
                                                inspected_sha=inspected["sha"], capability_consent=consent)
    assert result["ok"] is False
    assert result["source_moved"] is True
    assert not observations
    assert not granted_capabilities("consent-demo")


def test_cli_parser_wires_explicit_capability_flag(source, plugin_world):
    repo, _ = source
    plugin_world.command("install", identifier=repo.as_uri(), enable=True, yes_deps=True,
                         grant_capability="conversation.cards")
    assert granted_capabilities("consent-demo") == {"conversation.cards"}


def test_capabilityless_install_keeps_the_existing_result_shape(source):
    repo, _ = source
    (repo / "plugin.yaml").write_text("name: consent-demo\nversion: 1.0.0\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "no capabilities")
    inspected = plugins_cmd_inspect.inspect_plugin_source(repo.as_uri())
    assert "capabilities" not in inspected
    result = plugins_cmd.dashboard_install_plugin(repo.as_uri(), force=False, enable=True,
                                                 inspected_sha=inspected["sha"])
    assert result["ok"]
    assert "capabilities" not in result
    assert "consent-demo" not in load_config().get("plugins", {}).get("entries", {})


def test_installed_manifest_changed_before_grant_is_refused(source, monkeypatch):
    repo, observations = source
    inspected, consent = review(repo, ["conversation.cards"])
    original = plugins_cmd._install_plugin_core

    def replaced(*args, **kwargs):
        target, manifest, name = original(*args, **kwargs)
        (target / "plugin.yaml").write_text((target / "plugin.yaml").read_text() + "  - tools.override\n")
        return target, manifest, name

    monkeypatch.setattr(plugins_cmd, "_install_plugin_core", replaced)
    result = plugins_cmd.dashboard_install_plugin(repo.as_uri(), force=False, enable=True,
                                                inspected_sha=inspected["sha"], capability_consent=consent)
    assert result["ok"] is False
    assert result["source_moved"] is True
    assert not observations
    assert not granted_capabilities("consent-demo")


def test_rpc_install_records_only_the_selected_profiles_grants(source, monkeypatch, tmp_path):
    from hermes_cli import profiles
    from hermes_constants import get_hermes_home
    from tui_gateway import server
    repo, observations = source
    launch_home = get_hermes_home()
    selected_home = tmp_path / "selected"
    selected_home.mkdir()
    monkeypatch.setattr(profiles, "get_profile_dir", lambda _: selected_home)
    inspected, consent = review(repo, ["conversation.cards"])
    response = server.handle_request({"id": "consent", "method": "plugins.manage", "params": {
        "action": "install", "identifier": repo.as_uri(), "profile": "selected",
        "inspected_sha": inspected["sha"], "capability_consent": consent, "enable": True}})
    assert "result" in response, response
    assert response["result"]["capabilities"]["granted"] == ["conversation.cards"]
    assert observations == [frozenset({"conversation.cards"})]
    import hermes_yaml as yaml
    entry = yaml.safe_load((selected_home / "config.yaml").read_text())["plugins"]["entries"]["consent-demo"]
    assert entry["granted_capabilities"] == ["conversation.cards"]
    assert not granted_capabilities("consent-demo")
    assert get_hermes_home() == launch_home


@pytest.mark.parametrize("bad", [{}, {"sha": "a", "hash": "b", "approved": "conversation.cards"},
                                 {"sha": 1, "hash": "b", "approved": []}])
def test_http_rejects_malformed_consent_before_install(source, monkeypatch, bad):
    from starlette.testclient import TestClient
    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN
    monkeypatch.setattr(plugins_cmd, "dashboard_install_plugin", lambda *a, **k: pytest.fail("malformed consent reached install"))
    client = TestClient(app, raise_server_exceptions=False, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})
    response = client.post("/api/dashboard/agent-plugins/install", json={"identifier": "owner/repo", "capability_consent": bad})
    assert response.status_code == 422, response.text


def test_http_install_passes_reviewed_consent_to_the_profile_writer(source):
    from starlette.testclient import TestClient
    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN
    repo, observations = source
    inspected, consent = review(repo, ["conversation.cards"])
    client = TestClient(app, raise_server_exceptions=False, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})
    response = client.post("/api/dashboard/agent-plugins/install", json={"identifier": repo.as_uri(),
        "inspected_sha": inspected["sha"], "capability_consent": consent, "enable": True})
    assert response.status_code == 200, response.text
    assert response.json()["capabilities"]["granted"] == ["conversation.cards"]
    assert observations == [frozenset({"conversation.cards"})]


def selection_observer(monkeypatch):
    """Grants as the dashboard lanes' selection door (`plugins.enabled`) reads them, one entry per enable."""
    selections = []
    monkeypatch.setattr(plugins_cmd, "_set_plugin_enabled", lambda name, **_: (
        selections.append(granted_capabilities(name)) or True))
    return selections


def test_rpc_install_writes_selection_after_persisted_consent(source, monkeypatch, tmp_path):
    from hermes_cli import profiles
    from tui_gateway import server
    repo, observations = source
    selected_home = tmp_path / "selected"
    selected_home.mkdir()
    monkeypatch.setattr(profiles, "get_profile_dir", lambda _: selected_home)
    selections = selection_observer(monkeypatch)
    inspected, consent = review(repo, ["conversation.cards"])
    response = server.handle_request({"id": "consent", "method": "plugins.manage", "params": {
        "action": "install", "identifier": repo.as_uri(), "profile": "selected",
        "inspected_sha": inspected["sha"], "capability_consent": consent, "enable": True}})
    assert "result" in response, response
    assert selections == [{"conversation.cards"}], f"enabled before consent: {selections}"
    assert observations == [frozenset({"conversation.cards"})]


def test_http_install_writes_selection_after_persisted_consent(source, monkeypatch):
    from starlette.testclient import TestClient
    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN
    repo, observations = source
    selections = selection_observer(monkeypatch)
    inspected, consent = review(repo, ["conversation.cards"])
    client = TestClient(app, raise_server_exceptions=False, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})
    response = client.post("/api/dashboard/agent-plugins/install", json={"identifier": repo.as_uri(),
        "inspected_sha": inspected["sha"], "capability_consent": consent, "enable": True})
    assert response.status_code == 200, response.text
    assert selections == [{"conversation.cards"}], f"enabled before consent: {selections}"
    assert observations == [frozenset({"conversation.cards"})]


def cli_console(monkeypatch):
    import io
    from rich.console import Console
    console = Console(file=io.StringIO(), width=160)
    monkeypatch.setattr(plugins_cmd, "_console", lambda: console)
    monkeypatch.setattr(plugins_cmd, "_is_tty", lambda: False)
    return console


# Each CLI entry path writes its selection through a different door; the reviewed grants must already be
# persisted at every one of them (and at the activation boundary the `source` fixture observes).
def test_cli_plain_enable_writes_selection_after_persisted_consent(source, monkeypatch):
    repo, observations = source
    cli_console(monkeypatch)
    selections = []
    monkeypatch.setattr(plugins_cmd, "_set_plugin_enabled", lambda name, **_: (
        selections.append(granted_capabilities(name)) or True))
    plugins_cmd.cmd_install(repo.as_uri(), enable=True, yes_deps=True, grant_capabilities=["conversation.cards"])
    assert selections == [{"conversation.cards"}], f"enabled before consent: {selections}"
    assert observations == [frozenset({"conversation.cards"})]


def test_cli_memory_provider_selection_follows_persisted_consent(source, monkeypatch):
    from hermes_cli import memory_setup
    repo, observations = source
    cli_console(monkeypatch)
    (repo / "__init__.py").write_text("class Probe(MemoryProvider):\n    pass\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "memory provider")
    # Provider dependency acquisition is substituted; selection and the config write are real.
    monkeypatch.setattr(memory_setup, "prepare_memory_provider_dependencies", lambda *a: None)
    selections = []
    save = plugins_cmd._save_memory_provider
    monkeypatch.setattr(plugins_cmd, "_save_memory_provider", lambda name: (
        selections.append(granted_capabilities(name)) or save(name)))
    plugins_cmd.cmd_install(repo.as_uri(), enable=True, yes_deps=True, grant_capabilities=["conversation.cards"])
    assert load_config()["memory"]["provider"] == "consent-demo"
    assert selections == [{"conversation.cards"}], f"provider selected before consent: {selections}"
    assert granted_capabilities("consent-demo") == {"conversation.cards"}
    assert not observations  # the memory lane activates through memory.provider, never report_activation


def test_cli_active_replacement_activates_after_persisted_consent(source, monkeypatch):
    from hermes_constants import get_hermes_home
    from pm import workspace
    repo, observations = source
    cli_console(monkeypatch)
    plugins_cmd.cmd_install(repo.as_uri(), enable=True, yes_deps=True, grant_capabilities=[])
    assert observations == [frozenset()]
    target = get_hermes_home() / "plugins" / "consent-demo"
    monkeypatch.setattr(workspace, "enabled_plugin_dirs", lambda **_: [target.resolve()])
    selections = []
    monkeypatch.setattr(plugins_cmd, "_set_plugin_enabled", lambda name, **_: selections.append(name) or True)
    plugins_cmd.cmd_install(repo.as_uri(), force=True, enable=True, yes_deps=True,
                            grant_capabilities=["conversation.cards"])
    assert not selections  # a replacement keeps PM's selection
    assert observations == [frozenset(), frozenset({"conversation.cards"})]
    assert granted_capabilities("consent-demo") == {"conversation.cards"}


def test_cli_unsupported_grant_refuses_before_any_selection(source, monkeypatch):
    repo, observations = source
    cli_console(monkeypatch)
    selections = []
    monkeypatch.setattr(plugins_cmd, "_set_plugin_enabled", lambda name, **_: selections.append(name) or True)
    with pytest.raises(SystemExit):
        plugins_cmd.cmd_install(repo.as_uri(), enable=True, yes_deps=True, grant_capabilities=["future.unsupported"])
    assert not selections and not observations
    assert not granted_capabilities("consent-demo")
    assert "consent-demo" not in load_config().get("plugins", {}).get("enabled", [])


# An explicit install approval is the whole set, so every install door persists exactly the reviewed
# subset and revokes omitted grants. Update re-consent alone keeps the union (it reviews additions).
def door_install(door, repo, approved, *, force):
    if door == "cli":
        plugins_cmd.cmd_install(repo.as_uri(), force=force, enable=True, yes_deps=True, grant_capabilities=approved)
        return None
    inspected, consent = review(repo, approved)
    if door == "rpc":
        from tui_gateway import server
        response = server.handle_request({"id": "narrow", "method": "plugins.manage", "params": {
            "action": "install", "identifier": repo.as_uri(), "force": force,
            "inspected_sha": inspected["sha"], "capability_consent": consent, "enable": True}})
        assert "result" in response, response
        return response["result"]
    from starlette.testclient import TestClient
    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN
    client = TestClient(app, raise_server_exceptions=False, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})
    response = client.post("/api/dashboard/agent-plugins/install", json={
        "identifier": repo.as_uri(), "force": force, "inspected_sha": inspected["sha"],
        "capability_consent": consent, "enable": True})
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.parametrize("door", ["rpc", "http", "cli"])
def test_reinstall_persists_exactly_the_reviewed_subset(source, monkeypatch, door):
    repo, observations = source
    if door == "cli":
        cli_console(monkeypatch)
    door_install(door, repo, ["conversation.cards", "llm.session_fork"], force=False)
    assert granted_capabilities("consent-demo") == {"conversation.cards", "llm.session_fork"}

    narrowed = door_install(door, repo, ["llm.side_question"], force=True)
    assert granted_capabilities("consent-demo") == {"llm.side_question"}
    assert observations[-1] == frozenset({"llm.side_question"}), observations
    if narrowed is not None:
        assert narrowed["capabilities"]["granted"] == ["llm.side_question"]
        assert narrowed["capabilities"]["pending"] == ["conversation.cards", "llm.session_fork"]

    declined = door_install(door, repo, [], force=True)
    assert not granted_capabilities("consent-demo")
    assert observations[-1] == frozenset(), observations
    assert load_config()["plugins"]["entries"]["consent-demo"]["granted_capabilities"] == []
    if declined is not None:
        assert declined["capabilities"]["granted"] == []
        assert declined["capabilities"]["pending"] == sorted(CAPS[:-1])
