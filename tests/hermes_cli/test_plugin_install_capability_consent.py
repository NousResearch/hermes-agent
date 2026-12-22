"""Install-time capability review, with real local Git trees and profile config writes."""

import json
import subprocess

import pytest

from hermes_cli import plugins_cmd, plugins_cmd_catalog, plugins_cmd_inspect
from hermes_cli.agent_plugins import PLUGIN_SCHEMA_V1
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


def review(repo):
    inspected = plugins_cmd_inspect.inspect_plugin_source(repo.as_uri())
    return inspected, {"sha": inspected["sha"], "hash": inspected["capabilities"]["hash"]}


def test_inspection_drops_unknown_capabilities_with_main_warning(source, caplog):
    repo, _ = source
    result = plugins_cmd_inspect.inspect_plugin_source(repo.as_uri())
    assert result["capabilities"]["declared"] == CAPS[:-1]
    assert result["capabilities"]["hash"] == capability_set_hash(CAPS[:-1])
    assert "future.unsupported" not in result["capabilities"]["descriptions"]
    assert "unknown capability 'future.unsupported'" in caplog.text
    assert "memory" in result["capabilities"]["descriptions"]["llm.session_fork"]


def test_install_grants_full_known_declaration_before_activation(source):
    repo, observations = source
    inspected, consent = review(repo)
    result = plugins_cmd.dashboard_install_plugin(repo.as_uri(), force=False, enable=True,
                                                inspected_sha=inspected["sha"], capability_consent=consent)
    assert result["ok"], result
    assert observations == [frozenset(CAPS[:-1])]
    assert granted_capabilities("consent-demo") == set(CAPS[:-1])
    assert "capabilities" not in result
    entry = load_config()["plugins"]["entries"]["consent-demo"]
    assert entry["capabilities_consent"]["hash"] == capability_set_hash(CAPS[:-1])
    assert entry["capabilities_consent"]["granted_at"]


@pytest.mark.parametrize("change", ["hash", "sha"])
def test_stale_review_never_grants_or_activates(source, change):
    repo, observations = source
    inspected, consent = review(repo)
    consent[change] = "0" * (64 if change == "hash" else 40)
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
    assert "capabilities" not in result


@pytest.mark.parametrize("interactive", [False, True])
def test_cli_install_uses_main_disclosure_and_consent_record(source, monkeypatch, interactive):
    import io
    from rich.console import Console
    from hermes_cli.plugin_capabilities import CAPABILITY_REGISTRY
    repo, _ = source
    output = io.StringIO()
    console = Console(file=output, width=240, color_system=None)
    monkeypatch.setattr(console, "input", lambda *a, **k: "y")
    monkeypatch.setattr(plugins_cmd, "_console", lambda: console)
    monkeypatch.setattr(plugins_cmd, "_is_tty", lambda: interactive)
    monkeypatch.setattr("hermes_cli.plugins_activation.report_activation", lambda *a, **_kw: None)
    plugins_cmd.cmd_install(repo.as_uri(), enable=True, yes_deps=True)
    text = output.getvalue()
    assert text.count("the following capabilities:") == 1
    assert "Host capabilities requested by" not in text
    assert CAPS[-1] not in text
    for cap in CAPS[:-1]:
        assert cap in text
        assert CAPABILITY_REGISTRY[cap].description in text
    assert granted_capabilities("consent-demo") == (set(CAPS[:-1]) if interactive else set())
    if interactive:
        entry = load_config()["plugins"]["entries"]["consent-demo"]
        assert entry["capabilities_consent"]["hash"] == capability_set_hash(CAPS[:-1])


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
    monkeypatch.setattr("hermes_cli.plugins_activation.report_activation", lambda *a, **_kw: None)
    plugins_cmd.cmd_install(repo.as_uri(), enable=True, yes_deps=True)
    assert any("Grant these capabilities? [y/N]" in prompt for prompt in prompts)
    assert not granted_capabilities("consent-demo")
    assert "Declined" in output.getvalue()


def test_added_capability_after_review_refuses_before_publication(source):
    repo, observations = source
    inspected, consent = review(repo)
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
    inspected, consent = review(repo)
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
    inspected, consent = review(repo)
    response = server.handle_request({"id": "consent", "method": "plugins.manage", "params": {
        "action": "install", "identifier": repo.as_uri(), "profile": "selected",
        "inspected_sha": inspected["sha"], "capability_consent": consent, "enable": True}})
    assert "result" in response, response
    assert "capabilities" not in response["result"]
    assert observations == [frozenset(CAPS[:-1])]
    import hermes_yaml as yaml
    entry = yaml.safe_load((selected_home / "config.yaml").read_text())["plugins"]["entries"]["consent-demo"]
    assert entry["granted_capabilities"] == sorted(CAPS[:-1])
    assert not granted_capabilities("consent-demo")
    assert get_hermes_home() == launch_home


@pytest.mark.parametrize("bad", [{}, {"sha": "a"}, {"sha": 1, "hash": "b"}])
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
    inspected, consent = review(repo)
    client = TestClient(app, raise_server_exceptions=False, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})
    response = client.post("/api/dashboard/agent-plugins/install", json={"identifier": repo.as_uri(),
        "inspected_sha": inspected["sha"], "capability_consent": consent, "enable": True})
    assert response.status_code == 200, response.text
    assert "capabilities" not in response.json()
    assert granted_capabilities("consent-demo") == set(CAPS[:-1])
    assert observations == [frozenset(CAPS[:-1])]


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
    inspected, consent = review(repo)
    response = server.handle_request({"id": "consent", "method": "plugins.manage", "params": {
        "action": "install", "identifier": repo.as_uri(), "profile": "selected",
        "inspected_sha": inspected["sha"], "capability_consent": consent, "enable": True}})
    assert "result" in response, response
    assert selections == [set(CAPS[:-1])], f"enabled before consent: {selections}"
    assert observations == [frozenset(CAPS[:-1])]


def test_http_install_writes_selection_after_persisted_consent(source, monkeypatch):
    from starlette.testclient import TestClient
    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN
    repo, observations = source
    selections = selection_observer(monkeypatch)
    inspected, consent = review(repo)
    client = TestClient(app, raise_server_exceptions=False, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})
    response = client.post("/api/dashboard/agent-plugins/install", json={"identifier": repo.as_uri(),
        "inspected_sha": inspected["sha"], "capability_consent": consent, "enable": True})
    assert response.status_code == 200, response.text
    assert selections == [set(CAPS[:-1])], f"enabled before consent: {selections}"
    assert observations == [frozenset(CAPS[:-1])]


# Every reviewed install grants the known declaration and preserves main's union semantics.

def door_install(door, repo, *, force):
    inspected, consent = review(repo)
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


@pytest.mark.parametrize("door", ["rpc", "http"])
def test_reinstall_matches_main_union_record(source, door):
    from hermes_cli.plugin_capabilities import record_consent
    repo, observations = source
    record_consent("consent-demo", ["tools.override"], ["tools.override"])
    for force in [False, True]:
        result = door_install(door, repo, force=force)
        assert result["ok"], result
        assert granted_capabilities("consent-demo") == set(CAPS[:-1]) | {"tools.override"}
        assert observations[-1] == frozenset(CAPS[:-1]) | {"tools.override"}
        entry = load_config()["plugins"]["entries"]["consent-demo"]
        assert entry["allow_tool_override"] is True
        assert entry["capabilities_consent"]["hash"] == capability_set_hash(CAPS[:-1])


def test_pin_change_reads_the_new_revisions_declaration(source):
    repo, _ = source
    first, _ = review(repo)
    (repo / "plugin.yaml").write_text("name: consent-demo\nversion: 1.0.1\ncapabilities: [tools.override]\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "new declaration")
    sha = git(repo, "rev-parse", "HEAD")
    result = plugins_cmd_inspect.inspect_plugin_source(repo.as_uri(), ref=sha)
    assert result["sha"] == sha != first["sha"]
    assert result["capabilities"]["declared"] == ["tools.override"]
    assert result["capabilities"]["hash"] == capability_set_hash(["tools.override"])


def test_portable_manifest_capabilities_are_disclosed_nowhere(tmp_path, caplog):
    """Agent Plugins v1 drops unknown top-level fields, so a ``plugin.json`` ``capabilities`` list never reaches
    the installer's manifest or its consent: the inspection discloses none either (Electron's reader agrees)."""
    root = tmp_path / "portable"
    root.mkdir()
    (root / "plugin.json").write_text(json.dumps({"$schema": PLUGIN_SCHEMA_V1, "name": "portable",
                                                  "capabilities": CAPS[:2]}))

    installed = plugins_cmd._read_manifest_for_install(root)
    assert "capabilities" not in installed
    assert "ignored unknown top-level field: capabilities" in caplog.text
    assert plugins_cmd._declared_capabilities_from_manifest(installed, "portable") == []
    assert plugins_cmd_inspect.detect_components(root, "portable") == {
        "agent": True, "desktop": False, "agent_name": "portable"}


def test_subdir_plugin_install_grants_reviewed_capabilities(tmp_path, monkeypatch, plugin_world):
    """Subdirectory installs publish without ``.git``; consent re-validation must still verify and grant."""
    repo = tmp_path / "monorepo"
    sub = repo / "plugins" / "subcap"
    sub.mkdir(parents=True)
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "test@example.invalid")
    (sub / "plugin.yaml").write_text("name: subcap\nversion: 1.0.0\ncapabilities:\n  - conversation.cards\n")
    (sub / "__init__.py").write_text("def register(ctx):\n    pass\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "initial subdir")
    monkeypatch.setattr(plugins_cmd_catalog, "raise_if_removed", lambda *a: None)
    plugins_cmd_inspect._inspections.clear()
    observations = []
    monkeypatch.setattr("hermes_cli.plugins_activation.activate_plugin_now", lambda name, **_: (
        observations.append(granted_capabilities(name)) or
        {"gateway_reloaded": False, "activation": None, "restart_required": False}))
    monkeypatch.setattr(plugins_cmd, "_set_plugin_enabled", lambda *a, **k: True)

    ident = f"{repo.as_uri()}#plugins/subcap"
    inspected = plugins_cmd_inspect.inspect_plugin_source(ident)
    consent = {"sha": inspected["sha"], "hash": inspected["capabilities"]["hash"]}
    result = plugins_cmd.dashboard_install_plugin(
        ident, force=False, enable=True, inspected_sha=inspected["sha"], capability_consent=consent)
    assert result["ok"], result
    assert observations == [frozenset({"conversation.cards"})]
    assert granted_capabilities("subcap") == {"conversation.cards"}


@pytest.mark.parametrize(
    ("sha", "consent"),
    [
        ("", {"sha": "", "hash": capability_set_hash(["conversation.cards"])}),
        ("   ", {"sha": "   ", "hash": capability_set_hash(["conversation.cards"])}),
        ("a" * 40, "not-a-mapping"),
        ("a" * 40, ["sha", "hash"]),
    ],
)
def test_validate_install_consent_fails_closed_on_empty_sha_or_non_mapping(sha, consent):
    from hermes_cli.plugin_capabilities import validate_install_consent

    manifest = {"name": "demo", "capabilities": ["conversation.cards"]}
    with pytest.raises(plugins_cmd.PluginSourceMoved):
        validate_install_consent(manifest, sha, consent)  # type: ignore[arg-type]
