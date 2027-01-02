"""SDK access to native on-disk skill discovery (#181268)."""

import json
import os
from pathlib import Path

import pytest

from agent.runtime_cwd import reset_session_cwd, set_session_cwd
from agent.runtime_scope import push_state
from hermes_cli import plugins
from hermes_cli.plugin_host_wire import PluginHostError
from hermes_cli.plugin_sdk.policy import HostPolicy
from hermes_cli.plugins_loader import PluginHomeMoved
from hermes_constants import profile_tombstone_path, reset_hermes_home_override, set_hermes_home_override
from hermes_scope import Principal, Scope
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.registry import registry
from tools.skills_tool import find_all_skills, locate_skill, skill_search_dirs


_PROBE = """
from dataclasses import asdict
import json
import os
from pathlib import Path
from hermes_sdk import Plugin, ToolCall

plugin = Plugin()

@plugin.tool
def skill_discovery_probe(ctx: ToolCall, selector: str = "", initialize_after: str = ""):
    services = ctx.services
    if initialize_after:
        if initialize_after == "resolve":
            services.resolve_skill(selector)
        else:
            services.skill_discovery()
        services.data_dir.mkdir(parents=True)
        return {"pid": os.getpid()}
    discovery = services.skill_discovery()
    assert isinstance(discovery.selectors, tuple)
    match = services.resolve_skill(selector) if selector else None
    assert isinstance(discovery.context.active_dir, Path)
    if match and match.path is not None:
        assert isinstance(match.path, Path) and isinstance(match.directory, Path)
    return json.loads(json.dumps({
        "pid": os.getpid(),
        **asdict(discovery),
        "existing": {skill.name: skill.enabled for skill in services.skills()},
        "match": asdict(match) if match else None,
    }, default=str))
"""


def _skill(root: Path, relative: str, name: str, body: str = "A fixture skill.") -> Path:
    directory = root / relative
    directory.mkdir(parents=True)
    md = directory / "SKILL.md"
    md.write_text(f"---\nname: {name}\ndescription: A fixture.\n---\n{body}\n", encoding="utf-8")
    return md


@pytest.fixture
def owner_layout(request):
    return getattr(request, "param", "default")


@pytest.fixture(params=["in_process", "host"])
def discovery_probe(request, tmp_path, monkeypatch, owner_layout):
    tmp_path = tmp_path.resolve()
    home = _home_with_plugins(tmp_path, monkeypatch, {"skill-discovery": _PROBE}, isolation=request.param)
    if owner_layout == "named":
        owner = tmp_path / "root" / ".hermes" / "profiles" / "owner"
        owner.parent.mkdir(parents=True)
        home.rename(owner)
        home = owner
    elif owner_layout == "custom":
        owner = tmp_path / "custom-home"
        home.rename(owner)
        home = owner
    monkeypatch.setenv("HERMES_HOME", str(home))
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    launch = tmp_path / "different-profile"
    _skill(launch / "skills", "unrelated", "unrelated")

    def probe(selector="", *, cwd=tmp_path, initialize_after=""):
        entry = registry.get_entry("skill_discovery_probe", scope=manager.scope_key)
        assert entry is not None
        token = set_hermes_home_override(launch)
        cwd_token = set_session_cwd(str(cwd))
        try:
            # Invoke the registered SDK handler for this manager with a different ambient home.
            result = entry.handler({"selector": selector, "initialize_after": initialize_after})
            if isinstance(result, str):
                result = json.loads(result)
        finally:
            reset_session_cwd(cwd_token)
            reset_hermes_home_override(token)
        if not initialize_after:
            assert "error" not in result, result
            assert (result["pid"] == os.getpid()) == (request.param == "in_process")
        return result

    try:
        assert not manager.failed_loads()
        yield tmp_path, home, probe
    finally:
        manager.unload()
        if request.param == "host":
            manager._plugin_host().shutdown()


@pytest.mark.parametrize("owner_layout", ["named"], indirect=True)
# The hosted child starts with the owner as its cwd, which prevents renaming it on Windows.
@pytest.mark.parametrize("retirement", ["tombstoned", pytest.param("missing", marks=pytest.mark.platforms("posix"))])
@pytest.mark.parametrize("operation", ["discover", "resolve"])
def test_fresh_skill_operations_refuse_retired_owner(discovery_probe, retirement, operation):
    base, home, probe = discovery_probe
    skill = _skill(home / "skills", "example", "example")
    assert probe("example")["match"]["path"] == str(skill)
    storage = home / "plugin-data" / "skill-discovery"
    assert not storage.exists()

    if retirement == "tombstoned":
        marker = profile_tombstone_path(home)
        marker.parent.mkdir()
        marker.touch()
        with pytest.raises(FileNotFoundError, match="Named profile home does not exist") as exc:
            probe("example", initialize_after=operation)
        assert str(home) in str(exc.value)
    else:
        home.rename(base / "removed-owner")
        # The manager already refuses a vanished owner before binding its profile.
        with pytest.raises((PluginHomeMoved, PluginHostError), match="no profile name leads to"):
            probe("example", initialize_after=operation)

    assert not storage.exists()
    assert home.exists() == (retirement == "tombstoned")


@pytest.mark.parametrize("owner_layout", ["default", "custom"], indirect=True)
def test_live_non_named_owner_keeps_skill_discovery(discovery_probe):
    _, home, probe = discovery_probe
    skill = _skill(home / "skills", "example", "example")
    result = probe("example")
    assert result["context"]["profile_home"] == str(home)
    assert result["selectors"] == ["example"]
    assert result["match"]["path"] == str(skill)
    assert not (home / "plugin-data" / "skill-discovery").exists()


def test_empty_external_root_changes_discovery_context(discovery_probe):
    base, home, probe = discovery_probe
    local = home / "skills"
    local.rename(home / "parked-skills")
    assert not local.exists()
    before = probe()
    assert before["context"]["active_dir"] == str(local)
    assert before["context"]["profile_home"] == str(home)
    assert before["context"]["roots"] == []
    assert before["selectors"] == []
    assert not local.exists()
    _skill(local, "example", "example")
    before = probe("example")

    external = base / "empty-external"
    external.mkdir()
    create = base / "empty-create"
    create.mkdir()
    with (home / "config.yaml").open("a", encoding="utf-8") as config:
        config.write(f"skills:\n  create_dir: {json.dumps(str(create))}\n"
                     f"  external_dirs: [{json.dumps(str(external))}]\n")
    after = probe("example")
    assert after["selectors"] == before["selectors"] == ["example"]
    assert after["context"]["roots"] == [
        {"tier": 1, "path": str(local)}, {"tier": 2, "path": str(create)}, {"tier": 3, "path": str(external)},
    ]
    assert after["context"] != before["context"]
    assert after["match"]["context"] == after["context"]


def test_exact_resolution_reports_native_identity_after_rename(discovery_probe):
    _, home, probe = discovery_probe
    local = home / "skills"
    first = _skill(local, "one/original", "shared")
    assert probe("shared")["match"]["path"] == str(first)
    second = _skill(local, "two/second", "shared", "A different skill.")
    ambiguous = probe("shared")
    assert set(ambiguous["selectors"]) == {"one/original", "two/second"}
    match = ambiguous["match"]
    assert match["error"].startswith("Ambiguous skill name ")
    assert set(match["matches"]) == {str(first), str(second)}
    assert set(match["load_names"]) == {"one/original", "two/second"}
    assert match["path"] is None and match["directory"] is None
    exact = probe("one/original")["match"]
    assert (exact["directory"], exact["path"]) == (str(first.parent), str(first))

    first.write_text(first.read_text(encoding="utf-8").replace("name: shared", "name: renamed"), encoding="utf-8")
    after = probe("renamed")
    assert after["match"]["path"] == str(first)
    assert after["context"] == ambiguous["context"]  # contents aren't part of scope identity
    assert probe("shared")["match"]["path"] == str(second)  # the consumer must compare locations
    assert probe("one/original")["match"]["path"] is None  # no longer an exact inventory selector
    assert probe(str(first.parent))["match"]["path"] is None
    assert probe("../different-profile/skills/unrelated")["match"]["path"] is None


def test_discovery_obeys_project_cwd_and_native_visibility(discovery_probe):
    base, home, probe = discovery_probe
    local = home / "skills"
    project = base / "project"
    (project / ".git").mkdir(parents=True)
    project_skills = project / ".hermes" / "skills"
    native = _skill(project_skills, "project-copy", "example", "Project wins.")
    local_copy = _skill(local, "local-copy", "example")
    _skill(local, "skip", "skip")
    _skill(local, ".archive/excluded", "excluded")
    with (home / "config.yaml").open("a", encoding="utf-8") as config:
        config.write(f"skills:\n  disabled: [skip]\n  trusted_project_dirs: [{json.dumps(str(project))}]\n")
    result = probe("example", cwd=project)
    assert result["context"]["cwd"] == str(project)
    assert result["context"]["roots"] == [{"tier": 0, "path": str(project_skills)}, {"tier": 1, "path": str(local)}]
    assert result["match"]["path"] == str(native)
    assert result["selectors"] == ["example"]
    assert result["existing"]["skip"] is False
    assert probe("skip", cwd=project)["match"]["path"] is None
    assert probe(".archive/excluded", cwd=project)["match"]["path"] is None
    assert probe("example")["match"]["path"] == str(local_copy)


@pytest.mark.platforms("posix")
def test_discovery_does_not_canonicalize_native_paths(discovery_probe):
    base, home, probe = discovery_probe
    raw = _skill(home / "skills", "linked", "linked")
    target = base / "linked-target.md"
    raw.rename(target)
    raw.symlink_to(target)
    found = probe("linked")["match"]
    assert found["path"] == str(raw)
    assert found["directory"] == str(raw.parent)


@pytest.mark.platforms("posix")
def test_discovery_resolves_same_root_alias_to_native_path(discovery_probe):
    _, home, probe = discovery_probe
    root = home / "skills"
    raw = _skill(root, "a/deep/real", "example")
    (root / "z").symlink_to(raw.parent, target_is_directory=True)

    token = set_hermes_home_override(home)
    try:
        assert [row["name"] for row in find_all_skills()] == ["example"]
        assert locate_skill("example", None, skill_search_dirs()[0]) == (None, raw.parent, raw)
    finally:
        reset_hermes_home_override(token)

    result = probe("example")
    assert result["selectors"] == ["example"]
    assert result["match"]["error"] is None
    assert (result["match"]["directory"], result["match"]["path"]) == (str(raw.parent), str(raw))
    assert probe("z")["match"]["path"] is None


def test_discovery_returns_selectors_without_skill_content(discovery_probe):
    _, home, probe = discovery_probe
    root = home / "skills"
    _skill(root, "with-description", "with-description")
    raw = _skill(root, "body-only", "body-only")
    body = "This entire one-line fixture is the skill body."
    raw.write_text(f"---\nname: body-only\n---\n{body}\n", encoding="utf-8")

    result = probe()
    assert set(result["selectors"]) == {"with-description", "body-only"}
    assert body not in json.dumps(result)
    assert "A fixture." not in json.dumps(result)


def test_hosted_agent_cannot_discover_host_skill_paths():
    def forbidden_home():
        pytest.fail("A hosted scope must be refused before resolving a local profile")

    policy = HostPolicy(forbidden_home)
    actor = Principal("test-actor")
    with push_state(scope=Scope("test-tenant", "test-agent", actor, owner=actor, can_administer=False)):
        with pytest.raises(PermissionError, match="not available to a hosted agent"):
            policy.skill_discovery()
        with pytest.raises(PermissionError, match="not available to a hosted agent"):
            policy.resolve_skill("example")
