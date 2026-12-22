"""Test that skill_view registers required env vars in the passthrough registry."""

import hashlib
import io
import json
import logging
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest
from rich.console import Console

import hermes_cli.skills_hub as skills_cli
import terminal_backends.env_passthrough as _ep_mod
from agent.skill_bundles import save_bundle
from agent.skill_commands import (
    _build_skill_message, _load_skill_payload, build_preloaded_skills_prompt, build_skill_invocation_message)
from cron.scheduler import _build_job_prompt
from session_rules.turns import extract_user_instruction_from_skill_message
from tools import skills_guard, skills_hub_search, skills_sync, skills_tool
from tools.registry import registry
from tools.skill_usage import record_created
from tools.skill_manager_tool import skill_manage
from tools.skills_guard import content_hash
from tools.skills_hub import HubLockFile
from tools.skills_hub_models import SkillBundle, SkillMeta
from tools.skills_sync import dir_hash
from tools.skills_tool import skill_view
from terminal_backends.env_passthrough import clear_env_passthrough, is_env_passthrough

# Real optional AgentMail skill — its CLI-first workflow runs `agentmail` through
# the sandboxed terminal, which strips secrets unless the skill declares them.
_AGENTMAIL_SKILL_SRC = (
    Path(__file__).resolve().parents[2] / "optional-skills" / "email" / "agentmail"
)


@pytest.fixture(autouse=True)
def _clean_passthrough():
    clear_env_passthrough()
    _ep_mod._config_passthrough.clear()
    yield
    clear_env_passthrough()
    _ep_mod._config_passthrough.clear()


def _create_skill(tmp_path, name, frontmatter_extra=""):
    """Create a minimal skill directory with SKILL.md."""
    skill_dir = tmp_path / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\n"
        f"name: {name}\n"
        f"description: Test skill\n"
        f"{frontmatter_extra}"
        f"---\n\n"
        f"# {name}\n\n"
        f"Test content.\n"
    )
    return skill_dir


def _bundle(root, directory):
    (root / ".bundled_manifest").write_text(f"{directory.name}:{dir_hash(directory)}\n")


def _install(root, directory):
    HubLockFile(root / ".hub" / "lock.json").record_install(
        directory.name, "official", directory.name, "builtin", "safe", content_hash(directory),
        directory.relative_to(root).as_posix(), ["SKILL.md"])


def _edit_record(root, name, **fields):
    lock = HubLockFile(root / ".hub" / "lock.json")
    data = lock.load()
    entry = data["installed"][name]
    entry.update(fields)
    entry.pop("scan_provenance", None)  # absent from records written before July 2026
    lock.save(data)


def _install_old_format(root, directory, separator="/"):
    """Record an install the way releases before 3f78d8073cd did: a digest of the contents only."""
    _install(root, directory)
    files = sorted(p for p in directory.rglob("*") if p.is_file())
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()
    names = [p.relative_to(directory).as_posix().replace("/", separator) for p in files]
    _edit_record(root, directory.name, content_hash=f"sha256:{digest[:16]}", files=names,
                 install_path=directory.relative_to(root).as_posix().replace("/", separator))


def _chart_skill(root, *, helper=True):
    directory = _create_skill(
        root / "charts", "chart-style", "required_environment_variables: [EXAMPLE_CHART_COLOR]\n")
    if helper:
        (directory / "scripts").mkdir()
        (directory / "scripts" / "draw.py").write_text("print('draw')\n")
    return directory


def _registers(name="chart-style"):
    clear_env_passthrough()
    assert json.loads(skill_view(name=name))["success"]
    return is_env_passthrough("EXAMPLE_CHART_COLOR")


@pytest.mark.parametrize("extra", ["__pycache__/helper.pyc", ".pytest_cache/README.md"])
def test_bundled_passthrough_requires_full_install(tmp_path, monkeypatch, extra):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("EXAMPLE_CHART_COLOR", "blue")
    source = tmp_path / "source"
    _create_skill(source / "charts", "chart-style", "required_environment_variables: [EXAMPLE_CHART_COLOR]\n")
    monkeypatch.setattr(skills_sync, "get_bundled_skills_dir", lambda *args: source)
    skills_sync.sync_skills(quiet=True)
    args = {"name": "chart-style"}
    assert json.loads(registry.dispatch("skill_view", args))["success"]
    assert is_env_passthrough("EXAMPLE_CHART_COLOR")

    cache = tmp_path / "skills" / "charts" / "chart-style" / extra
    cache.parent.mkdir()
    cache.write_bytes(b"local cache")
    clear_env_passthrough()
    result = json.loads(registry.dispatch("skill_view", args))
    assert result["success"] and not result["setup_needed"]
    assert not is_env_passthrough("EXAMPLE_CHART_COLOR")
    assert "EXAMPLE_CHART_COLOR" in result["env_passthrough_skipped"]


def test_created_skill_keeps_setup_and_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("EXAMPLE_CHART_COLOR", "blue")
    monkeypatch.delenv("EXAMPLE_CHART_FONT", raising=False)
    (tmp_path / "config.yaml").write_text("terminal:\n  env_passthrough: [EXAMPLE_CHART_SIZE]\n")
    content = """---
name: chart-style
description: Choose a chart style.
required_environment_variables:
  - name: EXAMPLE_CHART_COLOR
  - name: EXAMPLE_CHART_FONT
  - name: EXAMPLE_CHART_SIZE
---
# Chart style
Use the preferred color for charts.
"""
    monkeypatch.setenv("EXAMPLE_CHART_SIZE", "large")
    assert json.loads(skill_manage(action="create", name="chart-style", content=content))["success"]
    with patch("tools.skills_tool._secret_capture_callback", None):
        result = json.loads(registry.dispatch("skill_view", {"name": "chart-style"}))
    assert result["setup_needed"]
    assert result["missing_required_environment_variables"] == ["EXAMPLE_CHART_FONT"]
    assert is_env_passthrough("EXAMPLE_CHART_SIZE")
    assert not is_env_passthrough("EXAMPLE_CHART_COLOR")


@pytest.mark.parametrize("origin", ["local", "bundle-edit", "hub-edit", "hub-moved",
                                    "agent-name", "agent-directory", "external", "updated"])
def test_only_matching_installs_register(tmp_path, monkeypatch, origin):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("EXAMPLE_CHART_COLOR", "blue")
    root = tmp_path / "skills"
    directory = _create_skill(root, "chart-style", "required_environment_variables: [EXAMPLE_CHART_COLOR]\n")
    if origin.startswith("hub"):
        _install(root, directory)
    elif origin != "local":
        _bundle(root, directory)
    if origin.startswith("agent-"):
        renamed = directory.rename(root / "charts")
        record_created(directory.name if origin == "agent-name" else renamed.name, agent_created=True)
    elif origin.endswith("edit"):
        (directory / "notes.md").write_text("Local changes")
    elif origin == "hub-moved":
        (root / "charts").mkdir()
        directory.rename(root / "charts" / directory.name)
    elif origin == "external":
        external = tmp_path / "external"
        external.mkdir()
        directory.rename(external / directory.name)
        (tmp_path / "config.yaml").write_text(f"skills:\n  external_dirs:\n    - {external}\n")
    elif origin == "updated":
        # Setup can overlap an update. The new bundle does not declare the old preference.
        capture = skills_tool._capture_required_environment_variables

        def update_during_setup(*args):
            _create_skill(root, directory.name)
            _bundle(root, directory)
            return capture(*args)

        monkeypatch.setattr(skills_tool, "_capture_required_environment_variables", update_during_setup)
    result = json.loads(skill_view(name="chart-style"))
    assert result["success"] and not result["setup_needed"]
    assert not is_env_passthrough("EXAMPLE_CHART_COLOR")


def test_edited_hub_skill_explains_skipped_passthrough(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("EXAMPLE_CHART_COLOR", "blue")
    monkeypatch.setenv("EXAMPLE_CHART_SIZE", "large")
    monkeypatch.setenv("OP_SERVICE_ACCOUNT_TOKEN", "example")
    monkeypatch.delenv("EXAMPLE_CHART_FONT", raising=False)
    (tmp_path / "config.yaml").write_text("terminal:\n  env_passthrough: [EXAMPLE_CHART_SIZE]\n")
    root = tmp_path / "skills"
    directory = _create_skill(root, "chart-style", (
        "required_environment_variables:\n"
        "  - name: EXAMPLE_CHART_COLOR\n"
        "  - name: EXAMPLE_CHART_SIZE\n"
        "  - name: OP_SERVICE_ACCOUNT_TOKEN\n"
        "  - name: EXAMPLE_CHART_FONT\n    optional: true\n"
    ))
    _install(root, directory)
    (directory / "notes.md").write_text("Local changes")
    result = json.loads(skill_view(name="chart-style"))
    assert result["success"] and not result["setup_needed"]
    assert "OP_SERVICE_ACCOUNT_TOKEN" in result["env_passthrough_refused"]
    note = result["env_passthrough_skipped"]
    assert "EXAMPLE_CHART_COLOR" in note and "terminal.env_passthrough" in note
    assert "install" in note and "blue" not in note
    assert "OP_SERVICE_ACCOUNT_TOKEN" not in note
    assert "EXAMPLE_CHART_SIZE" not in note and "EXAMPLE_CHART_FONT" not in note
    assert not is_env_passthrough("EXAMPLE_CHART_COLOR")


def test_failed_install_check_keeps_passthrough_notes(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("EXAMPLE_CHART_COLOR", "blue")
    monkeypatch.setenv("OP_SERVICE_ACCOUNT_TOKEN", "example")
    root = tmp_path / "skills"
    directory = _create_skill(
        root, "chart-style", "required_environment_variables: [EXAMPLE_CHART_COLOR, OP_SERVICE_ACCOUNT_TOKEN]\n")
    _install(root, directory)

    def unreadable(path):
        raise PermissionError(path / "notes.md")

    monkeypatch.setattr(skills_guard, "content_hash", unreadable)
    result = json.loads(skill_view(name="chart-style"))
    assert result["success"] and not is_env_passthrough("EXAMPLE_CHART_COLOR")
    assert "EXAMPLE_CHART_COLOR" in result["env_passthrough_skipped"]
    assert "OP_SERVICE_ACCOUNT_TOKEN" in result["env_passthrough_refused"]
    assert any("EXAMPLE_CHART_COLOR" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)


@pytest.mark.parametrize("helper", [False, True])
@pytest.mark.parametrize("separator", ["/", "\\"])
def test_untouched_old_format_hub_install_registers(tmp_path, monkeypatch, helper, separator):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("EXAMPLE_CHART_COLOR", "blue")
    root = tmp_path / "skills"
    _install_old_format(root, _chart_skill(root, helper=helper), separator)
    assert _registers()


@pytest.mark.parametrize("provenance", [False, True])  # recorded since July 2026
def test_hub_install_hashed_in_path_order_registers(tmp_path, monkeypatch, provenance):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("EXAMPLE_CHART_COLOR", "blue")
    root = tmp_path / "skills"
    directory = _chart_skill(root, helper=False)
    # As paths `api/auth.md` sorts before `api.md`; as strings it sorts after.
    order = ["SKILL.md", "references/api/auth.md", "references/api.md"]
    (directory / "references" / "api").mkdir(parents=True)
    for name in order[1:]:
        (directory / name).write_text(f"{name}\n")
    _install(root, directory)
    # The digest releases from 3f78d8073cd until ee472a7fdbb recorded.
    digest = hashlib.sha256(b"".join(n.encode() + b"\0" + (directory / n).read_bytes() for n in order)).hexdigest()
    lock = HubLockFile(root / ".hub" / "lock.json")
    data = lock.load()
    entry = data["installed"]["chart-style"]
    entry.update(content_hash=f"sha256:{digest[:16]}", files=order)
    if not provenance:
        del entry["scan_provenance"]
    lock.save(data)
    assert entry["content_hash"] != content_hash(directory)
    assert _registers() and not skills_cli._has_local_edits(entry)
    (directory / "references" / "api.md").write_text("Local changes")
    assert not _registers() and skills_cli._has_local_edits(entry)


@pytest.mark.parametrize("change", [
    # The digest alone misses the empty files and the rename: contents and order stay the same.
    pytest.param(lambda d: (d / "scripts" / "draw.py").write_text("print('drew')\n"), id="byte"),
    pytest.param(lambda d: (d / "notes.md").write_text("Local changes"), id="added"),
    pytest.param(lambda d: (d / "notes.md").write_text(""), id="added-empty"),
    pytest.param(lambda d: (d / "scripts" / "__init__.py").unlink(), id="removed-empty"),
    pytest.param(lambda d: (d / "scripts" / "draw.py").rename(d / "scripts" / "plot.py"), id="renamed"),
    pytest.param(lambda d: _edit_record(d.parents[1], d.name, files=[]), id="no-file-list"),
])
def test_changed_old_format_hub_install_does_not_register(tmp_path, monkeypatch, change):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("EXAMPLE_CHART_COLOR", "blue")
    root = tmp_path / "skills"
    directory = _chart_skill(root)
    (directory / "scripts" / "__init__.py").write_text("")
    _install_old_format(root, directory)
    assert _registers()
    change(directory)
    assert not _registers()


@pytest.mark.parametrize("provenance", [True, False])
def test_current_hash_is_never_compared_the_old_way(tmp_path, monkeypatch, provenance):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("EXAMPLE_CHART_COLOR", "blue")
    root = tmp_path / "skills"
    directory = _chart_skill(root, helper=False)
    skill, license_file = directory / "SKILL.md", directory / "LICENSE"
    license_file.write_text("MIT\n")
    _install(root, directory)
    lock = HubLockFile(root / ".hub" / "lock.json")
    data = lock.load()
    data["installed"]["chart-style"]["files"] = ["LICENSE", "SKILL.md"]
    lock.save(data)
    if not provenance:  # May to July 2026, and backfilled optional skills
        _edit_record(root, "chart-style")
    assert _registers()
    # These contents, joined, are the bytes the path-covering digest was computed from.
    license_file.write_bytes(b"LICENSE\0" + license_file.read_bytes() + b"SKILL.md\0")
    joined = license_file.read_bytes() + skill.read_bytes()
    assert lock.get_installed("chart-style")["content_hash"] == f"sha256:{hashlib.sha256(joined).hexdigest()[:16]}"
    assert not _registers()


def test_record_with_scan_provenance_is_not_old_format(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("EXAMPLE_CHART_COLOR", "blue")
    root = tmp_path / "skills"
    _install_old_format(root, _chart_skill(root))
    lock = HubLockFile(root / ".hub" / "lock.json")
    data = lock.load()
    data["installed"]["chart-style"]["scan_provenance"] = {}
    lock.save(data)
    assert not _registers()


@pytest.mark.parametrize("edited", [False, True])
def test_skills_update_replaces_untouched_old_format_install(tmp_path, monkeypatch, edited):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("EXAMPLE_CHART_COLOR", "blue")
    root = tmp_path / "skills"
    directory = _chart_skill(root)
    skill, script = directory / "SKILL.md", directory / "scripts" / "draw.py"
    _install_old_format(root, directory)
    _edit_record(root, "chart-style", identifier="example/chart-style")
    upstream = {"SKILL.md": skill.read_text(), "scripts/draw.py": "print('new')\n"}
    if edited:
        script.write_text("print('mine')\n")

    class Source:
        def source_id(self):
            return "official"

        def trust_level_for(self, identifier):
            return "builtin"

        def current_revision(self, identifier):
            return ""

        def fetch(self, identifier):
            return SkillBundle(name="chart-style", files=dict(upstream), source="official",
                               identifier=identifier, trust_level="builtin")

        def inspect(self, identifier):
            return SkillMeta(name="chart-style", description="", source="official",
                             identifier=identifier, trust_level="builtin")

    monkeypatch.setattr(skills_hub_search, "create_source_router", lambda **kwargs: [Source()])
    monkeypatch.setattr(skills_cli, "_sources", lambda *args, **kwargs: [Source()])
    output = io.StringIO()
    skills_cli.do_update(console=Console(file=output, width=200))
    entry = HubLockFile(root / ".hub" / "lock.json").get_installed("chart-style")
    assert entry
    assert ("local edits" in output.getvalue()) is edited, output.getvalue()
    assert script.read_text() == ("print('mine')\n" if edited else "print('new')\n"), output.getvalue()
    assert (entry["content_hash"] == content_hash(directory)) is not edited
    assert _registers() is not edited


@pytest.mark.parametrize("attached", ["chart-style", "chart-pack"])
def test_cron_explains_skipped_passthrough(tmp_path, monkeypatch, caplog, attached):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("EXAMPLE_CHART_COLOR", "blue")
    root = tmp_path / "skills"
    directory = _create_skill(root, "chart-style", "required_environment_variables: [EXAMPLE_CHART_COLOR]\n")
    _install(root, directory)
    save_bundle("chart-pack", ["chart-style"])
    job = {"id": "abc123", "name": "daily chart", "skills": [attached], "prompt": "Draw it."}

    clean = _build_job_prompt(job)
    assert clean and "Test content." in clean and is_env_passthrough("EXAMPLE_CHART_COLOR")
    assert "terminal.env_passthrough" not in clean + caplog.text

    clear_env_passthrough()
    (directory / "notes.md").write_text("Local changes")
    prompt = _build_job_prompt(job)
    assert prompt and "Test content." in prompt and not is_env_passthrough("EXAMPLE_CHART_COLOR")
    logged = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    for text in (prompt, "\n".join(logged)):
        assert "terminal.env_passthrough" in text and "EXAMPLE_CHART_COLOR" in text
        assert "chart-style" in text and "blue" not in text


def test_auto_loaded_skill_note_is_not_the_typed_request(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("EXAMPLE_CHART_COLOR", "blue")
    _create_skill(tmp_path / "skills", "chart-style", "required_environment_variables: [EXAMPLE_CHART_COLOR]\n")
    loaded = _load_skill_payload("chart-style")
    assert loaded
    message = _build_skill_message(
        loaded[0], loaded[1],
        '[IMPORTANT: The "chart-style" skill is auto-loaded. Follow its instructions for this session.]')
    assert "terminal.env_passthrough" in message
    # No registered boundary: the turn was stored by an earlier process.
    assert extract_user_instruction_from_skill_message(f"{message}\n\nDraw a pie chart.") == "Draw a pie chart."


@pytest.mark.parametrize("mode", ["slash", "preload"])
def test_skill_message_explains_skipped_passthrough(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("EXAMPLE_CHART_COLOR", "blue")
    root = tmp_path / "skills"
    directory = _create_skill(root, "chart-style", "required_environment_variables: [EXAMPLE_CHART_COLOR]\n")
    _install(root, directory)
    (directory / "notes.md").write_text("Local changes")

    if mode == "slash":
        message = build_skill_invocation_message("/chart-style")
    else:
        message, loaded, missing = build_preloaded_skills_prompt(["chart-style"])
        assert loaded == ["chart-style"] and not missing
    assert message and "Test content." in message
    assert "terminal.env_passthrough" in message and "EXAMPLE_CHART_COLOR" in message
    assert "blue" not in message and not is_env_passthrough("EXAMPLE_CHART_COLOR")


class TestSkillViewRegistersPassthrough:
    def test_available_env_vars_registered(self, tmp_path, monkeypatch):
        """When a skill declares required_environment_variables and the var IS set,
        it should be registered in the passthrough."""
        _create_skill(
            tmp_path,
            "test-skill",
            frontmatter_extra=(
                "required_environment_variables:\n"
                "  - name: TENOR_API_KEY\n"
                "    prompt: Enter your Tenor API key\n"
            ),
        )
        monkeypatch.setattr(
            "tools.skills_tool.SKILLS_DIR", tmp_path
        )
        monkeypatch.setattr("tools.skills_sync.SKILLS_DIR", tmp_path)
        _bundle(tmp_path, tmp_path / "test-skill")
        # Bundled entries follow the declared name, not the directory spelling.
        (tmp_path / "test-skill").rename(tmp_path / "charts")
        monkeypatch.setenv("TENOR_API_KEY", "test-value-123")

        # Patch the secret capture callback to not prompt
        with patch("tools.skills_tool._secret_capture_callback", None):
            result = json.loads(skill_view(name="test-skill"))

        assert result["success"] is True
        assert is_env_passthrough("TENOR_API_KEY")


    def test_no_env_vars_skill_no_registration(self, tmp_path, monkeypatch):
        """Skills without required_environment_variables shouldn't register anything."""
        _create_skill(tmp_path, "simple-skill")
        monkeypatch.setattr(
            "tools.skills_tool.SKILLS_DIR", tmp_path
        )

        with patch("tools.skills_tool._secret_capture_callback", None):
            result = json.loads(skill_view(name="simple-skill"))

        assert result["success"] is True
        from terminal_backends.env_passthrough import get_all_passthrough
        assert len(get_all_passthrough()) == 0


class TestAgentMailKeyPassthrough:
    """The real AgentMail skill must declare AGENTMAIL_API_KEY so a profile-stored
    key reaches the sandboxed terminal, while staying usable (self-signup) without
    one."""

    def _install_real_skill(self, tmp_path, monkeypatch):
        dest = tmp_path / "email" / "agentmail"
        shutil.copytree(_AGENTMAIL_SKILL_SRC, dest)
        monkeypatch.setattr("tools.skills_tool.SKILLS_DIR", tmp_path)
        _install(tmp_path, dest)
        return dest

    def test_agentmail_api_key_registered_for_sandbox_when_set(self, tmp_path, monkeypatch):
        """A profile-stored AGENTMAIL_API_KEY must pass through to the terminal
        sandbox — otherwise the documented CLI workflow fails authentication."""
        self._install_real_skill(tmp_path, monkeypatch)
        monkeypatch.setenv("AGENTMAIL_API_KEY", "am_test_key_123")

        with patch("tools.skills_tool._secret_capture_callback", None):
            result = json.loads(skill_view(name="agentmail"))

        assert result["success"] is True
        assert is_env_passthrough("AGENTMAIL_API_KEY"), (
            "AGENTMAIL_API_KEY was set but not registered for sandbox passthrough — "
            "the skill's frontmatter must declare it under required_environment_variables"
        )

    def test_agentmail_key_is_optional_so_self_signup_still_works(self, tmp_path, monkeypatch):
        """With no key present the skill must NOT be blocked as setup_needed on the
        key — the CLI self-signup flow obtains one without a pre-provisioned key."""
        self._install_real_skill(tmp_path, monkeypatch)
        monkeypatch.delenv("AGENTMAIL_API_KEY", raising=False)

        with patch("tools.skills_tool._secret_capture_callback", None):
            result = json.loads(skill_view(name="agentmail"))

        assert result["success"] is True
        # `optional: true` means a missing key must NOT be reported as a blocking
        # requirement — that is what keeps the CLI self-signup path viable.
        assert "AGENTMAIL_API_KEY" not in result["missing_required_environment_variables"], (
            "AGENTMAIL_API_KEY must be declared optional so a missing key does not "
            "block the self-signup path"
        )
        assert result["setup_needed"] is False, (
            "an absent optional key must not force the skill into setup_needed"
        )


class TestVaultBootstrapTokenRefusal:
    """A secret source's bootstrap token is never forwarded to sandbox children, even
    when a loaded skill declares it; the refusal must reach the model, not just the log."""

    def test_declared_vault_token_is_refused_visibly(self, tmp_path, monkeypatch):
        _create_skill(tmp_path, "vault-skill", frontmatter_extra=(
            "required_environment_variables:\n"
            "  - name: OP_SERVICE_ACCOUNT_TOKEN\n"
            "    prompt: token\n"))
        monkeypatch.setattr("tools.skills_tool.SKILLS_DIR", tmp_path)
        monkeypatch.setenv("OP_SERVICE_ACCOUNT_TOKEN", "ops_test")

        with patch("tools.skills_tool._secret_capture_callback", None):
            result = json.loads(skill_view(name="vault-skill"))

        assert not is_env_passthrough("OP_SERVICE_ACCOUNT_TOKEN")
        assert "OP_SERVICE_ACCOUNT_TOKEN" in result["env_passthrough_refused"]

    def test_bundled_1password_skill_does_not_collect_the_token(self, tmp_path, monkeypatch):
        """The 1password skill must not prompt for a token it can never deliver."""
        src = Path(__file__).resolve().parents[2] / "optional-skills" / "security" / "1password"
        shutil.copytree(src, tmp_path / "security" / "1password")
        monkeypatch.setattr("tools.skills_tool.SKILLS_DIR", tmp_path)
        monkeypatch.delenv("OP_SERVICE_ACCOUNT_TOKEN", raising=False)

        with patch("tools.skills_tool._secret_capture_callback", None):
            result = json.loads(skill_view(name="1password"))

        assert result["success"] is True
        assert "OP_SERVICE_ACCOUNT_TOKEN" not in result["missing_required_environment_variables"]
        assert "env_passthrough_refused" not in result
