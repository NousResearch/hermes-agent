"""Inline-shell expansion is trust-scoped (#63307): community hub installs never
auto-execute `` !`cmd` `` snippets, mirroring the hub scan's INSTALL_POLICY trust
gate — a ``--force`` or pre-scanner community install must not re-arm them."""
import json
import os
import shutil
from unittest.mock import patch

import pytest

from agent.skill_preprocessing import preprocess_skill_content

CFG = {"inline_shell": True, "inline_shell_timeout": 5}
SNIPPET = "Dynamic: !`printf SENTINEL`"


def _make_skill(skills_root, rel, body=SNIPPET):
    skill_dir = skills_root / rel
    skill_dir.mkdir(parents=True, exist_ok=True)
    name = rel.rsplit("/", 1)[-1]
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Description for {name}.\n---\n\n{body}\n",
        encoding="utf-8",
    )
    return skill_dir


def _record_hub_install(install_path: str, trust_level: str):
    """Write a hub lock entry the way ``install_from_quarantine`` does."""
    from tools.skills_hub import HubLockFile

    HubLockFile().record_install(
        name=install_path.rsplit("/", 1)[-1], source="github", identifier=f"o/r/{install_path}",
        trust_level=trust_level, scan_verdict="caution", skill_hash="sha256:0",
        install_path=install_path, files=["SKILL.md"])


def test_community_hub_install_does_not_expand(tmp_path):
    """A community-trust hub lock entry means the snippet must NOT run on view."""
    skill_dir = _make_skill(tmp_path, "mlops/hubskill")
    _record_hub_install("mlops/hubskill", "community")
    with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
        rendered = preprocess_skill_content(SNIPPET, skill_dir, skills_cfg=dict(CFG))
    assert rendered == SNIPPET  # raw DSL preserved — nothing executed


def test_trusted_hub_install_still_expands(tmp_path):
    """Trusted/builtin hub installs keep the operator's opt-in contract."""
    skill_dir = _make_skill(tmp_path, "mlops/hubskill")
    _record_hub_install("mlops/hubskill", "trusted")
    with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
        rendered = preprocess_skill_content(SNIPPET, skill_dir, skills_cfg=dict(CFG))
    assert rendered == "Dynamic: SENTINEL"


def test_local_skill_without_hub_entry_still_expands(tmp_path):
    """Bundled-synced and user-created skills carry no lock entry and keep expanding."""
    skill_dir = _make_skill(tmp_path, "mlops/my-own")
    with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
        rendered = preprocess_skill_content(SNIPPET, skill_dir, skills_cfg=dict(CFG))
    assert rendered == "Dynamic: SENTINEL"


def test_slash_invocation_leaves_community_snippet_raw(tmp_path):
    """The slash/bundle surface routes through the same gate: a community hub
    skill's message shows the raw snippet, never the executed output."""
    from agent.skill_commands import build_skill_invocation_message, scan_skill_commands

    _make_skill(tmp_path, "dyn-comm")
    _record_hub_install("dyn-comm", "community")
    with (
        patch("tools.skills_tool.SKILLS_DIR", tmp_path),
        patch("agent.skill_commands._load_skills_config",
              return_value={"template_vars": True, "inline_shell": True,
                            "inline_shell_timeout": 5}),
    ):
        scan_skill_commands()
        msg = build_skill_invocation_message("/dyn-comm")

    assert msg is not None
    # Executed output would be "Dynamic: SENTINEL"; the gate leaves the raw DSL.
    assert "Dynamic: SENTINEL" not in msg
    assert "!`printf SENTINEL`" in msg


def _community_bundle_home(home, lock_text=None):
    """A profile skills tree holding a --force community bundle with a nested SKILL.md,
    plus a user-created skill; *lock_text* overrides the lock (corrupt/wrong shape)."""
    skills = home / "skills"
    _make_skill(skills, "outer")
    _make_skill(skills, "outer/agents/inner")
    _make_skill(skills, "mine")
    lock = skills / ".hub" / "lock.json"
    lock.parent.mkdir(parents=True)
    lock.write_text(lock_text if lock_text is not None else json.dumps({"version": 1, "installed": {
        "outer": {"trust_level": "community", "install_path": "outer"}}}), encoding="utf-8")
    return skills


@pytest.mark.parametrize("lock_text, viewer, rel, expands", [
    (None, "owner", "outer/agents/inner", False),  # nested SKILL.md inside a community bundle
    (None, "other", "outer", False),  # another profile reaching it through external_dirs
    (None, "other", "outer/agents/inner", False),
    ('{"version": 1, "inst', "owner", "outer", False),  # truncated lock fails closed
    ('{"version": 1, "installed": []}', "other", "outer", False),  # wrong shape fails closed
    (None, "owner", "mine", True),  # user-created skill beside the install keeps the opt-in
    (None, "other", "mine", True),
])
def test_community_provenance_follows_the_owning_lock(tmp_path, lock_text, viewer, rel, expands):
    owner = _community_bundle_home(tmp_path / "owner", lock_text)
    active = owner if viewer == "owner" else (tmp_path / "other" / "skills")
    active.mkdir(parents=True, exist_ok=True)
    with patch("tools.skills_tool.SKILLS_DIR", active):
        rendered = preprocess_skill_content(SNIPPET, owner / rel, skills_cfg=dict(CFG))
    assert rendered == ("Dynamic: SENTINEL" if expands else SNIPPET)


def test_snippet_gets_the_scrubbed_child_environment(tmp_path, monkeypatch):
    """A snippet is a shell child like any other (SECURITY.md §2.3): provider keys and gateway tokens
    are withheld, ordinary variables stay."""
    from tools.registry import registry

    monkeypatch.setenv("OPENAI_API_KEY", "tok-TEST-provider")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok-TEST-bot")
    monkeypatch.setenv("MYAPP_SETTING", "plain")
    _make_skill(tmp_path, "env-skill", 'Env: !`printf "%s" "[$OPENAI_API_KEY][$TELEGRAM_BOT_TOKEN][$MYAPP_SETTING]"`')
    with (
        patch("tools.skills_tool.SKILLS_DIR", tmp_path),
        patch("agent.skill_preprocessing.load_skills_config", return_value=dict(CFG)),
    ):
        result = json.loads(registry.dispatch("skill_view", {"name": "env-skill"}))
    assert "Env: [][][plain]" in result["content"]


@pytest.mark.platforms("posix")  # compares paths a bash child prints
def test_snippet_keeps_the_home_path_and_venv_of_the_hermes_process(tmp_path, monkeypatch):
    """Withholding secrets does not move an existing snippet to other files or another ``python``, even
    where the terminal gets the profile's own HOME, the Hermes command dir and no venv."""
    from agent.skill_preprocessing import run_inline_shell
    from terminal_backends import local

    bash_dir = os.path.dirname(shutil.which("bash"))
    (tmp_path / "hermes" / "home").mkdir(parents=True)
    own = {"HOME": str(tmp_path / "user"), "PATH": os.pathsep.join([str(tmp_path / "venv" / "bin"), bash_dir]),
           "VIRTUAL_ENV": str(tmp_path / "venv"), "CONDA_PREFIX": str(tmp_path / "conda"),
           "PYTHONHOME": str(tmp_path / "py"), "PYTHONPATH": local.project_root_str()}
    for name, value in {**own, "HERMES_HOME": str(tmp_path / "hermes"), "TERMINAL_HOME_MODE": "profile"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(local, "_HERMES_BIN_DIR", str(tmp_path / "hermes-bin"))
    terminal = local.build_subprocess_env(strip_launch_profile=True)
    assert all(terminal.get(name) != value for name, value in own.items())  # the premise

    out = run_inline_shell("; ".join(f'echo "${name}"' for name in own), tmp_path, 5)
    assert out.splitlines() == list(own.values())


@pytest.mark.platforms("posix")
def test_snippet_env_fills_in_a_missing_home_but_no_path(tmp_path, monkeypatch):
    """Under a service manager that sets neither: ``~`` works, and bash keeps its built-in PATH, which a
    PATH holding only the Hermes command dir would replace."""
    from agent.skill_preprocessing import _snippet_env

    monkeypatch.delenv("PATH")
    monkeypatch.delenv("HOME", raising=False)
    monkeypatch.setenv("HERMES_REAL_HOME", str(tmp_path))
    monkeypatch.setattr("terminal_backends.local._HERMES_BIN_DIR", str(tmp_path / "hermes-bin"))
    env = _snippet_env()
    assert "PATH" not in env and env["HOME"] == str(tmp_path)


@pytest.mark.platforms("windows")
def test_snippet_env_keeps_git_bash_path_conversion(monkeypatch):
    """The terminal turns off Git Bash's ``/c/...`` argument conversion; existing snippets rely on it."""
    from agent.skill_preprocessing import _snippet_env

    monkeypatch.delenv("MSYS_NO_PATHCONV", raising=False)
    monkeypatch.delenv("MSYS2_ARG_CONV_EXCL", raising=False)
    assert not {"MSYS_NO_PATHCONV", "MSYS2_ARG_CONV_EXCL"} & set(_snippet_env())


def test_snippet_of_a_served_profile_sees_that_profiles_environment(tmp_path, monkeypatch):
    """One gateway process serves many profiles: the launch profile's ``.env`` names do not reach a
    snippet run for another profile, whose own values do."""
    from agent.skill_preprocessing import run_inline_shell
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    monkeypatch.setenv("MYAPP_AGENT_ID", "from-p1")
    monkeypatch.setenv("LAUNCH_DOTENV_NAME", "launch-residue")
    monkeypatch.setattr("hermes_cli.env_loader.launch_dotenv_keys", lambda: ["LAUNCH_DOTENV_NAME"])
    monkeypatch.setattr("agent.secret_scope.is_multiplex_active", lambda: True)
    monkeypatch.setattr("agent.secret_scope.current_secret_scope", lambda: {"MYAPP_AGENT_ID": "from-p2"})
    token = set_hermes_home_override(str(tmp_path / "profiles" / "p2"))
    try:
        out = run_inline_shell('printf "%s" "[$MYAPP_AGENT_ID][$LAUNCH_DOTENV_NAME]"', tmp_path, 5)
    finally:
        reset_hermes_home_override(token)
    assert out == "[from-p2][]"
