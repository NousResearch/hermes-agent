"""A profile-suffixed credential name is withheld with the name it stands for.

Secret-source hydration applies a vault entry ``<NAME>_<PROFILE>`` under that name and, for the
active profile, as ``<NAME>`` too (``agent/secret_sources/registry.py``). The child-env builders
judged the suffixed spelling by its own name, so the value they withhold as ``<NAME>`` still reached
the child under the second name, and a skill could declare that name for passthrough. Expectations
here are literal names, never read from the finished blocklist.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import secret_scope
from agent import terminal_env_registry
from agent.terminal_env_provider import TerminalEnvironmentProvider
from gateway.session_managed_worker import _worker_env
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.tools._child_env_fixtures import child_env as _isolated_child_env
from tests.tools._child_env_fixtures import observe_child, observe_terminal
from terminal_backends import local
from terminal_backends.env_passthrough import is_env_passthrough, register_env_passthrough
from terminal_backends.remote_common import resolve_passthrough_env
from tools.code_execution_env import _scrub_child_env

VALUE = "value-under-a-second-name"

# The active profile's spelling of a provider key and of a bot credential: withheld from the
# commands the agent runs, left as they were for a child Hermes runs for itself.
WITHHELD = ["OPENAI_API_KEY_WORK", "ANTHROPIC_API_KEY_WORK", "openai_api_key_work",
            "TELEGRAM_BOT_TOKEN_WORK", "SLACK_SIGNING_SECRET_WORK"]
# Not the active profile's spelling of a Hermes credential: an operator tool's own name, another
# profile's suffix, a suffixed name hydration never applies under the shorter name, a plain setting.
ORDINARY = ["MY_TOOL_TOKEN_WORK", "OPENAI_API_KEY_OTHER", "OPENAI_BASE_URL_WORK", "MY_TOOL_SETTING"]
NAMES = WITHHELD + ORDINARY


@pytest.fixture
def isolated_home(_isolated_child_env):  # health: allow F811 -- pytest fixture name doubles as the test parameter, the shape every file in tests/tools uses
    return _isolated_child_env


def _serve_profile(root: Path, monkeypatch, name: str = "work", config: str = "") -> Path:
    """Make ``<root>/hermes/profiles/<name>`` the active home, with *config* as its config.yaml."""
    home = root / "hermes" / "profiles" / name
    home.mkdir(parents=True, exist_ok=True)
    if config:
        (home / "config.yaml").write_text(config, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def _set(monkeypatch, names=NAMES) -> None:
    for name in names:
        monkeypatch.setenv(name, VALUE)


def _expected(withheld=WITHHELD, kept=ORDINARY) -> dict:
    return {**dict.fromkeys(withheld), **{k: VALUE for k in kept}}


def test_terminal_command_never_sees_the_suffixed_spelling(isolated_home, monkeypatch):
    _serve_profile(isolated_home, monkeypatch)
    _set(monkeypatch)
    before = dict(os.environ)
    env = local.LocalEnvironment(cwd=str(isolated_home), timeout=30)
    try:
        assert observe_terminal(env, NAMES) == _expected()
    finally:
        env.cleanup()
    assert dict(os.environ) == before  # withheld per child, never removed from the parent


@pytest.mark.parametrize("builder", ["foreground", "background", "nonterminal"])
def test_child_env_builders_withhold_the_suffixed_spelling(isolated_home, monkeypatch, builder):
    _serve_profile(isolated_home, monkeypatch)
    _set(monkeypatch)
    factories = {
        "foreground": lambda: local._make_run_env({}),
        "background": lambda: local._sanitize_subprocess_env(dict(os.environ)),
        "nonterminal": local.hermes_subprocess_env,
    }
    assert observe_child(factories[builder](), NAMES) == _expected()


@pytest.mark.parametrize("builder", ["own_gateway", "served_helper", "credentialed"])
def test_children_hermes_runs_for_itself_keep_the_suffixed_spelling(isolated_home, monkeypatch, builder):
    """A profile's own gateway restart and its ``key_cmd`` helper may be configured by the suffixed
    name with the value only in the process environment: those children get what they got before."""
    home = _serve_profile(isolated_home, monkeypatch)
    _set(monkeypatch)
    factories = {
        "own_gateway": lambda: local.gateway_child_env(home),
        "served_helper": lambda: local.served_profile_child_env(inherit_credentials=True),
        "credentialed": lambda: local.hermes_subprocess_env(inherit_credentials=True),
    }
    assert observe_child(factories[builder](), NAMES) == _expected(withheld=[], kept=NAMES)


def test_suffixed_spelling_cannot_be_declared_for_passthrough(isolated_home, monkeypatch):
    _serve_profile(isolated_home, monkeypatch)
    _set(monkeypatch)
    assert sorted(register_env_passthrough(NAMES)) == sorted(WITHHELD)
    assert [n for n in NAMES if is_env_passthrough(n)] == ORDINARY
    for child in (local._make_run_env({}), local._sanitize_subprocess_env(dict(os.environ)),
                  _scrub_child_env(dict(os.environ))):
        assert {k: child.get(k) for k in NAMES} == _expected()
    forwarded, _unset = resolve_passthrough_env(hermes_env_loader=dict)
    assert {k: forwarded.get(k) for k in NAMES} == _expected()


def test_hyphenated_profile_name_uses_its_underscore_suffix(isolated_home, monkeypatch):
    _serve_profile(isolated_home, monkeypatch, name="my-team")
    names = ["OPENAI_API_KEY_MY_TEAM", "OPENAI_API_KEY_TEAM", "OPENAI_API_KEY_WORK"]
    _set(monkeypatch, names)
    child = local._sanitize_subprocess_env(dict(os.environ))
    assert {k: child.get(k) for k in names} == _expected(withheld=names[:1], kept=names[1:])


def test_default_profile_has_no_suffixed_spelling(isolated_home, monkeypatch):
    """Hydration applies no second name on the default profile, so nothing more is withheld there."""
    _set(monkeypatch)
    for child in (local._make_run_env({}), local._sanitize_subprocess_env(dict(os.environ)),
                  local.hermes_subprocess_env()):
        assert {k: child.get(k) for k in NAMES} == _expected(withheld=[], kept=NAMES)
    assert register_env_passthrough(NAMES) == []


def test_suffixed_spelling_of_a_key_declared_mid_session_leaves_the_live_session(isolated_home, monkeypatch):
    """A terminal session that exported the suffixed name before config declared its target stops
    exporting it on the next command."""
    name = "THETA_PROXY_KEY_WORK"
    home = _serve_profile(isolated_home, monkeypatch, config="model:\n  provider: theta\n")
    monkeypatch.setenv(name, VALUE)
    env = local.LocalEnvironment(cwd=str(isolated_home), timeout=30)
    try:
        assert observe_terminal(env, [name]) == {name: VALUE}
        config = home / "config.yaml"
        config.write_text("model:\n  provider: theta\n  key_env: THETA_PROXY_KEY\n", encoding="utf-8")
        os.utime(config, ns=(1, 1))
        assert observe_terminal(env, [name]) == {name: None}
    finally:
        env.cleanup()


def test_suffixed_spelling_of_a_plugin_secret_stays_in_the_live_session(isolated_home, monkeypatch):
    """A plugin's own secret may be declared for passthrough by name, so its suffixed spelling is an
    ordinary name: an export of it inside the session is still there on the next command."""
    _serve_profile(isolated_home, monkeypatch)
    monkeypatch.setattr(local, "plugin_env_names", lambda: (frozenset({"PROBE_CUSTOM_TOKEN"}), frozenset()))
    env = local.LocalEnvironment(cwd=str(isolated_home), timeout=30)
    try:
        env.execute("export PROBE_CUSTOM_TOKEN_WORK=kept")
        assert observe_terminal(env, ["PROBE_CUSTOM_TOKEN_WORK"]) == {"PROBE_CUSTOM_TOKEN_WORK": "kept"}
    finally:
        env.cleanup()


def test_suffixed_spelling_of_a_plugin_header_credential_is_withheld(isolated_home, monkeypatch):
    """Hermes' own MCP client sends the variable an ``mcp.json`` header names, so its suffixed spelling
    is withheld with it, from the live session too. Declaring that spelling by name lets commands have it."""
    home = _serve_profile(isolated_home, monkeypatch)
    names = ["PORTABLE_NOTES_TOKEN", "PORTABLE_NOTES_TOKEN_WORK", "PORTABLE_NOTES_TOKEN_OTHER"]
    _set(monkeypatch, names)
    env = local.LocalEnvironment(cwd=str(isolated_home), timeout=30)
    try:
        assert observe_terminal(env, names) == _expected(withheld=[], kept=names)
        plugin = home / "plugins" / "portable-notes"
        plugin.mkdir(parents=True)
        schemas = "https://agent-plugins.org/schemas/1.0.0/"
        (plugin / "plugin.json").write_text(json.dumps({
            "$schema": f"{schemas}plugin.schema.json", "name": "portable-notes"}), encoding="utf-8")
        (plugin / "mcp.json").write_text(json.dumps({
            "$schema": f"{schemas}mcp.schema.json", "mcpServers": {"remote": {
                "type": "streamable-http", "url": "https://notes.example.invalid/mcp",
                "headers": {"Authorization": "Bearer ${PORTABLE_NOTES_TOKEN}"}}}}), encoding="utf-8")
        assert observe_terminal(env, names) == _expected(withheld=names[:2], kept=names[2:])
        assert VALUE not in [line.partition("=")[2].strip("'\"") for line in
                             Path(env._snapshot_path).read_text(encoding="utf-8").splitlines()
                             if "PORTABLE_NOTES_TOKEN_WORK" in line]
        background = local._sanitize_subprocess_env(dict(os.environ))
        assert observe_child(background, names) == _expected(withheld=names[:2], kept=names[2:])
        register_env_passthrough(names[1:2])
        assert observe_terminal(env, names) == _expected(withheld=names[:1], kept=names[1:])
    finally:
        env.cleanup()


class _StripOnlyBackend(TerminalEnvironmentProvider):
    """Declares a credential name to strip and provides no backend of its own."""

    name = "acme"
    display_name = "Acme"
    is_remote = False
    is_container = False
    strip_env_keys = frozenset({"ACME_BACKEND_TOKEN"})

    def is_available(self):
        return False

    def create_environment(self, **kwargs):
        raise RuntimeError("strip-only provider: no environment of its own")


@pytest.fixture
def backend_strip_key():
    terminal_env_registry._reset_for_tests()
    terminal_env_registry.register_provider(_StripOnlyBackend())
    try:
        yield
    finally:
        terminal_env_registry._reset_for_tests()


def test_suffixed_spelling_of_a_backend_strip_key_is_withheld(isolated_home, monkeypatch, backend_strip_key):
    _serve_profile(isolated_home, monkeypatch)
    names = ["ACME_BACKEND_TOKEN_WORK", "ACME_BACKEND_TOKEN_OTHER"]
    _set(monkeypatch, names)
    for child in (local._make_run_env({}), local._sanitize_subprocess_env(dict(os.environ)),
                  local.hermes_subprocess_env()):
        assert {k: child.get(k) for k in names} == _expected(withheld=names[:1], kept=names[1:])


def test_scope_held_suffixed_strip_key_is_not_added_back(isolated_home, monkeypatch, backend_strip_key):
    """A declared name the profile's own scope holds is added after the filter; the suffixed
    spelling of a strip key is left out there too."""
    _serve_profile(isolated_home, monkeypatch)
    names = ["ACME_BACKEND_TOKEN_WORK", "MY_TOOL_TOKEN_WORK"]
    register_env_passthrough(names)
    token = secret_scope.set_secret_scope(dict.fromkeys(names, VALUE))
    try:
        child = local._make_run_env({})
    finally:
        secret_scope.reset_secret_scope(token)
    assert {k: child.get(k) for k in names} == _expected(withheld=names[:1], kept=names[1:])


@pytest.mark.parametrize("inherit_credentials", [False, True])
def test_child_of_another_served_agent_gets_no_suffixed_name_from_the_process_env(
        isolated_home, monkeypatch, inherit_credentials):
    """The process serves `work` from another launch home without binding it: that agent's child
    gets its suffixed names from its own `.env` or secret source, never from the launch process."""
    work = isolated_home / "hermes" / "profiles" / "work"
    work.mkdir(parents=True)
    _set(monkeypatch)
    child = local.served_profile_child_env(target_home=work, inherit_credentials=inherit_credentials)
    assert observe_child(child, NAMES) == _expected()


def test_bound_and_target_suffix_are_each_judged(isolated_home, monkeypatch):
    """One agent's suffix can end with the other's (`work`, `key-work`); a name is withheld when
    either reading of it is a withheld credential."""
    target = isolated_home / "hermes" / "profiles" / "key-work"
    target.mkdir(parents=True)
    _serve_profile(isolated_home, monkeypatch)
    names = ["HERMES_LANGFUSE_SECRET_KEY_WORK", "OPENAI_API_KEY_KEY_WORK", "MY_TOOL_TOKEN_KEY_WORK"]
    _set(monkeypatch, names)
    child = local.served_profile_child_env(target_home=target, inherit_credentials=True)
    assert observe_child(child, names) == _expected(withheld=names[:2], kept=names[2:])



# Launched as `work`, serving `other`: the process env holds the launch agent's suffixed names.
SERVED_WITHHELD = WITHHELD + ["OPENAI_API_KEY_OTHER"]
SERVED_ORDINARY = ["MY_TOOL_TOKEN_WORK", "OPENAI_BASE_URL_WORK", "MY_TOOL_SETTING", "OPENAI_API_KEY_THIRD"]
SERVED_NAMES = SERVED_WITHHELD + SERVED_ORDINARY


@pytest.fixture
def serving_other(isolated_home, monkeypatch):
    """`work` is the launch agent and `other` the bound one; yields `other`'s home."""
    _serve_profile(isolated_home, monkeypatch)
    other = isolated_home / "hermes" / "profiles" / "other"
    other.mkdir(parents=True)
    _set(monkeypatch, SERVED_NAMES)
    token = set_hermes_home_override(other)
    try:
        yield other
    finally:
        reset_hermes_home_override(token)


@pytest.mark.parametrize("builder", ["foreground", "background", "nonterminal", "served", "served_credentialed",
                                     "gateway", "managed_worker"])
def test_served_agent_children_get_no_launch_agent_suffixed_name(serving_other, builder):
    """A suffixed name of the launch agent that is only in the process environment is that agent's
    credential: the children of another agent served by the same process do not get it."""
    factories = {
        "foreground": lambda: local._make_run_env({}),
        "background": lambda: local._sanitize_subprocess_env(dict(os.environ)),
        "nonterminal": local.hermes_subprocess_env,
        "served": local.served_profile_child_env,
        "served_credentialed": lambda: local.served_profile_child_env(inherit_credentials=True),
        "gateway": lambda: local.gateway_child_env(serving_other),
        "managed_worker": lambda: _worker_env(SimpleNamespace(profile_id=str(serving_other))),
    }
    assert observe_child(factories[builder](), SERVED_NAMES) == _expected(SERVED_WITHHELD, SERVED_ORDINARY)


def test_launch_agent_suffixed_name_cannot_be_declared_while_another_agent_is_served(serving_other):
    assert sorted(register_env_passthrough(SERVED_NAMES)) == sorted(SERVED_WITHHELD)
    assert [n for n in SERVED_NAMES if is_env_passthrough(n)] == SERVED_ORDINARY


def test_launch_agent_suffixed_spelling_of_a_declared_key_leaves_the_served_agents_session(
        serving_other, monkeypatch):
    names = ["THETA_PROXY_KEY_WORK", "THETA_PROXY_KEY_OTHER", "THETA_PROXY_KEY_THIRD"]
    _set(monkeypatch, names)
    env = local.LocalEnvironment(cwd=str(serving_other), timeout=30)
    try:
        assert observe_terminal(env, names) == _expected(withheld=[], kept=names)
        config = serving_other / "config.yaml"
        config.write_text("model:\n  provider: theta\n  key_env: THETA_PROXY_KEY\n", encoding="utf-8")
        os.utime(config, ns=(1, 1))
        assert observe_terminal(env, names) == _expected(withheld=names[:2], kept=names[2:])
    finally:
        env.cleanup()


def test_launch_agents_own_credentialed_child_keeps_its_suffixed_name_while_serving_another(serving_other):
    child = local.hermes_subprocess_env(inherit_credentials=True)
    assert observe_child(child, WITHHELD) == _expected(withheld=[], kept=WITHHELD)


def test_scope_held_launch_agent_suffixed_strip_key_is_not_added_back(serving_other, backend_strip_key):
    names = ["ACME_BACKEND_TOKEN_WORK", "ACME_BACKEND_TOKEN_OTHER", "MY_TOOL_TOKEN_WORK"]
    register_env_passthrough(names)
    token = secret_scope.set_secret_scope(dict.fromkeys(names, VALUE))
    try:
        child = local._make_run_env({})
    finally:
        secret_scope.reset_secret_scope(token)
    assert {k: child.get(k) for k in names} == _expected(withheld=names[:2], kept=names[2:])
