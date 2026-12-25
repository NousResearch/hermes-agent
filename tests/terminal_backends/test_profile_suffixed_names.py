"""A profile-suffixed credential name is withheld with the name it stands for.

Secret-source hydration applies a vault entry ``<NAME>_<PROFILE>`` under that name and, for the
active profile, as ``<NAME>`` too (``agent/secret_sources/registry.py``). The child-env builders
judged the suffixed spelling by its own name, so the value they withhold as ``<NAME>`` still reached
the child under the second name, and a skill could declare that name for passthrough. Expectations
here are literal names, never read from the finished blocklist.
"""

import os
from pathlib import Path

import pytest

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
