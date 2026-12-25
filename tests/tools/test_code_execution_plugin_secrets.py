"""A plugin's own secrets stay out of ``execute_code`` scripts unless passed through.

The terminal scrub withholds the names a plugin keeps its secrets under (a ``config_schema`` field
with ``type: secret``, a ``requires_env`` entry marked ``secret``). ``execute_code`` drops names that
look like credentials and then admits the rest by prefix, so a plugin secret with an ordinary-looking
name (``USERBASE_PIN``, an ``env:`` name under ``XDG_``) reached every script while a terminal
command in the same session did not see it. ``terminal.env_passthrough`` or a skill's
``required_environment_variables`` remains the opt-in, as for the terminal.
"""

import os
from pathlib import Path

import pytest

from tests.tools._child_env_fixtures import child_env as _isolated_child_env
from tests.tools._child_env_fixtures import run_code
from tools.code_execution_env import _scrub_child_env

VALUE = "tok-TEST-plugin-value"
KEPT_VALUE = "kept-value"
# Declared by the manifest below; none has a credential-looking part and each starts with a prefix
# execute_code admits (``USER``, ``XDG_``, ``LANG``).
PLUGIN_SECRETS = ["USERBASE_PIN", "XDG_PROBE_SEAT", "LANGTOOL_REQUIRED_PHRASE"]
# Not secrets the plugin declares: a plain setting, an unmarked requires_env entry, an operator variable.
KEPT = ["USERBASE_REGION", "LANGTOOL_PLAIN_ENV", "USER_PLAIN_VAR"]
NAMES = PLUGIN_SECRETS + KEPT
EXPECTED = {**dict.fromkeys(PLUGIN_SECRETS), **dict.fromkeys(KEPT, KEPT_VALUE)}

MANIFEST = (
    "name: userbase\nversion: 0.0.1\ndescription: test\n"
    "requires_env:\n"
    "  - {name: LANGTOOL_REQUIRED_PHRASE, secret: true}\n"
    "  - LANGTOOL_PLAIN_ENV\n"
    "config_schema:\n"
    "  pin: {type: secret}\n"
    "  seat: {type: secret, env: XDG_PROBE_SEAT}\n"
    "  region: {type: str, default: eu}\n"
    "  shell: {type: secret, env: GOPROBE_SEAT}\n"
)
READ_NAMES = f"import json, os; print(json.dumps({{k: os.environ.get(k) for k in {NAMES!r}}}))"


@pytest.fixture
def plugin_home(_isolated_child_env, monkeypatch):  # health: allow F811 -- pytest fixture name doubles as the test parameter, the shape every file in tests/tools uses
    for name in PLUGIN_SECRETS:
        monkeypatch.setenv(name, VALUE)
    for name in KEPT:
        monkeypatch.setenv(name, KEPT_VALUE)
    home = Path(os.environ["HERMES_HOME"])
    home.mkdir(parents=True, exist_ok=True)
    return home


def _install_plugin(home: Path) -> None:
    plugin = home / "plugins" / "userbase"
    plugin.mkdir(parents=True, exist_ok=True)
    (plugin / "plugin.yaml").write_text(MANIFEST, encoding="utf-8")
    (plugin / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")


def test_script_does_not_see_plugin_secrets(plugin_home):
    """The same names reach the script until the plugin that declares them is installed."""
    assert run_code(READ_NAMES, mode="strict") == {**EXPECTED, **dict.fromkeys(PLUGIN_SECRETS, VALUE)}
    _install_plugin(plugin_home)
    assert run_code(READ_NAMES, mode="strict") == EXPECTED


def test_env_passthrough_opts_a_plugin_secret_back_in(plugin_home):
    from terminal_backends.env_passthrough import register_env_passthrough
    _install_plugin(plugin_home)
    register_env_passthrough([PLUGIN_SECRETS[0]])
    assert run_code(READ_NAMES, mode="strict") == {**EXPECTED, PLUGIN_SECRETS[0]: VALUE}


def test_client_toolchain_name_is_not_an_opt_in(plugin_home, monkeypatch):
    """A local session's client environment carries the toolchain names it lists; one a plugin
    declares secret stays out, the others travel."""
    monkeypatch.setenv("GOPROBE_SEAT", VALUE)
    monkeypatch.setenv("GOPROBE_ROOT", KEPT_VALUE)
    toolchain = frozenset({"GOPROBE_SEAT", "GOPROBE_ROOT"})
    assert _scrub_child_env(dict(os.environ), toolchain=toolchain)["GOPROBE_SEAT"] == VALUE
    _install_plugin(plugin_home)
    child = _scrub_child_env(dict(os.environ), toolchain=toolchain)
    assert {k: child.get(k) for k in sorted(toolchain)} == {"GOPROBE_ROOT": KEPT_VALUE, "GOPROBE_SEAT": None}
