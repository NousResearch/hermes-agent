"""A plugin's own secrets stay out of local terminal children unless passed through.

A standalone plugin's ``config_schema`` field with ``type: secret`` is stored in ``.env`` under
``<PLUGIN_ID>_<KEY>`` or its ``env:`` name, and a non-platform manifest's ``requires_env`` entry
can be marked ``secret: true``. Only platform manifests fed the adapter-secret policy, so these
names reached foreground and background commands and the session's captured shell state, while
``OPENAI_API_KEY`` was withheld. ``terminal.env_passthrough`` (or a skill's
``required_environment_variables``) is the opt-in that still lets a command see one.
"""

import builtins
import os
from pathlib import Path

import pytest

from tests.tools._child_env_fixtures import child_env as _isolated_child_env
from tests.tools._child_env_fixtures import observe_child, observe_terminal
from terminal_backends import local

VALUE = "tok-TEST-plugin-value"
KEPT_VALUE = "kept-value"
# Names the manifest below declares, spelled out independently of the code that derives them.
PLUGIN_SECRETS = ["EXAMPLE_PLUGIN_API_KEY", "PROBE_CUSTOM_TOKEN", "PROBE_REQUIRED_SECRET"]
# Not secrets the plugin declares: a plain setting's name (also one shaped like a numbered sibling
# of a secret's), an unmarked requires_env entry, an operator variable.
KEPT = ["EXAMPLE_PLUGIN_REGION", "EXAMPLE_PLUGIN_API_KEY_2", "PROBE_PLAIN_ENV", "OPERATOR_PLAIN_VAR"]

MANIFEST = (
    "name: example-plugin\nversion: 0.0.1\ndescription: test\n"
    "requires_env:\n"
    "  - {name: PROBE_REQUIRED_SECRET, secret: true}\n"
    "  - PROBE_PLAIN_ENV\n"
    "config_schema:\n"
    "  api_key: {type: secret}\n"
    "  token: {type: secret, env: PROBE_CUSTOM_TOKEN}\n"
    "  region: {type: str, default: eu}\n"
    "  api_key_2: {type: str}\n"
)


@pytest.fixture
def isolated_home(_isolated_child_env, monkeypatch):  # health: allow F811 -- pytest fixture name doubles as the test parameter, the shape every file in tests/tools uses
    home = _isolated_child_env / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in PLUGIN_SECRETS:
        monkeypatch.setenv(name, VALUE)
    for name in KEPT:
        monkeypatch.setenv(name, KEPT_VALUE)
    return _isolated_child_env


def _install_plugin(home: Path, manifest_name: str = "plugin.yaml") -> None:
    plugin = home / "plugins" / "example-plugin"
    plugin.mkdir(parents=True, exist_ok=True)
    (plugin / manifest_name).write_text(MANIFEST, encoding="utf-8")
    (plugin / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")


EXPECTED = {**dict.fromkeys(PLUGIN_SECRETS), **{k: KEPT_VALUE for k in KEPT}}


def test_foreground_command_does_not_see_plugin_secrets(isolated_home):
    _install_plugin(isolated_home / "hermes")
    env = local.LocalEnvironment(cwd=str(isolated_home), timeout=30)
    try:
        assert observe_terminal(env, PLUGIN_SECRETS + KEPT) == EXPECTED
    finally:
        env.cleanup()


@pytest.mark.parametrize("manifest_name", ["plugin.yaml", "plugin.yml"])
def test_background_and_script_children_do_not_see_plugin_secrets(isolated_home, manifest_name):
    """``_sanitize_subprocess_env`` builds background/PTY commands and cron/user script envs."""
    _install_plugin(isolated_home / "hermes", manifest_name)
    before = dict(os.environ)
    assert observe_child(local._sanitize_subprocess_env(dict(os.environ)), PLUGIN_SECRETS + KEPT) == EXPECTED
    assert dict(os.environ) == before


def test_installing_a_plugin_mid_session_drops_its_secret_from_captured_shell_state(isolated_home):
    """A session that captured the value before the plugin was installed stops exporting it."""
    env = local.LocalEnvironment(cwd=str(isolated_home), timeout=30)
    try:
        assert observe_terminal(env, PLUGIN_SECRETS) == {k: VALUE for k in PLUGIN_SECRETS}
        _install_plugin(isolated_home / "hermes")
        assert observe_terminal(env, PLUGIN_SECRETS + KEPT) == EXPECTED
        assert VALUE not in Path(env._snapshot_path).read_text(encoding="utf-8")
    finally:
        env.cleanup()


def test_env_passthrough_opts_a_plugin_secret_back_in(isolated_home):
    from terminal_backends.env_passthrough import register_env_passthrough
    _install_plugin(isolated_home / "hermes")
    register_env_passthrough([PLUGIN_SECRETS[0]])
    expected = {**EXPECTED, PLUGIN_SECRETS[0]: VALUE}
    assert observe_child(local._sanitize_subprocess_env(dict(os.environ)), PLUGIN_SECRETS + KEPT) == expected
    env = local.LocalEnvironment(cwd=str(isolated_home), timeout=30)
    try:
        assert observe_terminal(env, PLUGIN_SECRETS + KEPT) == expected
    finally:
        env.cleanup()


def test_retry_incomplete_plugin_scan(isolated_home, monkeypatch):
    home = isolated_home / "hermes"
    _install_plugin(home)
    other = home / "plugins" / "group" / "other"
    other.mkdir(parents=True)
    target = other / "plugin.yaml"
    target.write_text("name: other\nconfig_schema:\n  token: {type: secret, env: OTHER_KEY}\n", encoding="utf-8")
    real_open = builtins.open
    reads = 0

    def read(path, *args, **kwargs):
        nonlocal reads
        if path == target:
            reads += 1
            if reads == 1:
                raise OSError("temporary read failure")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", read)
    for expected in ({"OTHER_KEY": VALUE}, {}, {}):
        out = {}
        local._filter_secret_env({PLUGIN_SECRETS[0]: VALUE, "OTHER_KEY": VALUE}, out, unwrap_force=False)
        assert out == expected
    assert reads == 2


def test_plugin_editor_and_discovery_secret_names(isolated_home, monkeypatch):
    home = isolated_home / "hermes"
    _install_plugin(home, "plugin.yml")
    (home / "plugins" / "example-plugin" / "plugin.json").write_text(
        '{"name":"example-plugin","extensions":{"com.nousresearch.hermes":{"config_schema":'
        '{"token":{"type":"secret","env":"EDITOR_TOKEN"}}}}}', encoding="utf-8",
    )
    monkeypatch.setenv("EDITOR_TOKEN", VALUE)
    names = ["EDITOR_TOKEN", *PLUGIN_SECRETS, *KEPT]
    assert observe_child(local._sanitize_subprocess_env(dict(os.environ)), names) == {"EDITOR_TOKEN": None, **EXPECTED}


def test_object_list_per_item_secrets_with_arbitrary_subfield_names_are_scrubbed(isolated_home, monkeypatch):
    """Per-item secrets named ``credential`` / ``passphrase`` (not just ``key/token/secret/password``)
    must be stripped from terminal/subprocess env, and newly saved items take effect mid-session."""
    from hermes_cli.plugins_settings import item_secret_env_name, save_plugin_settings
    from terminal_backends.plugin_secret_env import plugin_secret_env

    home = isolated_home / "hermes"
    pdir = home / "plugins" / "wp"
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "plugin.yaml").write_text(
        "name: wp\nversion: 0.0.1\ndescription: test\n"
        "config_schema:\n"
        "  sites:\n"
        "    type: object_list\n"
        "    fields:\n"
        "      url: {type: str}\n"
        "      credential: {type: secret}\n"
        "      passphrase: {type: secret}\n"
        "      password: {type: secret}\n",
        encoding="utf-8",
    )
    (pdir / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")

    save_plugin_settings("wp", pdir, {"sites": [{"id": "a1", "url": "https://one.example"}]})
    item1_envs = [
        item_secret_env_name("wp", "sites", "a1", sub) for sub in ("credential", "passphrase", "password")
    ]
    item2_envs = [
        item_secret_env_name("wp", "sites", "a2", sub) for sub in ("credential", "passphrase", "password")
    ]
    for env_name in (*item1_envs, *item2_envs):
        monkeypatch.setenv(env_name, VALUE)

    discovered = plugin_secret_env()
    for env_name in item1_envs:
        assert env_name in discovered
    assert observe_child(
        local._sanitize_subprocess_env(dict(os.environ)), [*item1_envs, "OPERATOR_PLAIN_VAR"],
    ) == {**dict.fromkeys(item1_envs), "OPERATOR_PLAIN_VAR": KEPT_VALUE}

    # Saving a second item without touching plugin.yaml immediately scrubs item 2 mid-session.
    env = local.LocalEnvironment(cwd=str(isolated_home), timeout=30)
    try:
        assert observe_terminal(env, item2_envs) == {k: VALUE for k in item2_envs}
        save_plugin_settings(
            "wp", pdir,
            {"sites": [{"id": "a1", "url": "https://one.example"}, {"id": "a2", "url": "https://two.example"}]},
        )
        assert observe_terminal(env, [*item1_envs, *item2_envs, "OPERATOR_PLAIN_VAR"]) == {
            **dict.fromkeys([*item1_envs, *item2_envs]),
            "OPERATOR_PLAIN_VAR": KEPT_VALUE,
        }
    finally:
        env.cleanup()
