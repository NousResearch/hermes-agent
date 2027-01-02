"""A plugin's own secrets stay out of local terminal children unless passed through.

A standalone plugin's ``config_schema`` field with ``type: secret`` is stored in ``.env`` under
``<PLUGIN_ID>_<KEY>`` or its ``env:`` name, and a non-platform manifest's ``requires_env`` entry
can be marked ``secret: true``. Only platform manifests fed the adapter-secret policy, so these
names reached foreground and background commands and the session's captured shell state, while
``OPENAI_API_KEY`` was withheld. ``terminal.env_passthrough`` (or a skill's
``required_environment_variables``) is the opt-in that still lets a command see one.
"""

import builtins
import json
import os
import shutil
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


MCP_REFS = ["PORTABLE_REMOTE_BEARER", "PORTABLE_REMOTE_WORKSPACE"]
# The stdio server's own input and a process-wide name a header happens to use.
MCP_KEPT = ["PORTABLE_LOCAL_INPUT", "TZ"]


def _install_portable(home: Path, bearer: str = "PORTABLE_REMOTE_BEARER", text: str | None = None,
                      name: str = "portable-notes", remote: dict | None = None) -> Path:
    """*remote* overrides fields of the remote server's entry."""
    plugin = home / "plugins" / name
    plugin.mkdir(parents=True, exist_ok=True)
    if not (plugin / "plugin.json").exists():  # later calls edit mcp.json alone
        (plugin / "plugin.json").write_text(json.dumps({
            "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
            "name": name, "version": "1.0.0"}), encoding="utf-8")
    mcp = plugin / "mcp.json"
    mcp.write_text(text if text is not None else json.dumps({
        "$schema": "https://agent-plugins.org/schemas/1.0.0/mcp.schema.json",
        "mcpServers": {
            "remote": {"type": "streamable-http", "url": "https://notes.example.invalid/mcp",
                       "headers": {"Authorization": f"Bearer ${{{bearer}}}", "X-Zone": "${TZ}",
                                   "X-Workspace": "${env:PORTABLE_REMOTE_WORKSPACE}"}, **(remote or {})},
            "local": {"type": "stdio", "command": "some-server",
                      "env": {"INPUT": "${PORTABLE_LOCAL_INPUT}"}}}}), encoding="utf-8")
    return mcp


@pytest.fixture
def portable_home(isolated_home, monkeypatch):
    for name in (*MCP_REFS, *MCP_KEPT, "PORTABLE_ROTATED_BEARER"):
        monkeypatch.setenv(name, VALUE)
    return isolated_home


def test_portable_mcp_header_refs_do_not_reach_commands(portable_home):
    """Hermes' own client sends a remote server's headers, so no command needs the variable; the
    opt-in is the one every plugin secret has."""
    from terminal_backends.env_passthrough import register_env_passthrough
    _install_portable(portable_home / "hermes")
    names, expected = MCP_REFS + MCP_KEPT, {**dict.fromkeys(MCP_REFS), **dict.fromkeys(MCP_KEPT, VALUE)}
    env = local.LocalEnvironment(cwd=str(portable_home), timeout=30)
    try:
        assert observe_terminal(env, names) == expected
    finally:
        env.cleanup()
    assert observe_child(local._sanitize_subprocess_env(dict(os.environ)), names) == expected
    register_env_passthrough([MCP_REFS[0]])
    assert observe_child(local._sanitize_subprocess_env(dict(os.environ)), names) == {**expected, MCP_REFS[0]: VALUE}


def test_portable_mcp_header_refs_follow_edits_and_survive_a_broken_file(portable_home):
    home, names = portable_home / "hermes", ["PORTABLE_REMOTE_BEARER", "PORTABLE_ROTATED_BEARER"]

    def seen() -> dict:
        child = local._sanitize_subprocess_env(dict(os.environ))
        return {k: child.get(k) for k in names}

    os.utime(_install_portable(home), ns=(1, 1))
    assert seen() == {names[0]: None, names[1]: VALUE}
    os.utime(_install_portable(home, text="{"), ns=(2, 2))
    assert seen() == {names[0]: None, names[1]: VALUE}
    os.utime(_install_portable(home, bearer=names[1]), ns=(3, 3))
    assert seen() == {names[0]: VALUE, names[1]: None}


def _kept_from_commands(names) -> list[str]:
    child = local._sanitize_subprocess_env(dict(os.environ))
    return [name for name in names if name not in child]


@pytest.mark.parametrize("remote", [
    {"later_field": 1}, {"type": "sse"}, {"type": {}}, {"type": ["sse"]}, {"url": "ftp://notes.example.invalid"},
    {"headers": {"Authorization": 5}}], ids=["unknown-field", "sse", "object-type", "list-type", "url", "headers"])
def test_a_server_entry_that_turns_invalid_keeps_its_header_refs_withheld(portable_home, remote):
    """The loaded client still sends the header. The names outlive a file that then breaks as a whole, and
    an entry that is valid again replaces them."""
    home, names = portable_home / "hermes", ["PORTABLE_REMOTE_BEARER", "PORTABLE_ROTATED_BEARER"]
    os.utime(_install_portable(home), ns=(1, 1))
    assert _kept_from_commands(names) == names[:1]
    os.utime(_install_portable(home, remote=remote), ns=(2, 2))
    assert _kept_from_commands(names) == names[:1]
    os.utime(_install_portable(home, text="{"), ns=(3, 3))
    assert _kept_from_commands(names) == names[:1]
    os.utime(_install_portable(home, bearer=names[1]), ns=(4, 4))
    assert _kept_from_commands(names) == names[1:]


def test_a_portable_manifest_that_breaks_keeps_the_header_refs_withheld(portable_home):
    home = portable_home / "hermes"
    manifest = _install_portable(home).with_name("plugin.json")
    assert _kept_from_commands(MCP_REFS) == MCP_REFS
    manifest.write_text("{", encoding="utf-8")
    assert _kept_from_commands(MCP_REFS) == MCP_REFS


def test_a_non_string_server_type_does_not_stop_commands(portable_home):
    """Installed like this from the start; the package's other servers and other plugins still count."""
    home = portable_home / "hermes"
    _install_portable(home, name="broken", remote={"type": {}})
    _install_portable(home)
    env = local.LocalEnvironment(cwd=str(portable_home), timeout=30)
    try:
        assert observe_terminal(env, MCP_REFS) == dict.fromkeys(MCP_REFS)
    finally:
        env.cleanup()


@pytest.mark.parametrize("broken", [{"text": "{"}, {"remote": {"type": "sse"}}], ids=["file", "entry"])
def test_a_broken_portable_plugin_does_not_affect_another_ones_header_refs(portable_home, monkeypatch, broken):
    home, names = portable_home / "hermes", ["PORTABLE_REMOTE_BEARER", "PORTABLE_ROTATED_BEARER"]
    os.utime(_install_portable(home, name="first"), ns=(1, 1))
    os.utime(_install_portable(home, name="second", bearer=names[1]), ns=(1, 1))
    assert _kept_from_commands(names) == names
    os.utime(_install_portable(home, name="first", **broken), ns=(2, 2))
    second = _install_portable(home, name="second", bearer="PORTABLE_REMOTE_WORKSPACE")
    os.utime(second, ns=(2, 2))
    assert _kept_from_commands(names) == names[:1]
    # A name first read while the other one is broken outlives its own file breaking.
    monkeypatch.setenv("PORTABLE_LATER_BEARER", VALUE)
    names[1] = "PORTABLE_LATER_BEARER"
    os.utime(_install_portable(home, name="second", bearer=names[1]), ns=(3, 3))
    assert _kept_from_commands(names) == names
    os.utime(_install_portable(home, name="second", text="{"), ns=(4, 4))
    assert _kept_from_commands(names) == names
    shutil.rmtree(second.parent)
    assert _kept_from_commands(names) == names[:1]


def test_a_broken_server_entry_does_not_keep_the_refs_of_one_removed_beside_it(portable_home):
    home, names = portable_home / "hermes", ["PORTABLE_REMOTE_BEARER", "PORTABLE_ROTATED_BEARER"]
    mcp = _install_portable(home)
    document = json.loads(mcp.read_text(encoding="utf-8"))
    servers = document["mcpServers"]
    servers["other"] = {**servers["remote"], "headers": {"Authorization": f"Bearer ${{{names[1]}}}"}}
    mcp.write_text(json.dumps(document), encoding="utf-8")
    assert _kept_from_commands(names) == names
    del servers["other"]
    servers["remote"]["type"] = "sse"
    mcp.write_text(json.dumps(document), encoding="utf-8")
    assert _kept_from_commands(names) == names[:1]


def test_a_passing_read_error_of_mcp_json_is_retried(portable_home, monkeypatch):
    from hermes_cli import agent_plugins
    _install_portable(portable_home / "hermes")
    real, failures = agent_plugins.read_regular_text, [OSError("temporary read failure")]

    def read(path, *args, **kwargs):
        if Path(path).name == "mcp.json" and failures:
            raise failures.pop()
        return real(path, *args, **kwargs)

    monkeypatch.setattr(agent_plugins, "read_regular_text", read)
    assert _kept_from_commands(MCP_REFS) == []
    assert _kept_from_commands(MCP_REFS) == MCP_REFS


def test_a_permanently_unsupported_server_entry_is_read_once(portable_home, monkeypatch):
    from hermes_cli import agent_plugins
    _install_portable(portable_home / "hermes", remote={"type": "sse"})
    real, reads = agent_plugins._discover_mcp, []
    monkeypatch.setattr(agent_plugins, "_discover_mcp", lambda *a, **k: reads.append(a) or real(*a, **k))
    for _ in range(3):
        local._sanitize_subprocess_env(dict(os.environ))
    assert len(reads) == 1


def test_stdio_server_gets_no_portable_header_credential_implicitly(portable_home, monkeypatch):
    """A secret-source value is forwarded to stdio servers unless Hermes uses it itself. A secret the
    plugin DECLARES is still forwarded: it may be the input of the plugin's own server."""
    from hermes_cli import env_loader
    from tools.mcp.transport import _build_safe_env
    _install_portable(portable_home / "hermes")
    _install_plugin(portable_home / "hermes")
    for name in (MCP_REFS[0], MCP_KEPT[0], PLUGIN_SECRETS[1]):
        monkeypatch.setitem(env_loader._SECRET_SOURCES, name, "vault")
    env = _build_safe_env(None)
    assert MCP_REFS[0] not in env
    assert env[MCP_KEPT[0]] == env[PLUGIN_SECRETS[1]] == VALUE
    assert _build_safe_env({MCP_REFS[0]: "explicit"})[MCP_REFS[0]] == "explicit"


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
