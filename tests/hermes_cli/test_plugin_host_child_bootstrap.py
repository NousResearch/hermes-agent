"""``hermes_cli.plugin_host_child`` boots on a bare store interpreter.

In a PM install both spawn sites (``PluginHost`` and ``plugin_host_profiles._extract``) run
``sys.executable -P -m hermes_cli.plugin_host_child`` with only the repository on ``PYTHONPATH``, so
no third-party package is importable until ``hermes_bootstrap`` activates the committed environment.
A dependency imported before that killed every secondary profile's plugin host (#174894).
"""
import json
import subprocess
from contextlib import suppress

import pytest

from hermes_cli.plugin_host_wire import PROTOCOL_VERSION, Channel, PluginHostUnavailable, decode, encode
from hermes_cli.plugin_validate import validate_plugin_dir
from tests._fixtures import bare_entry
from tests._fixtures.bare_entry import module_argv, run_module, sandbox_env

committed_home = bare_entry.committed_home  # a real committed generation, the only way to the packages
MODULE = "hermes_cli.plugin_host_child"


@pytest.fixture(params=["default", "secondary"])
def host_env(request, tmp_path, committed_home):
    """The child's environment for the default profile and for ``profiles/second``."""
    home, env = committed_home
    if request.param == "secondary":
        home = home / "profiles" / "second"
        home.mkdir(parents=True)
    return {**sandbox_env(env, tmp_path), "HERMES_HOME": str(home)}


@pytest.mark.platforms("any")  # a real child interpreter: import paths and activation are per-OS
@pytest.mark.parametrize("mode", ["host", "extract"])
def test_plugin_host_child_activates_dependencies_before_importing_them(tmp_path, host_env, mode):
    plugin_dir = tmp_path / "provider"
    plugin_dir.mkdir()
    (plugin_dir / "__init__.py").write_text("", encoding="utf-8")
    args = ["--extract-profiles", str(plugin_dir), "_test_bare_provider"] if mode == "extract" else []

    # A host whose stdin is closed boots, then exits 0.
    done = run_module(MODULE, *args, env=host_env, cwd=tmp_path)

    assert done.returncode == 0, done.stderr
    if mode == "extract":
        assert json.loads(done.stdout) == {"profiles": []}


@pytest.mark.platforms("any")
def test_hosted_plugin_imports_a_dependency_and_answers_a_call(tmp_path, host_env):
    plugin = tmp_path / "inert"
    plugin.mkdir()
    (plugin / "plugin.yaml").write_text("name: inert\nversion: 1.0.0\ndescription: Reads YAML\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(
        "from ruamel.yaml import YAML\n\n\n"
        "def read(args):\n    return YAML(typ='safe').load(args)['answer']\n\n\n"
        "def register(ctx):\n    ctx.register_command('inert-read', read, description='Read YAML')\n", encoding="utf-8")
    report = validate_plugin_dir(plugin)
    assert report.ok, report.failures
    commands = {}

    def hermes(method, params, _origin):
        """Hermes' side of the channel: keep the registered command's reference."""
        assert (method, params["method"]) == ("ctx", "register_command"), params
        commands[params["args"][0]] = params["args"][1]["__callable__"]

    with subprocess.Popen(module_argv(MODULE), stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=host_env,
                          cwd=tmp_path, bufsize=0) as child:
        try:
            channel = Channel(child.stdout, child.stdin, hermes, name="test-host").start()
            assert channel.call("hello", {}, timeout=60)["protocol"] == PROTOCOL_VERSION
            channel.call("load", {
                "plugin_key": "inert", "load": 1, "plugin_id": "inert", "name": "inert", "path": str(plugin),
                "module_name": "hermes_plugins.inert", "entrypoint": False, "profile_name": "second",
                "manifest": {"name": "inert", "path": str(plugin)}, "ctx_methods": ["register_command"]}, timeout=60)
            answer = channel.call("invoke", {"ref": commands["inert-read"], "args": encode(["answer: 42"]),
                                             "kwargs": encode({})}, timeout=60)
            assert decode(answer) == 42
            with suppress(PluginHostUnavailable):  # the host may close the channel before its reply is out
                channel.call("shutdown", {}, timeout=60)
            channel.close()  # as PluginHost does: the host exits once its stdin ends
            assert child.wait(timeout=60) == 0
        finally:
            child.kill()
