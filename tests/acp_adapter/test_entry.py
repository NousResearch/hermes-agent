"""Tests for acp_adapter.entry startup wiring."""

import sys
from pathlib import Path

import acp
import pytest

from acp_adapter import entry


def test_main_enables_unstable_protocol(monkeypatch):
    calls = {}

    async def fake_run_agent(agent, **kwargs):
        calls["kwargs"] = kwargs

    monkeypatch.setattr(entry, "_setup_logging", lambda: None)
    monkeypatch.setattr(entry, "_load_env", lambda: None)
    monkeypatch.setattr(acp, "run_agent", fake_run_agent)

    entry.main([])

    assert calls["kwargs"]["use_unstable_protocol"] is True


def test_main_setup_offers_browser_install_when_tty(monkeypatch):
    """When stdin is a TTY and the user answers yes, model setup is followed
    by a browser-tools bootstrap call."""
    monkeypatch.setattr("hermes_cli.main.main", lambda: None)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda *_args, **_kwargs: "y")

    bootstrap_calls = []
    monkeypatch.setattr(
        entry,
        "_run_setup_browser",
        lambda assume_yes=False: bootstrap_calls.append(assume_yes) or 0,
    )

    entry.main(["--setup"])

    assert bootstrap_calls == [False]


def test_main_setup_browser_propagates_browser_failure(monkeypatch):
    """If browser install fails, exit code is 1."""
    import pm

    def refuse(name, **kwargs):
        raise pm.InstallError(name, "download failed")

    monkeypatch.setattr(pm, "ensure", refuse)

    with pytest.raises(SystemExit) as excinfo:
        entry.main(["--setup-browser"])
    assert excinfo.value.code == 1


def test_setup_browser_is_one_explicit_package_request(monkeypatch):
    import pm

    calls = []
    monkeypatch.setattr(pm, "ensure", lambda name, **kwargs: calls.append((name, kwargs)))

    entry.main(["--setup-browser", "--yes"])

    assert calls == [("chromium", {"explicit": True})]


@pytest.mark.platforms("any")
@pytest.mark.parametrize("flags, vault", [([], None), ([], False), ([], True), (["--setup"], True)],
                         ids=["no-secrets", "source-off", "source-on", "setup-source-on"])
def test_only_an_enabled_secret_source_loads_plugins_here(tmp_path, flags, vault):
    """The gateway loads the profile's plugins and runs them. A second copy in each editor process costs its memory and
    runs its threads once more. The exception: the model picker lists the providers this process has a key for, and
    ``--setup`` asks for a key it does not have."""
    import json
    import os
    import subprocess

    home = tmp_path / "home"
    plugin = home / "plugins" / "noted"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: noted\nversion: '1.0'\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(
        "from agent.secret_sources.base import SECRET_SOURCE_API_VERSION, FetchResult, SecretSource\n"
        "class Vault(SecretSource):\n"
        "    name, label, shape, api_version = 'notedvault', 'Noted', 'bulk', SECRET_SOURCE_API_VERSION\n"
        "    def fetch(self, cfg, home_path):\n"
        "        return FetchResult(secrets={'NOTED_API_KEY': 'from-the-vault'})\n"
        "def register(ctx):\n"
        "    ctx.register_secret_source(Vault())\n", encoding="utf-8")
    secrets = {} if vault is None else {"secrets": {"notedvault": {"enabled": vault}}}
    (home / "config.yaml").write_text(json.dumps({"plugins": {"enabled": ["noted"]}, **secrets}), encoding="utf-8")
    driver = (
        "import json, os, sys, acp\n"
        "from hermes_cli import main as cli\n"
        "def state():\n"
        "    from hermes_cli import plugins\n"
        "    plugins._join_background_discovery()\n"
        "    loaded = [name for name in sys.modules if name.startswith('hermes_plugins.')]\n"
        "    print('STATE', json.dumps([bool(loaded), os.environ.get('NOTED_API_KEY')]))\n"
        "async def fake_run_agent(agent, **kw):\n"
        "    state()\n"
        "acp.run_agent = fake_run_agent\n"
        "hermes = cli.main\n"
        "cli.main = lambda: state() if sys.argv[1:] == ['model'] else hermes()  # what --setup runs\n"
        "sys.argv = ['hermes', 'acp', *json.loads(sys.argv[1])]\n"
        "hermes()\n"
    )
    env = {**os.environ, "HOME": str(tmp_path), "USERPROFILE": str(tmp_path), "HERMES_HOME": str(home),
           "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
    out = subprocess.run([sys.executable, "-c", driver, json.dumps(flags)], env=env, cwd=tmp_path, capture_output=True,
                         stdin=subprocess.DEVNULL, text=True, timeout=120, check=False)

    state = [json.loads(line[6:]) for line in out.stdout.splitlines() if line.startswith("STATE ")]
    assert state == [[True, "from-the-vault"] if vault else [False, None]], out.stdout + out.stderr


@pytest.mark.platforms("any")
@pytest.mark.parametrize("flags, profile", [([], "work"), (["-p", "other"], "other"), (["-p", "default"], None)],
                         ids=["sticky", "flag", "flag-default"])
def test_console_script_runs_in_the_selected_profile(tmp_path, flags, profile):
    """`hermes-acp` starts in entry.main() without hermes_cli.main, and must still serve the profile
    `hermes acp` would pick: the sticky `hermes profile use` choice, or `-p`."""
    import os
    import subprocess

    local_appdata = tmp_path / "AppData" / "Local"
    root = local_appdata / "hermes" if sys.platform == "win32" else tmp_path / ".hermes"
    for name in ("work", "other"):
        (root / "profiles" / name).mkdir(parents=True)
        (root / "profiles" / name / "config.yaml").write_text("{}\n", encoding="utf-8")
    (root / "active_profile").write_text("work\n", encoding="utf-8")
    driver = (
        "import sys, acp\n"
        "async def fake_run_agent(agent, **kw):\n"
        "    from hermes_constants import get_hermes_home\n"
        "    print('SERVED', get_hermes_home())\n"
        "acp.run_agent = fake_run_agent\n"
        f"sys.argv = ['hermes-acp', *{flags!r}]\n"
        "from acp_adapter.entry import main\n"
        "main()\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("HERMES_HOME", "HERMES_DATA_DIR_SUFFIX")}
    env.update(HOME=str(tmp_path), USERPROFILE=str(tmp_path), LOCALAPPDATA=str(local_appdata),
               PYTHONPATH=str(Path(__file__).resolve().parents[2]), HERMES_ACP_SKIP_CONFIGURED_MCP="1")
    out = subprocess.run([sys.executable, "-c", driver], env=env, cwd=tmp_path, capture_output=True,
                         text=True, timeout=120, check=False)

    served = [line for line in out.stdout.splitlines() if line.startswith("SERVED ")]
    assert served == [f"SERVED {root / 'profiles' / profile if profile else root}"], out.stdout + out.stderr
