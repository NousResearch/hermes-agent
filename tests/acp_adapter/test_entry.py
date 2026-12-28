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


def test_deleted_sticky_profile_reenters_full_cli(monkeypatch, tmp_path):
    """A deleted/invalid sticky active_profile falls back to the full CLI's friendly error,
    not a traceback (regression: live_profile_home() returning None used to raise)."""
    (tmp_path / "active_profile").write_text("ghost\n", encoding="utf-8")
    monkeypatch.delitem(sys.modules, "hermes_cli.main", raising=False)
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: tmp_path)
    monkeypatch.setattr("hermes_cli._startup_fast.live_profile_home", lambda name: None)
    monkeypatch.setattr(entry, "_setup_logging", lambda: None)
    monkeypatch.setattr(entry, "_load_env", lambda: None)
    reentered = []
    monkeypatch.setattr(entry, "_reenter_full_cli", lambda argv: reentered.append(list(argv)))
    entry.main([])
    assert reentered == [[]]


def test_missing_acp_package_prints_install_hint(monkeypatch):
    """A missing acp package prints the install hint instead of a ModuleNotFoundError traceback."""
    import builtins
    monkeypatch.setattr(entry, "_setup_logging", lambda: None)
    monkeypatch.setattr(entry, "_load_env", lambda: None)
    monkeypatch.setattr(entry, "_apply_sticky_profile_home", lambda: True)
    monkeypatch.setattr("agent.ssl_verify.install_truststore", lambda: None)
    hint = []
    monkeypatch.setattr(entry, "_print_acp_missing_hint", lambda exc: hint.append(exc))
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "acp":
            raise ImportError("No module named 'acp'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(SystemExit) as excinfo:
        entry.main([])
    assert excinfo.value.code == 1
    assert len(hint) == 1
