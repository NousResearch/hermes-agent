"""Configured-feature warnings must describe the selected update child (#10651).

PM's atomic dependency union cannot validate a configured but unselected SDK.
These tests use real PM publication and a fresh interpreter; only expensive
frontend compilation is replaced. SDK anchors exist only in the target tree.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import sysconfig
import subprocess

import pytest

import pm
from pm.environments import activation_environment, runtime_facts_path, selected_venv, site_packages
from pm.environments import venv_python
from tests.pm._fixtures import isolated_python
from tests.pm.test_source_update_launch import source_launch

# The ``teams`` extra's SDK (pm.extras anchor ``microsoft_teams.apps``): a configured Teams without it is the
# platform whose SDK the selected child lacks.
_SDK_ANCHORS = ("microsoft_teams",)
_TEAMS = ("platforms:\n  teams:\n    enabled: {}\n    extra:\n      client_id: c\n      client_secret: s\n"
          "      tenant_id: t\n")


@pytest.fixture
def configured_update(source_launch, tmp_path, monkeypatch):
    root, _, _ = source_launch
    repository = Path(__file__).resolve().parents[2]
    pm.sync_venv(["launch-extra"], explicit=True, project_root=root)
    selected = selected_venv(root)
    site = site_packages(selected)
    # Reuse installed core libraries without exposing the updater's site tree:
    # neither SDK, executable .pth hooks, nor editable package finders cross over.
    for path in Path(sysconfig.get_path("purelib")).iterdir():
        if (path.name in {*_SDK_ANCHORS, "mcp", "__pycache__"}
                or path.name.startswith((*(f"{a}-" for a in _SDK_ANCHORS), "mcp-", "__editable__"))
                or path.suffix == ".pth" or (site / path.name).exists()):
            continue
        (site / path.name).symlink_to(path, target_is_directory=path.is_dir())
    # Application source is unchanged; the toy manifest keeps PM resolution
    # offline while exercising the real selected-environment launch boundary.
    for path in repository.iterdir():
        if (path.name in {"hermes_cli", "hermes_sdk", "gateway", "agent", "tools", "browser", "plugins", "pm", "hermes_platform", "providers", "utils",
                          "hermes_agent", "persistence", "session_rules", "speech", "approval", "bots", "terminal_backends"}
                or path.suffix == ".py"):
            if (root / path.name).exists():
                # source_launch already stubs hermes_cli/source_completion.py; link the rest of that
                # package's modules beside it.
                for module in path.iterdir():
                    if not (root / path.name / module.name).exists():
                        (root / path.name / module.name).symlink_to(module, target_is_directory=module.is_dir())
                continue
            (root / path.name).symlink_to(path, target_is_directory=path.is_dir())
    def build_in_child():
        script = (
            "import json, sys; from pathlib import Path\n"
            "from hermes_cli import source_build\n"
            "source_build.source_build_env = lambda **kwargs: {}\n"
            "source_build.prepare_source_dependencies = lambda *args, **kwargs: None\n"
            "source_build.build_source_tui = lambda *args, **kwargs: None\n"
            "source_build.build_source_web = lambda *args, **kwargs: None\n"
            f"source_build.build_update_products(Path({str(root)!r}), desktop=False)\n"
            "print('TARGET=' + json.dumps({'prefix': sys.prefix, 'python': sys.executable}))\n"
        )
        subprocess.run([str(venv_python(selected)), "-c", script],
                       cwd=root, env=activation_environment(root), check=True)
    home = tmp_path / "home"
    config = home / "config.yaml"
    config.write_text(
        _TEAMS.format("true") +
        "mcp_servers:\n  fixture:\n    command: must-not-run\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", "1")
    # A stale positive verdict in the updater must not conceal missing child SDKs.
    from types import ModuleType
    for name in (*_SDK_ANCHORS, "microsoft_teams.apps", "mcp"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    return root, selected, site, config, build_in_child


@pytest.mark.platforms("posix")
def test_update_names_missing_configured_features_from_selected_child(configured_update, capfd):
    root, selected, site, _, build = configured_update
    facts = runtime_facts_path(root).read_bytes()
    build()
    out = capfd.readouterr().out
    assert "fail to load them on restart" in out
    assert "Microsoft Teams" in out and "MCP servers" in out
    assert "hermes setup" in out and "hermes pm" in out
    target = json.loads(next(line.removeprefix("TARGET=") for line in out.splitlines() if line.startswith("TARGET=")))
    assert Path(target["prefix"]) == selected
    assert Path(target["python"]).parent.parent == selected
    assert runtime_facts_path(root).read_bytes() == facts
    assert not (root / ".update-incomplete").exists()

    # Only the target gains the anchors; no updater module/cache is repaired.
    # Teams' passive check also needs aiohttp (its webhook server); stub it where the environment lacks it.
    aiohttp = () if (site / "aiohttp").exists() else ("aiohttp/__init__", "aiohttp/web")
    for name in ("microsoft_teams/__init__", "microsoft_teams/apps", *aiohttp, "mcp"):
        (site / f"{name}.py").parent.mkdir(parents=True, exist_ok=True)
        (site / f"{name}.py").write_text("# Passive dependency-probe fixture.\n", encoding="utf-8")
    build()
    assert "fail to load them on restart" not in capfd.readouterr().out
    assert runtime_facts_path(root).read_bytes() == facts


@pytest.mark.platforms("posix")
def test_unconfigured_or_disabled_features_are_quiet(configured_update, capfd):
    root, _, _, config, build = configured_update
    for body in (
        _TEAMS.format("false"),
        "platforms:\n  teams:\n    enabled: true\n",
    ):
        config.write_text(body, encoding="utf-8")
        build()
        out = capfd.readouterr().out
        assert "TARGET=" in out
        assert "fail to load them on restart" not in out
        assert "MCP servers" not in out
        assert "Microsoft Teams:" not in out
        assert not (root / ".update-incomplete").exists()


def test_dotenv_only_configured_email_is_not_reported_missing(monkeypatch, tmp_path):
    """#126337: the update child has no profile .env; the probe must still see it."""
    from hermes_cli import main_install_repair as repair

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for name in ("EMAIL_ADDRESS", "EMAIL_PASSWORD", "EMAIL_IMAP_HOST", "EMAIL_SMTP_HOST"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".env").write_text(
        "EMAIL_ADDRESS=bot@example.com\nEMAIL_PASSWORD=secret\n"
        "EMAIL_IMAP_HOST=imap.example.com\nEMAIL_SMTP_HOST=smtp.example.com\n",
        encoding="utf-8",
    )
    (tmp_path / "config.yaml").write_text("platforms:\n  email:\n    enabled: true\n", encoding="utf-8")

    from hermes_cli.plugins import discover_plugins
    discover_plugins()

    rows = repair._configured_features_missing_deps()
    assert not [row for row in rows if row[0] == "Email"]
    for name in ("EMAIL_ADDRESS", "EMAIL_PASSWORD", "EMAIL_IMAP_HOST", "EMAIL_SMTP_HOST"):
        assert name not in os.environ


def test_update_installs_the_extras_configured_features_need(monkeypatch, tmp_path, capsys):
    """#124228: an enabled platform's SDK joins the environment instead of only a warning."""
    from hermes_cli import main_install_repair as repair

    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "x"\nversion = "0"\n'
        "[project.optional-dependencies]\ndiscord = []\ngoogle-chat = []\nmcp = []\n", encoding="utf-8")
    monkeypatch.setattr(repair, "_configured_features_missing_deps", lambda: [
        ("Discord", "discord hint", "discord"), ("Google Chat", "chat hint", "google_chat"),
        ("IRC", "irc hint", "irc"), ("MCP servers", "mcp hint", "mcp")])
    calls = []
    monkeypatch.setattr(pm, "sync_venv", lambda extras, **kwargs: calls.append((extras, kwargs)))
    repair._install_configured_features_missing_deps(tmp_path)
    assert calls == [(["discord", "google-chat", "mcp"],
                      {"explicit": True, "project_root": tmp_path, "evict_incompatible_plugins": True,
                       "automatic": ["discord", "google-chat", "mcp"]})]
    out = capsys.readouterr().out
    assert "IRC: irc hint" in out
    assert "Discord" not in out and "MCP servers" not in out


@pytest.mark.parametrize(("profile_mode", "env_mode", "rows"), [
    ("off", "required", []),  # the profile turned E2EE off: no python-olm build, nothing missing
    ("required", "off", [("Matrix", "hermes pm install --extra matrix-e2ee", "matrix-e2ee")]),
])
def test_update_installs_matrix_e2ee_by_the_profiles_own_mode(monkeypatch, tmp_path, profile_mode, env_mode, rows):
    """#139398: the updater picks Matrix's extras with the E2EE mode its adapter connects with
    (config.yaml here outranks a stray process env), not one read from the environment alone."""
    import pm.extras
    from hermes_cli import main_install_repair as repair
    from plugins.platforms.matrix import adapter as matrix_adapter

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for name in ("MATRIX_ACCESS_TOKEN", "MATRIX_PASSWORD", "MATRIX_HOMESERVER", "MATRIX_ENCRYPTION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MATRIX_E2EE_MODE", env_mode)
    (tmp_path / "config.yaml").write_text(
        f"platforms:\n  matrix:\n    enabled: true\n    token: syt_profile_token\n    e2ee_mode: '{profile_mode}'\n"
        "    extra:\n      homeserver: https://matrix.example.org\n      user_id: '@bot:example.org'\n",
        encoding="utf-8")
    monkeypatch.setattr(pm.extras, "_PLATFORM_GATES", {})  # a host where python-olm installs
    monkeypatch.setattr(pm.extras, "available", lambda extra: extra != "matrix-e2ee")  # plain SDK only
    monkeypatch.setattr(pm, "available", pm.extras.available)
    monkeypatch.setattr(matrix_adapter, "_check_e2ee_deps", lambda: False)
    assert repair._configured_features_missing_deps() == rows


class _NotInstalled:
    """A meta-path finder standing in for distributions this venv does not hold."""

    def __init__(self, names: set[str]) -> None:
        self.names = names

    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in self.names:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)


@pytest.mark.platforms("linux")
def test_plain_matrix_beside_a_kept_python_olm_still_installs_the_e2ee_extra(monkeypatch, tmp_path):
    """python-olm left over from an older venv beside plain mautrix imports, but OlmMachine does not
    (mautrix.crypto also needs unpaddedbase64, pycryptodome and base58): [matrix-e2ee] is still owed."""
    from types import ModuleType

    from hermes_cli import main_install_repair as repair

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for name in ("MATRIX_ACCESS_TOKEN", "MATRIX_PASSWORD", "MATRIX_HOMESERVER", "MATRIX_ENCRYPTION", "MATRIX_E2EE_MODE"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "config.yaml").write_text(
        "platforms:\n  matrix:\n    enabled: true\n    token: syt_profile_token\n    e2ee_mode: 'required'\n"
        "    extra:\n      homeserver: https://matrix.example.org\n      user_id: '@bot:example.org'\n",
        encoding="utf-8")
    for name in ("mautrix", "asyncpg", "aiosqlite", "markdown", "aiohttp_socks", "olm"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    absent = {"unpaddedbase64", "Crypto", "base58"}
    for name in absent:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "meta_path", [_NotInstalled(absent), *sys.meta_path])

    assert repair._configured_features_missing_deps() == [
        ("Matrix", "hermes pm install --extra matrix-e2ee", "matrix-e2ee")]
