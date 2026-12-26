"""Which Photon version a profile runs on, how it moves to 2.0, and what a Spectrum profile is told.

New users get Photon 2.0. A Spectrum profile stays on Spectrum, unchanged, until its owner runs
``hermes photon upgrade``; until then every ``hermes photon`` command recommends that.
"""
from __future__ import annotations

import argparse
import logging
from typing import Any

import pytest

from gateway.config import Platform, PlatformConfig, load_gateway_config
from gateway.run_adapters import GatewayAdapterLifecycleMixin
from hermes_cli.config import get_env_value, remove_env_value
from plugins.platforms.photon import adapter as spectrum
from plugins.platforms.photon import auth as spectrum_auth
from plugins.platforms.photon import cli as spectrum_cli
from plugins.platforms.photon import register
from plugins.platforms.photon.v2 import adapter as v2
from plugins.platforms.photon.v2 import auth as photon_auth
from plugins.platforms.photon.v2 import cli, plugin
from plugins.platforms.photon.v2.version import UPGRADE_NOTICE, runs_spectrum
from tests.plugins.platforms.photon.v2.conftest import FakePhotonApi
from tests.plugins.platforms.photon.v2.test_setup import (
    LINE, PHONE, _args, _line_routes, _new_project_routes, _signed_in, non_interactive)

__all__ = ["non_interactive"]  # a fixture

SPECTRUM = {"PHOTON_PROJECT_ID": "3f1c2a9e-0000-4000-8000-000000000001", "PHOTON_PROJECT_SECRET": "spectrum-secret"}
V2 = {"PHOTON_PROJECT_ID": FakePhotonApi.PROJECT_ID, "PHOTON_API_KEY": FakePhotonApi.API_KEY}
COMMANDS = [None, "setup", "status", "install-sidecar", "telemetry"]


class _Context:
    """The plugin context calls ``register()`` makes."""

    def __init__(self) -> None:
        self.platform: dict[str, Any] = {}
        self.command: dict[str, Any] = {}

    def register_platform(self, **entry: Any) -> None:
        self.platform = entry

    def register_cli_command(self, **command: Any) -> None:
        self.command = command


def _registered() -> _Context:
    ctx = _Context()
    register(ctx)
    return ctx


def _config(**extra: Any) -> PlatformConfig:
    return PlatformConfig(enabled=True, extra=extra)


def _setenv(monkeypatch: pytest.MonkeyPatch, values: dict[str, str]) -> None:
    for name, value in values.items():
        monkeypatch.setenv(name, value)


@pytest.fixture
def spectrum_env(photon_home, monkeypatch: pytest.MonkeyPatch) -> None:
    _setenv(monkeypatch, SPECTRUM)


@pytest.fixture
def spectrum_commands(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    """The Spectrum subcommands that ran, each replaced by one line of output."""
    ran: list[str | None] = []

    def dispatch(args: argparse.Namespace) -> int:
        ran.append(getattr(args, "photon_command", None))
        print("spectrum output")
        return 3

    monkeypatch.setattr(spectrum_cli, "dispatch", dispatch)
    return ran


# -- The choice ----------------------------------------------------------------------------

@pytest.mark.parametrize("env, adapter, required", [
    ({}, v2.PhotonV2Adapter, ["PHOTON_PROJECT_ID", "PHOTON_API_KEY"]),
    (SPECTRUM, spectrum.PhotonAdapter, ["PHOTON_PROJECT_ID", "PHOTON_PROJECT_SECRET"]),
    (V2, v2.PhotonV2Adapter, ["PHOTON_PROJECT_ID", "PHOTON_API_KEY"]),
    ({**SPECTRUM, **V2}, v2.PhotonV2Adapter, ["PHOTON_PROJECT_ID", "PHOTON_API_KEY"]),
    ({**SPECTRUM, "PHOTON_API_KEY": "pho_sk_test"}, spectrum.PhotonAdapter, ["PHOTON_PROJECT_ID", "PHOTON_PROJECT_SECRET"]),
], ids=["new-user", "spectrum", "v2", "both", "spectrum-with-a-key-but-no-v2-project"])
def test_credentials_choose_the_version(photon_home, monkeypatch, env, adapter, required):
    _setenv(monkeypatch, env)

    entry = _registered().platform

    assert type(entry["adapter_factory"](_config())) is adapter
    assert entry["required_env"] == required
    assert entry["validate_config"](_config()) is bool(env)


def test_credentials_saved_in_auth_json_choose_too(photon_home, monkeypatch):
    spectrum_auth.store_project_credentials(spectrum_project_id="8f3c-spectrum", project_secret="spectrum-secret")
    assert runs_spectrum()

    photon_auth.store_project_record(project_id=FakePhotonApi.PROJECT_ID)
    assert runs_spectrum()  # the project id alone selects nothing

    monkeypatch.setenv("PHOTON_API_KEY", FakePhotonApi.API_KEY)
    assert not runs_spectrum()


def test_credentials_in_config_yaml_choose_too(photon_home):
    assert runs_spectrum({"project_id": "8f3c-spectrum", "project_secret": "s"})
    assert not runs_spectrum({"project_id": FakePhotonApi.PROJECT_ID, "project_api_key": "pho_sk_test"})


@pytest.mark.parametrize("env, adapter", [(SPECTRUM, "PhotonAdapter"), (V2, "PhotonV2Adapter")], ids=["spectrum", "v2"])
def test_the_gateway_starts_the_chosen_version(photon_home, monkeypatch, env, adapter):
    """Through the plugin loader and the gateway's own config, as at startup."""
    from gateway.platform_registry import platform_registry
    from hermes_cli.plugins import discover_plugins

    discover_plugins()
    _setenv(monkeypatch, env)
    monkeypatch.setattr("pm.lazy_installs_allowed", lambda: True)

    config = load_gateway_config().platforms[Platform("photon")]
    created = platform_registry.create_adapter("photon", config)

    assert config.enabled and type(created).__name__ == adapter


def test_each_profile_of_one_gateway_chooses_for_itself(photon_home, monkeypatch, tmp_path):
    from agent.secret_scope import reset_secret_scope, set_multiplex_active, set_secret_scope

    _setenv(monkeypatch, SPECTRUM)  # the default profile's credentials, in the process env
    entry = _registered().platform
    set_multiplex_active(True)
    try:
        token = set_secret_scope(V2)
        try:
            assert type(entry["adapter_factory"](_config())) is v2.PhotonV2Adapter
            assert entry["extra_names_fn"](_config()) == ("photon",)
        finally:
            reset_secret_scope(token)
        assert type(entry["adapter_factory"](_config())) is spectrum.PhotonAdapter
        assert entry["extra_names_fn"](_config()) == ()
    finally:
        set_multiplex_active(False)


@pytest.mark.asyncio
@pytest.mark.parametrize("env, version", [(SPECTRUM, "spectrum"), (V2, "v2")])
async def test_a_send_without_the_gateway_uses_the_chosen_version(photon_home, monkeypatch, env, version):
    _setenv(monkeypatch, env)
    for module, name, sender in ((spectrum, "_standalone_send", "spectrum"), (v2, "standalone_send", "v2")):
        async def send(_config, chat_id, message, *, sender=sender, **kwargs):
            return {"by": sender, "to": chat_id, "text": message, **kwargs}
        monkeypatch.setattr(module, name, send)

    sent = await _registered().platform["standalone_sender_fn"](_config(), PHONE, "hi", media_files=[("/a.png", False)])

    assert sent == {"by": version, "to": PHONE, "text": "hi", "thread_id": None,
                    "media_files": [("/a.png", False)], "force_document": False}


def test_two_profiles_on_one_project_are_a_duplicate(photon_home):
    """Each has its own key, but both would read, and answer, the same events."""
    def claim(project_id: str, key: str) -> tuple | None:
        adapter = v2.PhotonV2Adapter(_config(project_id=project_id, project_api_key=key))
        return GatewayAdapterLifecycleMixin._adapter_credential_claim(Platform("photon"), adapter)

    first = claim(FakePhotonApi.PROJECT_ID, "pho_sk_one")
    assert first is not None and first == claim(FakePhotonApi.PROJECT_ID, "pho_sk_two")
    assert first != claim("pho_prj_00000000000000000000000002", "pho_sk_one")


# -- What a Spectrum profile is told --------------------------------------------------------

@pytest.mark.parametrize("command", COMMANDS)
def test_every_command_on_spectrum_recommends_the_upgrade(spectrum_env, spectrum_commands, capsys, command):
    """After the command's own output and exit code, which stay as they were; on stderr, so a script
    reading the output sees no difference."""
    assert cli.dispatch(argparse.Namespace(photon_command=command)) == 3

    out, err = capsys.readouterr()
    assert spectrum_commands == [command]
    assert out == "spectrum output\n" and UPGRADE_NOTICE in err


@pytest.mark.parametrize("env", [{}, V2], ids=["new-user", "v2"])
def test_nobody_else_is_told(photon_home, photon_api, spectrum_commands, monkeypatch, capsys, env):
    _setenv(monkeypatch, env)

    assert cli.dispatch(argparse.Namespace(photon_command="status")) == 0

    out, err = capsys.readouterr()
    assert spectrum_commands == [] and "Photon 2.0 iMessage status" in out
    assert UPGRADE_NOTICE not in out + err


def test_the_gateway_log_recommends_the_upgrade_once(spectrum_env, monkeypatch, caplog):
    monkeypatch.setattr(plugin, "_told_to_upgrade", set())
    create = _registered().platform["adapter_factory"]

    with caplog.at_level(logging.WARNING):
        create(_config())
        create(_config())  # a reconnect builds a new adapter

    assert caplog.text.count(UPGRADE_NOTICE) == 1


def test_the_setup_wizard_keeps_spectrum_on_spectrum(spectrum_env, monkeypatch, capsys):
    monkeypatch.setattr(spectrum_cli, "gateway_setup", lambda: print("spectrum setup"))

    _registered().platform["setup_fn"]()

    out, err = capsys.readouterr()
    assert out == "spectrum setup\n" and UPGRADE_NOTICE in err


# -- hermes photon upgrade ------------------------------------------------------------------

def _run(*argv: str) -> int:
    """``hermes photon <argv>`` through the registered command."""
    command = _registered().command
    parser = argparse.ArgumentParser()
    command["setup_fn"](parser)
    args = parser.parse_args(argv)
    return args.func(args)


def test_upgrade_moves_to_v2_and_removing_the_key_moves_back(photon_api, non_interactive, monkeypatch, capsys):
    spectrum_auth.store_project_credentials(
        spectrum_project_id=SPECTRUM["PHOTON_PROJECT_ID"], project_secret=SPECTRUM["PHOTON_PROJECT_SECRET"])
    before = spectrum_auth.load_project_credentials()
    _signed_in()
    _new_project_routes(photon_api)
    _line_routes(photon_api, texted=True)
    assert runs_spectrum()

    assert _run("upgrade", "--phone", PHONE, "--no-browser") == 0

    out = capsys.readouterr().out
    assert LINE in out and "hermes gateway restart" in out and "remove PHOTON_API_KEY" in out
    assert not runs_spectrum()
    assert photon_auth.load_runtime_credentials() == (FakePhotonApi.PROJECT_ID, "pho_sk_new")
    assert spectrum_auth.load_project_credentials() == before

    remove_env_value("PHOTON_API_KEY")
    assert runs_spectrum() and spectrum_auth.load_project_credentials() == before


def test_upgrade_uses_the_number_spectrum_registered(photon_api, non_interactive, spectrum_env):
    spectrum_auth.store_user_numbers(phone_number=PHONE, assigned_phone_number="+15550001111")
    _signed_in()
    _new_project_routes(photon_api)
    _line_routes(photon_api, texted=True)

    assert _run("upgrade") == 0

    assert not runs_spectrum()
    assert photon_auth.load_user_numbers() == (PHONE, LINE)


def test_upgrade_on_v2_changes_nothing(photon_api, non_interactive, monkeypatch, capsys):
    _setenv(monkeypatch, V2)

    assert _run("upgrade") == 0

    assert "already runs on Photon 2.0" in capsys.readouterr().out
    assert photon_api.requests == []


def test_a_new_users_setup_lands_on_v2(photon_api, non_interactive):
    _signed_in()
    _new_project_routes(photon_api)
    _line_routes(photon_api, texted=True)

    assert _run("setup", "--phone", PHONE, "--skip-sidecar-install") == 0

    assert get_env_value("PHOTON_API_KEY") == "pho_sk_new"
    assert type(_registered().platform["adapter_factory"](_config())) is v2.PhotonV2Adapter


def test_setup_with_v2_configured_checks_it(photon_api, non_interactive, spectrum_env, monkeypatch, capsys):
    """Both versions' credentials present: ``setup`` is 2.0's, and it still leaves Spectrum's alone."""
    _setenv(monkeypatch, V2)
    photon_api.on("GET", f"/v1/projects/{FakePhotonApi.PROJECT_ID}", photon_api.project())
    _line_routes(photon_api, texted=True)

    assert cli.dispatch(_args(photon_command="setup")) == 0

    assert "Using the configured Photon project" in capsys.readouterr().out
    assert get_env_value("PHOTON_PROJECT_SECRET") == SPECTRUM["PHOTON_PROJECT_SECRET"]
