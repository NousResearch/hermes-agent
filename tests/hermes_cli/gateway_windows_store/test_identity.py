"""The service identity check accepts exactly a Microsoft Store install's own alias (#154335).

The sign-in launcher runs ``<alias> [--profile X] gateway run``; nothing else is newly accepted.
"""
import pytest

import gateway.status as gateway_status
from hermes_cli import gateway
from hermes_cli.gateway_runtime_service_identity import Unverified, verify_gateway_argv
from tests.hermes_cli.gateway_windows_store.packaged import ALIASES, BARE, PER_PACKAGE

pytestmark = pytest.mark.platforms("any")


@pytest.fixture(autouse=True)
def channel_launcher(monkeypatch):
    """The process-table matcher knows this install's launcher name (``pm.environments.cli_launcher_names``)."""
    names = frozenset({"hermes", "hermes.exe", "hermes-canary", "hermes-canary.exe"})
    monkeypatch.setattr(gateway_status, "cli_launcher_names", lambda: names)
    gateway_status._gateway_command_subcommand.cache_clear()
    yield
    gateway_status._gateway_command_subcommand.cache_clear()


@pytest.mark.parametrize("program", [PER_PACKAGE, BARE, BARE.upper(), BARE.replace("\\", "/")])
def test_the_identity_check_accepts_this_install_s_alias(store, program):
    verify_gateway_argv([program, "gateway", "run"], store.home)


@pytest.mark.parametrize("program", [
    rf"{ALIASES}\hermes-canary-acp.exe",  # another launcher of the same package
    rf"{ALIASES}\Contoso.Other_8wekyb3d8bbwe\hermes-canary.exe",  # another package's alias folder
    r"C:\Temp\hermes-canary.exe",
])
def test_the_identity_check_refuses_other_programs(store, program):
    with pytest.raises(Unverified):
        verify_gateway_argv([program, "gateway", "run"], store.home)


def test_off_a_store_install_no_alias_path_is_accepted(store, monkeypatch):
    monkeypatch.setattr(gateway, "get_python_path", lambda: r"C:\Users\Sam\AppData\Local\hermes\venv\Scripts\python.exe")
    with pytest.raises(Unverified):
        verify_gateway_argv([PER_PACKAGE, "gateway", "run"], store.home)
    with pytest.raises(Unverified):  # still only ``gateway run``
        verify_gateway_argv([PER_PACKAGE, "gateway", "status"], store.home)
