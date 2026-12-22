"""The service identity check accepts exactly a Microsoft Store install's own alias (#154335).

The sign-in launcher runs ``<alias> [--profile X] gateway run``; nothing else is newly accepted.
"""
import json

import pytest

import gateway.status as gateway_status
from hermes_cli import gateway, gateway_windows, gateway_windows_store
from hermes_cli.gateway_runtime_service_identity import (
    Unverified,
    launcher_spec_identity,
    verify_gateway_argv,
)
from tests.hermes_cli.gateway_windows_store.packaged import (
    ALIASES,
    PER_PACKAGE,
    PER_PACKAGE_GATEWAY,
    SHARED,
    SHARED_GATEWAY,
    as_unpackaged,
    spec_data,
)

pytestmark = pytest.mark.platforms("any")


@pytest.fixture(autouse=True)
def channel_launcher(monkeypatch):
    """The process-table matcher knows this install's launcher name (``pm.environments.cli_launcher_names``)."""
    names = frozenset({"hermes", "hermes.exe", "hermes-canary", "hermes-canary.exe"})
    monkeypatch.setattr(gateway_status, "cli_launcher_names", lambda: names)
    gateway_status._gateway_command_subcommand.cache_clear()
    yield
    gateway_status._gateway_command_subcommand.cache_clear()


@pytest.mark.parametrize("program", [PER_PACKAGE, PER_PACKAGE.upper(), PER_PACKAGE.replace("\\", "/")])
def test_the_identity_check_accepts_this_install_s_alias(store, program):
    verify_gateway_argv([program, "gateway", "run"], store.home)


@pytest.mark.parametrize("program", [
    SHARED,  # whichever package claimed the name last
    rf"{ALIASES}\hermes-canary-acp.exe",
    rf"{ALIASES}\NousResearchInc.HermesAgent_sznbd6dv1j3v4\hermes-canary-acp.exe",  # another launcher of the package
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


def test_the_identity_check_accepts_only_the_alias_check_for_the_program_it_runs(store):
    store.present.add(PER_PACKAGE_GATEWAY)
    data = spec_data(store.home)
    configured, argv, requires = launcher_spec_identity(json.dumps(data).encode("utf-8"))
    assert configured == str(store.home) and argv[0] == PER_PACKAGE and requires == PER_PACKAGE_GATEWAY
    other = {**data, "requires": SHARED_GATEWAY}
    with pytest.raises(Unverified) as refused:
        launcher_spec_identity(json.dumps(other).encode("utf-8"))
    assert "not this install's gateway app execution alias" in refused.value.check


def test_the_alias_check_is_refused_on_any_other_program(store, monkeypatch):
    """An ordinary install's launcher never carries ``requires``; one that does is rejected."""
    as_unpackaged(monkeypatch)
    python = r"C:\Users\Sam\AppData\Local\hermes\hermes-agent\venv\Scripts\python.exe"
    raw = gateway_windows._render_launchers((python, str(store.home), str(store.home), ""),
                                            store.home / "Hermes_Gateway.cmd")[1][1]
    data = json.loads(raw)
    assert "requires" not in data
    data["requires"] = python
    with pytest.raises(Unverified) as refused:
        launcher_spec_identity(json.dumps(data).encode("utf-8"))
    assert "not this install's gateway app execution alias" in refused.value.check
