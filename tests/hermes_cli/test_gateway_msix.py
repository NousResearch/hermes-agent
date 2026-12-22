"""Regression for #154335: MSIX login tasks must enter through package identity."""

from pathlib import Path

import pytest

from hermes_cli import gateway, gateway_windows, gateway_windows_store
from hermes_cli.gateway_runtime_service_identity import launcher_spec_identity

pytestmark = pytest.mark.platforms("any")

_PACKAGE_PYTHON = (
    r"C:\Program Files\WindowsApps\NousResearchInc.HermesAgent_2026.7512.1650.0_x64__sznbd6dv1j3v4"
    r"\app\resources\agent-payload\tools\python-3.14\python.exe"
)
_ALIAS = r"C:\Users\Sam\AppData\Local\Microsoft\WindowsApps\NousResearchInc.HermesAgent_sznbd6dv1j3v4\hermes.exe"
_GATEWAY_ALIAS = r"C:\Users\Sam\AppData\Local\Microsoft\WindowsApps\NousResearchInc.HermesAgent_sznbd6dv1j3v4\hermes-gateway.exe"
_HOME = r"C:\Users\Sam\AppData\Local\hermes"


def _package_task(monkeypatch, alias_is_file):
    monkeypatch.setenv("ProgramFiles", r"C:\Program Files")
    monkeypatch.setenv("LOCALAPPDATA", r"C:\Users\Sam\AppData\Local")
    monkeypatch.setattr(
        gateway_windows, "_resolve_detached_python",
        lambda executable: (_PACKAGE_PYTHON, Path(r"C:\Program Files\WindowsApps\bundle"), []),
    )
    monkeypatch.setattr(gateway, "get_python_path", lambda: _PACKAGE_PYTHON)
    monkeypatch.setattr(gateway_windows_store, "_alias_name", lambda: "hermes")
    monkeypatch.setattr(gateway_windows_store, "alias_present", lambda path: alias_is_file and path == _GATEWAY_ALIAS)
    return gateway_windows._build_gateway_launcher_spec(
        _PACKAGE_PYTHON, _HOME, _HOME, "--profile work",
    )


def test_msix_login_gateway_activates_through_package_alias(monkeypatch):
    """A Scheduled Task lacks the package identity required by bundled Python."""
    raw = _package_task(monkeypatch, alias_is_file=True)
    configured, argv, requires = launcher_spec_identity(raw.encode("utf-8"))
    assert configured == _HOME
    assert argv == [_ALIAS, "--profile", "work", "gateway", "run"]
    assert requires == _GATEWAY_ALIAS


def test_msix_login_gateway_refuses_missing_alias(monkeypatch):
    """An absent/disabled execution alias cannot silently register a dead task."""
    with pytest.raises(RuntimeError, match="App execution aliases"):
        _package_task(monkeypatch, alias_is_file=False)
