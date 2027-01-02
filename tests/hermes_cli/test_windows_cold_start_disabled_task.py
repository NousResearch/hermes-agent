"""Regression for #169146: post-update cold-start must not spawn around a disabled task.

A registered Hermes_Gateway Scheduled Task that the user disabled is "don't run this
gateway". ``is_installed`` / ``is_task_registered`` stay true (the task still exists), but
``_windows_cold_start_plan`` must skip when ``Settings/Enabled`` is false — matching the
runtime ``service_disabled`` refuse path Desktop already honors.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import gateway_windows
from hermes_cli import update_cmd_windows


def _task_xml(*, settings_enabled: str | None) -> str:
    xml = gateway_windows._build_scheduled_task_xml(
        "Hermes_Gateway", Path(r"C:\Hermes\gateway.vbs"), r"PC\user"
    )
    if settings_enabled is None:
        # schtasks omits Settings/Enabled when it holds the Windows default (#139013).
        return xml.replace("<Enabled>true</Enabled>\n    <Hidden>", "<Hidden>")
    # Only Settings/Enabled (keep LogonTrigger/Enabled).
    return xml.replace(
        "<AllowStartOnDemand>true</AllowStartOnDemand>\n    <Enabled>true</Enabled>",
        f"<AllowStartOnDemand>true</AllowStartOnDemand>\n    <Enabled>{settings_enabled}</Enabled>",
    )


@pytest.mark.parametrize(
    "settings_enabled,expected",
    [
        ("true", True),
        (None, True),  # absent = enabled
        ("false", False),
        ("", False),
        ("FALSE", False),
    ],
)
def test_is_task_enabled_reads_settings_enabled(monkeypatch, settings_enabled, expected):
    monkeypatch.setattr(
        gateway_windows, "_query_scheduled_task_xml", lambda _name: _task_xml(settings_enabled=settings_enabled)
    )
    assert gateway_windows.is_task_enabled() is expected


def test_is_task_enabled_is_none_when_xml_unreadable(monkeypatch):
    monkeypatch.setattr(gateway_windows, "_query_scheduled_task_xml", lambda _name: None)
    assert gateway_windows.is_task_enabled() is None


def test_is_task_enabled_is_none_when_xml_malformed(monkeypatch):
    monkeypatch.setattr(gateway_windows, "_query_scheduled_task_xml", lambda _name: "<Task>")
    assert gateway_windows.is_task_enabled() is None


def _stub_cold_start_autostart(monkeypatch, *, enabled: bool | None, startup: bool = False):
    monkeypatch.setattr(gateway_windows, "is_installed", lambda: True)
    monkeypatch.setattr(gateway_windows, "is_task_enabled", lambda: enabled)
    monkeypatch.setattr(gateway_windows, "is_startup_entry_installed", lambda: startup)
    monkeypatch.setattr(
        "hermes_cli.update_cmd._desktop_owns_gateway_lifecycle", lambda: False
    )


def test_cold_start_plan_skips_when_scheduled_task_is_disabled(monkeypatch):
    _stub_cold_start_autostart(monkeypatch, enabled=False)
    assert update_cmd_windows._windows_cold_start_plan() is None


def test_cold_start_plan_keeps_token_when_scheduled_task_is_enabled(monkeypatch):
    _stub_cold_start_autostart(monkeypatch, enabled=True)
    token = update_cmd_windows._windows_cold_start_plan()
    assert token is not None
    assert token.get("cold_start_if_installed") is True


def test_cold_start_plan_keeps_token_when_enabled_state_unknown(monkeypatch):
    """Unreadable XML fails open — same as pre-#169146 when the probe cannot run."""
    _stub_cold_start_autostart(monkeypatch, enabled=None)
    token = update_cmd_windows._windows_cold_start_plan()
    assert token is not None
    assert token.get("cold_start_if_installed") is True


def test_cold_start_plan_keeps_token_when_disabled_task_but_startup_fallback(monkeypatch):
    _stub_cold_start_autostart(monkeypatch, enabled=False, startup=True)
    token = update_cmd_windows._windows_cold_start_plan()
    assert token is not None
    assert token.get("cold_start_if_installed") is True
