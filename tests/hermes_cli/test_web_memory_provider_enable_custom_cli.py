"""Custom-root and loose-home CLI enable-command tests for parked memory providers."""
import pytest

from tests.hermes_cli.test_web_memory_provider_storage import (
    _CUSTOM,
    _CUSTOM_WORK,
    _LOOSE,
    _NATIVE,
    run_enable_command_case,
)


@pytest.mark.parametrize(("inspected", "launch", "shell", "sticky"), [
    (_CUSTOM, _CUSTOM, None, None),  # a custom root's notice run from a shell with HERMES_HOME unset
    (_CUSTOM_WORK, _CUSTOM, _NATIVE, "work"),
    (_LOOSE, _NATIVE, _NATIVE, "work"),  # a home that is no profile
])
def test_custom_enable_command_from_another_shell_enables_only_inspected_home(
    tmp_path, monkeypatch, inspected, launch, shell, sticky,
):
    run_enable_command_case(tmp_path, monkeypatch, inspected, launch, shell, sticky)
