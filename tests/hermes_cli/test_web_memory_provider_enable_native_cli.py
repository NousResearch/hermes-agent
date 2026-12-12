"""Native-root CLI enable-command tests for parked memory providers."""
import pytest

from tests.hermes_cli.test_web_memory_provider_storage import (
    _NATIVE,
    _NATIVE_WORK,
    run_enable_command_case,
)


@pytest.mark.parametrize(("inspected", "launch", "shell", "sticky"), [
    (_NATIVE, _NATIVE_WORK, _NATIVE_WORK, None),  # a named launch inspecting default
    (_NATIVE, _NATIVE, None, "work"),  # default home under a sticky secondary
    (_NATIVE_WORK, _NATIVE, None, None),
])
def test_native_enable_command_from_another_shell_enables_only_inspected_home(
    tmp_path, monkeypatch, inspected, launch, shell, sticky,
):
    run_enable_command_case(tmp_path, monkeypatch, inspected, launch, shell, sticky)
