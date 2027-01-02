"""Expected-absence handling for the core Relay host and the shared-metrics runtime (#129451)."""

from __future__ import annotations

from typing import Any

import pytest

from agent import relay_runtime
from hermes_cli.observability import relay_shared_metrics


def _as_intel_macos_without_binding(monkeypatch, *, discoverable: bool = False) -> None:
    """Make the core host look like Intel macOS where the binding import fails.

    Host facts are injected at the wiring seam; the interpreter's platform is untouched
    (tests/AGENTS.md).
    """
    monkeypatch.setattr(relay_runtime, "_relay_host_platform", lambda: ("darwin", "amd64"))
    monkeypatch.setattr(relay_runtime, "_relay_binding_discoverable", lambda: discoverable)

    def missing_relay(name: str):
        assert name == "nemo_relay"
        raise ModuleNotFoundError(name, name=name)

    monkeypatch.setattr(relay_runtime.importlib, "import_module", missing_relay)


@pytest.mark.parametrize(
    ("exc_name", "os_family", "arch", "discoverable", "expected"),
    [
        ("nemo_relay", "darwin", "amd64", False, True),
        ("nemo_relay", "darwin", "amd64", True, False),  # installed binding crashed the import probe
        ("nemo_relay", "darwin", "arm64", False, False),
        ("nemo_relay", "linux", "amd64", False, False),
        ("nemo_relay", "windows", "amd64", False, False),
        ("nemo_relay", "darwin", "unknown", False, False),
        ("numpy", "darwin", "amd64", False, False),  # a missing dependency is a real failure
    ],
)
def test_expected_missing_relay_classification(exc_name, os_family, arch, discoverable, expected):
    exc = ModuleNotFoundError(f"No module named {exc_name!r}", name=exc_name)

    assert relay_runtime.is_expected_missing_relay(
        exc, os_family=os_family, arch=arch, discoverable=discoverable
    ) is expected


def test_core_runtime_does_not_warn_for_expected_intel_macos_absence(monkeypatch, caplog):
    relay_shared_metrics._reset_for_tests()
    relay_runtime._reset_for_tests()
    _as_intel_macos_without_binding(monkeypatch)
    caplog.set_level("INFO")

    host = relay_runtime.HOST_REGISTRY.for_profile()

    assert isinstance(host, relay_runtime.NoopRelayRuntime)
    assert host.expected_absence is True
    assert "Hermes Relay runtime initialization failed" not in caplog.text
    assert "NeMo Relay is unavailable on Intel macOS" in caplog.text
    assert relay_runtime.core_runtime_absence_expected()
    relay_runtime._reset_for_tests()


def test_core_runtime_still_warns_when_installed_binding_crashes(monkeypatch, caplog):
    """An installed binding that crashed the native import probe is a failure, not absence."""
    relay_shared_metrics._reset_for_tests()
    relay_runtime._reset_for_tests()
    _as_intel_macos_without_binding(monkeypatch, discoverable=True)
    caplog.set_level("INFO")

    host = relay_runtime.HOST_REGISTRY.for_profile()

    assert isinstance(host, relay_runtime.NoopRelayRuntime)
    assert host.expected_absence is False
    assert "Hermes Relay runtime initialization failed" in caplog.text
    assert "NeMo Relay is unavailable on Intel macOS" not in caplog.text
    assert not relay_runtime.core_runtime_absence_expected()
    relay_runtime._reset_for_tests()


def _count_runtime_builds(monkeypatch) -> list[int]:
    """Count ``_Runtime`` constructions issued by ``_get_runtime``."""
    builds: list[int] = []
    real_runtime = relay_shared_metrics._Runtime

    class CountingRuntime(real_runtime):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            builds.append(1)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(relay_shared_metrics, "_Runtime", CountingRuntime)
    return builds


def _enable_shared_metrics(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes-home"))
    monkeypatch.setattr(
        "hermes_cli.config.read_raw_config_readonly",
        lambda: {"telemetry": {"shared_metrics": {"enabled": True}}},
    )
    relay_shared_metrics._reset_for_tests()
    relay_runtime._reset_for_tests()


def test_start_task_run_does_not_warn_for_expected_intel_macos_absence(
    tmp_path, monkeypatch, caplog
):
    """Shared-metrics init stays quiet on the platform-expected Intel macOS fallback.

    #129451: with telemetry.shared_metrics.enabled, _get_runtime(retry_failed=True)
    re-attempted the doomed _Runtime build once per task hook, re-emitting
    "Hermes shared metrics initialization failed" on every turn.
    """
    _enable_shared_metrics(monkeypatch, tmp_path)
    _as_intel_macos_without_binding(monkeypatch)
    builds = _count_runtime_builds(monkeypatch)
    caplog.set_level("WARNING")

    for index in (1, 2):
        relay_shared_metrics.start_task_run(
            session_id=f"s-intel-{index}", task_id=f"t-intel-{index}", platform="test"
        )

    assert builds == [1]  # one attempt, then the permanent reduced-capability path
    assert "Hermes shared metrics initialization failed" not in caplog.text
    assert "Hermes core Relay runtime is unavailable" not in caplog.text
    relay_shared_metrics._reset_for_tests()
    relay_runtime._reset_for_tests()


def test_start_task_run_keeps_retrying_unexpected_runtime_failures(tmp_path, monkeypatch, caplog):
    """Only the platform-expected absence is sticky; genuine failures still retry and warn."""
    _enable_shared_metrics(monkeypatch, tmp_path)

    def broken_relay(name: str):
        assert name == "nemo_relay"
        raise RuntimeError(f"binding {name} is broken")

    monkeypatch.setattr(relay_runtime.importlib, "import_module", broken_relay)
    monkeypatch.setattr(relay_runtime, "_relay_host_platform", lambda: ("darwin", "amd64"))
    builds = _count_runtime_builds(monkeypatch)
    caplog.set_level("WARNING")

    for index in (1, 2):
        relay_shared_metrics.start_task_run(
            session_id=f"s-broken-{index}", task_id=f"t-broken-{index}", platform="test"
        )

    assert builds == [1, 1]  # retry_failed=True keeps re-attempting, as before
    assert caplog.text.count("Hermes shared metrics initialization failed") == 2
    relay_shared_metrics._reset_for_tests()
    relay_runtime._reset_for_tests()
