import pytest

from hermes_cli.execution_isolation.policy import ExecutionPolicy, ResourceLimits
from hermes_cli.execution_isolation.result import (
    IsolationFailure,
    IsolationResult,
    IsolationStatus,
)


def test_default_policy_denies_network():
    policy = ExecutionPolicy()

    assert policy.network_enabled is False
    assert policy.filesystem_read_paths == ()
    assert policy.filesystem_write_paths == ()
    assert policy.environment_allowlist == ()


def test_policy_accepts_explicit_permissions():
    policy = ExecutionPolicy(
        name="code-kernel",
        filesystem_read_paths=("C:\\Python314",),
        filesystem_write_paths=("C:\\Temp\\hermes",),
        environment_allowlist=("PATH", "SYSTEMROOT"),
    )

    assert policy.filesystem_write_paths == ("C:\\Temp\\hermes",)
    assert "PATH" in policy.environment_allowlist


@pytest.mark.parametrize("value", [0, -1, True, "100"])
def test_resource_limits_reject_invalid_values(value):
    with pytest.raises(ValueError):
        ResourceLimits(memory_bytes=value)


def test_policy_is_immutable():
    policy = ExecutionPolicy()

    with pytest.raises(AttributeError):
        policy.network_enabled = True


def test_enforced_result():
    result = IsolationResult(
        status=IsolationStatus.ENFORCED,
        backend="windows",
        pid=1234,
        enforced_restrictions=frozenset({"filesystem", "network"}),
    )

    assert result.is_enforced is True


def test_degraded_result_is_not_enforced():
    result = IsolationResult(
        status=IsolationStatus.DEGRADED,
        backend="windows",
        pid=1234,
        failures=(
            IsolationFailure(
                restriction="network",
                code="NETWORK_SETUP_FAILED",
                message="Network restriction could not be applied",
            ),
        ),
    )

    assert result.is_enforced is False


def test_failed_result_cannot_report_running_pid():
    with pytest.raises(ValueError):
        IsolationResult(
            status=IsolationStatus.FAILED,
            backend="windows",
            pid=1234,
        )
