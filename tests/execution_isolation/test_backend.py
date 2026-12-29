import pytest

from hermes_cli.execution_isolation.backend import (
    ExecutionRequest,
    IsolationBackend,
    IsolationLaunchError,
    IsolatedProcess,
    StreamMode,
)
from hermes_cli.execution_isolation.policy import ExecutionPolicy
from hermes_cli.execution_isolation.result import IsolationFailure


def make_request(**overrides):
    values = {
        "argv": ("python.exe", "-c", "print('hello')"),
        "cwd": "C:\\Temp",
        "environment": {"PATH": "C:\\Python314"},
        "policy": ExecutionPolicy(),
    }
    values.update(overrides)
    return ExecutionRequest(**values)


def test_request_preserves_explicit_launch_configuration():
    request = make_request()

    assert request.argv == ("python.exe", "-c", "print('hello')")
    assert request.cwd == "C:\\Temp"
    assert request.environment == {"PATH": "C:\\Python314"}
    assert request.stdin == StreamMode.PIPE


def test_request_does_not_mutate_original_environment():
    environment = {"PATH": "C:\\Python314"}

    request = make_request(environment=environment)
    environment["SECRET"] = "changed"

    assert "SECRET" not in request.environment


@pytest.mark.parametrize(
    "argv",
    [
        (),
        "",
        ("python.exe", "\x00invalid"),
        ("python.exe", 123),
    ],
)
def test_request_rejects_invalid_arguments(argv):
    with pytest.raises(ValueError):
        make_request(argv=argv)


def test_request_rejects_invalid_cwd():
    with pytest.raises(ValueError):
        make_request(cwd="")


def test_request_rejects_invalid_environment_name():
    with pytest.raises(ValueError):
        make_request(environment={"BAD=NAME": "value"})


def test_request_rejects_invalid_environment_value():
    with pytest.raises(ValueError):
        make_request(environment={"PATH": "bad\x00value"})


def test_request_rejects_non_explicit_environment():
    with pytest.raises(TypeError):
        make_request(environment=None)


def test_request_rejects_invalid_stream_configuration():
    with pytest.raises(TypeError):
        make_request(stdout="pipe")


def test_request_rejects_invalid_stderr_redirect():
    with pytest.raises(ValueError):
        make_request(
            stderr=StreamMode.DEVNULL,
            stderr_to_stdout=True,
        )


def test_launch_error_preserves_structured_failures():
    failure = IsolationFailure(
        restriction="filesystem",
        code="ACL_SETUP_FAILED",
        message="Could not establish filesystem restrictions",
    )

    error = IsolationLaunchError(
        "Isolation setup failed",
        [failure],
        backend="windows",
    )

    assert error.backend == "windows"
    assert error.failures == (failure,)
    assert "Isolation setup failed" in str(error)


def test_backend_protocol_is_runtime_checkable():
    class FakeBackend:
        name = "fake"

        def launch(self, request):
            raise NotImplementedError

    assert isinstance(FakeBackend(), IsolationBackend)
