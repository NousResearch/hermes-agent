"""Fail-closed Windows process launch and Job Object lifecycle management."""

from __future__ import annotations

import ctypes
import os
import subprocess
import threading
from collections.abc import Callable
from typing import Any

from hermes_cli.execution_isolation.backend import (
    ExecutionRequest,
    IsolationLaunchError,
    StreamMode,
)
from hermes_cli.execution_isolation.result import (
    IsolationFailure,
    IsolationResult,
    IsolationStatus,
)
from hermes_cli.execution_isolation.windows.job import WindowsJob


CREATE_SUSPENDED = 0x00000004


def _resume_suspended_process(proc: subprocess.Popen) -> None:
    """Resume a suspended Windows process using NtResumeProcess."""

    if not hasattr(ctypes, "WinDLL"):
        raise OSError("NtResumeProcess is only available on Windows")

    ntdll = ctypes.WinDLL("ntdll", use_last_error=True)

    ntdll.NtResumeProcess.argtypes = [ctypes.c_void_p]
    ntdll.NtResumeProcess.restype = ctypes.c_long

    status = ntdll.NtResumeProcess(int(proc._handle))

    if status < 0:
        raise OSError(
            f"NtResumeProcess failed for process {proc.pid}: "
            f"NTSTATUS 0x{status & 0xFFFFFFFF:08X}"
        )


def _stream_target(mode: StreamMode) -> int:
    if mode == StreamMode.PIPE:
        return subprocess.PIPE

    if mode == StreamMode.DEVNULL:
        return subprocess.DEVNULL

    raise ValueError(f"Unsupported stream mode: {mode!r}")


def _close_process_streams(proc: subprocess.Popen) -> None:
    for stream_name in ("stdin", "stdout", "stderr"):
        stream = getattr(proc, stream_name, None)

        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def _cleanup_failed_launch(
    proc: subprocess.Popen | None,
    job: WindowsJob | None,
) -> list[str]:
    """Best-effort cleanup after a failed launch. Never resume the child."""

    cleanup_errors: list[str] = []

    # Closing the job terminates any process already assigned to it,
    # including descendants.
    if job is not None:
        try:
            job.close()
        except Exception as exc:
            cleanup_errors.append(f"Job Object cleanup failed: {exc}")

    if proc is not None:
        try:
            if proc.poll() is None:
                proc.kill()
        except Exception as exc:
            cleanup_errors.append(f"Child termination failed: {exc}")

        try:
            proc.wait(timeout=5)
        except Exception as exc:
            cleanup_errors.append(f"Child wait failed: {exc}")

        _close_process_streams(proc)

    return cleanup_errors


class WindowsProcess:
    """Own a Windows process and its Job Object.

    The Job Object remains open for the lifetime of this wrapper.
    Closing the wrapper closes the Job Object and kills remaining
    processes assigned to it.

    This primitive enforces process-tree ownership and supported
    Job Object resource limits. It is not a complete security sandbox.
    """

    def __init__(
        self,
        proc: subprocess.Popen,
        job: WindowsJob,
    ) -> None:
        self._proc = proc
        self._job = job
        self._lock = threading.Lock()
        self._closed = False

        self._result = IsolationResult(
            status=IsolationStatus.DEGRADED,
            backend="windows-job",
            pid=proc.pid,
            enforced_restrictions=frozenset(
                {
                    "process_tree_lifetime",
                    "kill_on_job_close",
                    "job_object_assignment",
                }
            ),
            failures=(
                IsolationFailure(
                    restriction="filesystem",
                    code="not_implemented",
                    message="AppContainer filesystem restrictions are not implemented.",
                ),
                IsolationFailure(
                    restriction="network",
                    code="not_implemented",
                    message="AppContainer network restrictions are not implemented.",
                ),
                IsolationFailure(
                    restriction="wall_time",
                    code="not_implemented",
                    message="Wall-clock enforcement is not implemented.",
                ),
                IsolationFailure(
                    restriction="file_size",
                    code="not_implemented",
                    message="File-size enforcement is not implemented.",
                ),
            ),
        )

    @property
    def pid(self) -> int:
        return self._proc.pid

    @property
    def result(self) -> IsolationResult:
        return self._result

    def poll(self) -> int | None:
        return self._proc.poll()

    def wait(self, timeout: float | None = None) -> int:
        return self._proc.wait(timeout=timeout)

    def terminate(self) -> None:
        if self.poll() is None:
            self._proc.terminate()

    def kill(self) -> None:
        if self.poll() is None:
            self._proc.kill()

    def close(self) -> None:
        """Close the Job Object and release process stream resources."""

        with self._lock:
            if self._closed:
                return

            self._closed = True
            close_error: Exception | None = None

            try:
                self._job.close()
            except Exception as exc:
                close_error = exc

            # If Job Object closure failed, explicitly kill the root process.
            if close_error is not None:
                try:
                    if self._proc.poll() is None:
                        self._proc.kill()
                except Exception:
                    pass

            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=5)
                except Exception:
                    pass
            finally:
                _close_process_streams(self._proc)

            if close_error is not None:
                raise close_error

    def __enter__(self) -> WindowsProcess:
        if self._closed:
            raise RuntimeError("Cannot enter a closed WindowsProcess")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def launch_windows_process(
    request: ExecutionRequest,
    *,
    job_factory: Callable[..., WindowsJob] = WindowsJob,
    popen_factory: Callable[..., subprocess.Popen] = subprocess.Popen,
    resume_process: Callable[[subprocess.Popen], None] = _resume_suspended_process,
) -> WindowsProcess:
    """Launch a process suspended, assign it to a Job Object, then resume it.

    The child is never intentionally allowed to execute before successful
    Job Object assignment.

    Any failure terminates the child and closes the Job Object.
    """

    if not isinstance(request, ExecutionRequest):
        raise TypeError("request must be an ExecutionRequest")

    if os.name != "nt" and job_factory is WindowsJob:
        raise OSError("Windows process isolation is only available on Windows")

    job: WindowsJob | None = None
    proc: subprocess.Popen | None = None
    stage = "job_creation"

    try:
        job = job_factory(request.policy.resources)

        popen_kwargs: dict[str, Any] = {
            "cwd": request.cwd,
            "env": dict(request.environment),
            "stdin": _stream_target(request.stdin),
            "stdout": _stream_target(request.stdout),
            "stderr": (
                subprocess.STDOUT
                if request.stderr_to_stdout
                else _stream_target(request.stderr)
            ),
            "creationflags": CREATE_SUSPENDED,
            "close_fds": True,
        }

        stage = "suspended_process_creation"
        proc = popen_factory(list(request.argv), **popen_kwargs)

        process_handle = int(proc._handle)
        if not process_handle:
            raise OSError("Created process has an invalid Windows handle")

        stage = "job_assignment"
        job.assign(process_handle)

        stage = "process_resume"
        resume_process(proc)

        return WindowsProcess(proc, job)

    except Exception as exc:
        cleanup_errors = _cleanup_failed_launch(proc, job)

        failure_message = str(exc) or type(exc).__name__

        if cleanup_errors:
            failure_message += "; cleanup issues: " + "; ".join(cleanup_errors)

        failure = IsolationFailure(
            restriction=stage,
            code="windows_launch_failed",
            message=failure_message,
        )

        raise IsolationLaunchError(
            f"Windows isolated process launch failed during {stage}: "
            f"{failure_message}",
            failures=(failure,),
            backend="windows-job",
        ) from exc
