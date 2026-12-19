"""Transactional AppContainer process launch orchestration."""

from __future__ import annotations

from typing import Any, Callable

from .create_process import create_suspended_appcontainer_process


class AppContainerLaunchError(RuntimeError):
    """Raised when an AppContainer process cannot be safely launched."""


def assign_and_resume(
    process: Any,
    job: Any,
) -> None:
    """Assign a suspended process to its Job Object, then resume it.

    A failure at either stage terminates the process.
    """

    if not hasattr(process, "process_handle"):
        raise TypeError("process must expose process_handle")

    if not hasattr(process, "resume"):
        raise TypeError("process must expose resume()")

    if not hasattr(process, "terminate"):
        raise TypeError("process must expose terminate()")

    if not hasattr(job, "assign"):
        raise TypeError("job must expose assign()")

    if process.resumed:
        raise AppContainerLaunchError(
            "Cannot assign an already-resumed process"
        )

    try:
        job.assign(process.process_handle)
        process.resume()

    except BaseException as exc:
        cleanup_error = None

        try:
            process.terminate()
        except BaseException as cleanup_exc:
            cleanup_error = cleanup_exc

        message = "AppContainer process assignment/resumption failed"

        if cleanup_error is not None:
            message += (
                f"; process termination also failed: {cleanup_error}"
            )

        raise AppContainerLaunchError(message) from exc


def create_assign_resume(
    *,
    application_name: str,
    argv: tuple[str, ...],
    cwd: str,
    environment: dict[str, str],
    startup: Any,
    job: Any,
    process_creator: Callable = create_suspended_appcontainer_process,
    api: Any = None,
) -> Any:
    """Create a suspended AppContainer process and bind it to a Job Object."""

    process = None

    try:
        process = process_creator(
            application_name=application_name,
            argv=argv,
            cwd=cwd,
            environment=environment,
            startup=startup,
            api=api,
        )

        assign_and_resume(process, job)

        return process

    except BaseException:
        if process is not None:
            try:
                process.terminate()
            except BaseException:
                pass

        raise
