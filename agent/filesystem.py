"""Explicit filesystem namespaces for trusted internal workspace consumers.

Selecting a namespace is not authorization. Callers must enforce their existing
path, tool-permission, containment and output-redaction policies.
"""
import os
import stat
from pathlib import Path


class SystemFilesystem:
    """The host filesystem used for Hermes-owned state."""

    def is_dir(self, path) -> bool:
        return Path(path).is_dir()

    def read_bytes(self, path, *, max_bytes: int) -> bytes:
        if max_bytes < 0:
            raise ValueError('max_bytes must be non-negative')
        fd = os.open(Path(path), os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0))
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError('not a regular file')
            with os.fdopen(fd, 'rb', closefd=False) as source:
                data = source.read(max_bytes + 1)
        finally:
            os.close(fd)
        if len(data) > max_bytes:
            raise ValueError('file exceeds max_bytes')
        return data


def system_filesystem() -> SystemFilesystem:
    return SystemFilesystem()


def agent_filesystem(agent):
    """Use the same task-scoped backend acquisition as the agent's file tools.

    Call from the owning profile/session scope. A missing task is an error,
    never a request to inspect the host. Lifecycle and sandbox creation follow
    the existing file-tool implementation rather than a parallel registry.
    """
    from agent.context_backend import BackendContextFiles
    from tools.builtin.files.tool import _get_file_ops

    task_id = getattr(agent, '_current_task_id', None)
    if not task_id:
        raise RuntimeError('no active task identity for agent filesystem')
    return BackendContextFiles(_get_file_ops(task_id))
