"""Filesystem access for project context through a task's terminal backend."""
from __future__ import annotations

import logging
import shlex
from pathlib import Path

from tools.builtin.files.operations import ShellFileOperations

logger = logging.getLogger(__name__)


class BackendContextFiles:
    """Filesystem primitives; selection and rendering remain in prompt_builder."""

    def __init__(self, ops):
        self.ops = ops
        self._results = {}

    def _run(self, command):
        if command in self._results:
            return self._results[command]
        result = self.ops._exec(command, timeout=15)
        if result.cwd_error:
            raise RuntimeError(result.cwd_error)
        self._results[command] = result
        return result

    def _test(self, operator, path):
        result = self._run(f'test {operator} {shlex.quote(str(path))}')
        if result.exit_code not in (0, 1):
            raise RuntimeError('backend filesystem check failed')
        return result.exit_code == 0

    def exists(self, path):
        return self._test('-e', path)

    def is_file(self, path):
        return self._test('-f', path)

    def is_dir(self, path):
        return self._test('-d', path)

    def empty_status(self, path):
        return 'empty' if self.is_file(path) and not self._test('-s', path) else 'unreadable'

    def resolve(self, path):
        result = self._run(f'realpath -- {shlex.quote(str(path))}')
        if result.exit_code != 0 or not result.stdout.strip().startswith('/'):
            raise RuntimeError('cannot resolve backend context path')
        return Path(result.stdout.strip())

    def glob(self, directory, pattern):
        command = f'for f in {shlex.quote(str(directory))}/{pattern}; do [ -e "$f" ] && printf "%s\\n" "$f"; done; :'
        result = self._run(command)
        if result.exit_code != 0:
            raise RuntimeError('cannot list backend context files')
        return [Path(line) for line in result.stdout.splitlines()]

    def containment_root(self, anchor, directory):
        result = self._run('printf "%s" "$HOME"')
        if result.exit_code != 0 or not result.stdout.strip().startswith('/'):
            return directory
        home = self.resolve(Path(result.stdout.strip()))
        return directory if home.is_relative_to(anchor) else anchor

    def read_bytes(self, path, *, max_bytes):
        """Read bytes through the task backend, bounded by the caller's limit.

        This is a low-level operation, not the file tool's permission or
        redaction layer; callers must apply their own policy before disclosure.
        """
        from tools.builtin.files.operations import _TooLarge
        if max_bytes < 0:
            raise ValueError('max_bytes must be non-negative')
        size, status = self.ops._probe_regular_file(str(path))
        if status == 'missing':
            raise FileNotFoundError(str(path))
        if status != 'ok':
            raise OSError(f'backend file unavailable: {status}')
        if size > max_bytes:
            raise ValueError('file exceeds max_bytes')
        data, error = self.ops._read_exact_bytes(str(path), max_bytes=max_bytes)
        if isinstance(error, _TooLarge):
            raise ValueError('file exceeds max_bytes')
        if error is not None or data is None:
            raise OSError('backend file read failed')
        return data

    def _read_checked_context(self, target):
        """Read the validated target through one descriptor when procfs is available."""
        arg = shlex.quote(str(target))
        if not self.is_dir('/proc/self/fd'):
            return self.ops._read_exact_bytes(str(target))
        # Check the opened descriptor rather than reopening the approved pathname.
        # The initial test avoids ordinary FIFO opens. A swap to a FIFO during
        # open still depends on the backend's command timeout and cleanup.
        use_base64 = self.ops._has_command('base64')
        encoder = 'base64' if use_base64 else 'od -An -v -tx1'
        body = (f'if [ -f {arg} ] && exec 3< {arg} && '
                f'[ -f /proc/self/fd/3 ] && '
                f'[ "$(realpath -- /proc/self/fd/3)" = {arg} ]; '
                f'then {encoder} <&3; else false; fi')
        segments, status, result = self.ops._fenced_read(body, 'wc -c < /proc/self/fd/3; exec 3<&-')
        if status != 0 or segments is None:
            return None, result
        if use_base64:
            data = self.ops._decode_base64_sample(segments[0])
        else:
            from tools.builtin.files.operations import _strip_terminal_fence_leaks
            try:
                data = bytes.fromhex(''.join(_strip_terminal_fence_leaks(segments[0]).split()))
            except ValueError:
                data = None
        if data is None or not self.ops._matches_size(data, segments[1]):
            return None, result
        return data, None

    def read_context(self, path, root):
        if not self.exists(path):
            return ''
        target = self.resolve(path)
        if root is not None and not target.is_relative_to(root):
            return None
        from agent.file_safety import get_read_block_error
        if get_read_block_error(str(target), path_is_resolved=True) is not None:
            return None
        data, error = self._read_checked_context(target)
        if error is not None or data is None:
            return ''
        try:
            return data.decode('utf-8-sig').strip()
        except UnicodeDecodeError:
            return ''


def discover_backend_files(env, cwd):
    from agent.prompt_builder import discover_context_files
    return discover_context_files(Path(cwd), BackendContextFiles(ShellFileOperations(env)))


def uses_backend_context(agent):
    """Match file-tool namespace for this task, refusing host fallback on resolution failure."""
    from terminal_backends.hosted_scope import hosted_scope
    if hosted_scope() is not None:
        return True
    task_id = getattr(agent, '_current_task_id', None)
    if task_id:
        from terminal_backends.workspace_paths import _terminal_env_type_for_task, _uses_container_paths
        try:
            if _uses_container_paths(task_id, strict=True):
                return True
            # SSH and remote plugins need not be containers. Only a positively
            # identified local backend may discover on the host.
            return _terminal_env_type_for_task(task_id, strict=True) != 'local'
        except Exception:
            logger.warning('Task backend resolution failed; refusing host context fallback', exc_info=True)
            return True
    from agent import prompt_builder as pb
    backend = (pb._tenv_read('TERMINAL_ENV') or 'local').strip().lower()
    return backend != 'local'


def local_task_context_cwd(agent):
    """Use an explicit task cwd; otherwise preserve ordinary context fallback policy."""
    task_id = getattr(agent, '_current_task_id', None)
    if not task_id:
        return None
    from tools.terminal_tool import resolve_task_overrides, tool_session_cwd
    recorded = tool_session_cwd(task_id)
    overrides = resolve_task_overrides(task_id)
    if getattr(agent, '_context_cwd_is_launch_artifact', False):
        # The desktop registers its launch fallback as a task cwd. A subsequent
        # terminal cd, however, records a different cwd and must be honored.
        initial = overrides.get('cwd')
        if not recorded or not initial or Path(recorded) == Path(initial):
            return None
    if recorded or overrides.get('cwd'):
        from tools.builtin.files.tool import _resolve_base_dir
        return Path(_resolve_base_dir(task_id))
    return None


def backend_context_allowed(agent):
    """Apply the same task and policy gates to prompt and diagnostic discovery."""
    from agent.safe_worker_policy import safe_worker_enabled
    from tools.context import host_feature_enabled
    tools = getattr(agent, 'valid_tool_names', None) or set()
    return bool(
        not safe_worker_enabled()
        and host_feature_enabled('context_files')
        and getattr(agent, '_current_task_id', None)
        and tools.intersection({'terminal', 'read_file', 'search_files', 'write_file', 'patch'})
    )


def filesystem_for_agent(agent):
    from agent.filesystem import agent_filesystem
    from tools.builtin.files.tool import _resolve_base_dir

    task_id = getattr(agent, '_current_task_id', None)
    if not task_id:
        raise RuntimeError('no active task identity for backend context')
    return agent_filesystem(agent), str(_resolve_base_dir(task_id))


def discover_for_agent(agent):
    from agent.prompt_builder import discover_context_files

    fs, cwd = filesystem_for_agent(agent)
    return discover_context_files(Path(cwd), fs)
