from types import SimpleNamespace
import shlex

import pytest


def test_agent_filesystem_uses_the_existing_task_file_operations(monkeypatch):
    from agent.filesystem import agent_filesystem
    from tools.builtin.files import tool as file_tools
    marker = object()
    calls = []
    monkeypatch.setattr(file_tools, '_get_file_ops', lambda task_id: calls.append(task_id) or marker)
    fs = agent_filesystem(SimpleNamespace(_current_task_id='task-123'))
    assert fs.ops is marker
    assert calls == ['task-123']


def test_agent_filesystem_refuses_missing_task():
    from agent.filesystem import agent_filesystem
    with pytest.raises(RuntimeError, match='task identity'):
        agent_filesystem(SimpleNamespace(_current_task_id=None))


def test_system_filesystem_reads_host_file(tmp_path):
    from agent.filesystem import system_filesystem
    path = tmp_path / 'sample'
    path.write_bytes(b'host content')
    assert system_filesystem().read_bytes(path, max_bytes=100) == b'host content'
    assert system_filesystem().is_dir(path.parent)
    assert not system_filesystem().is_dir(path)


def test_system_filesystem_rejects_fifo_without_waiting(tmp_path):
    import os
    import threading
    from agent.filesystem import system_filesystem
    path = tmp_path / 'fifo'
    os.mkfifo(path)
    result = []
    def read():
        try:
            system_filesystem().read_bytes(path, max_bytes=10)
        except Exception as exc:
            result.append(exc)
    thread = threading.Thread(target=read, daemon=True)
    thread.start()
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert isinstance(result[0], ValueError)


def test_real_docker_uses_task_filesystem_not_host(tmp_path, monkeypatch):
    from agent.filesystem import agent_filesystem, system_filesystem
    from tools.builtin.files import tool as file_tools
    from terminal_backends.docker import DockerEnvironment
    from tools.builtin.files.operations import ShellFileOperations

    path = tmp_path / 'collision'
    path.write_bytes(b'host only')
    env = DockerEnvironment(image='hermes-agent-harness:latest', cwd='/workspace', task_id='fs-boundary-test',
                            network=False, persist_across_processes=False)
    try:
        command = f'mkdir -p {shlex.quote(str(path.parent))} && printf container-only > {shlex.quote(str(path))}'
        assert env.execute(command, timeout=20)['returncode'] == 0
        monkeypatch.setattr(file_tools, '_get_file_ops', lambda task_id: ShellFileOperations(env))
        fs = agent_filesystem(SimpleNamespace(_current_task_id='task'))
        assert system_filesystem().read_bytes(path, max_bytes=100) == b'host only'
        assert fs.read_bytes(path, max_bytes=100) == b'container-only'
        assert fs.read_context(path, path.parent) == 'container-only'
    finally:
        env.cleanup(force_remove=True)
